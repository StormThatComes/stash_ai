"""Mask-first RF-DETR integration, without network, checkpoints or GPU."""

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from stash_ai.recognition import rf_instances as rf
from stash_ai.recognition import rf_rotation as rotation
from stash_ai.recognition.detection_phases import capture
from stash_ai.recognition.pose_deduplication import select
from stash_ai.recognition.pose_deduplication_config import defaults as dedup
from stash_ai.recognition.pose_refinement import RefinedPMPose
from stash_ai.recognition.pose_refinement_config import contract, defaults, validate
from stash_ai.recognition.rf_workflow import wrap
from tests.test_recognition_pose_refinement import BOX, Pose, pose_points, prediction
from tests.test_recognition_rfdetr_mask_admission import Instances, mask


def pipeline(proposals=(), pose=None, **options):
    settings = dict(
        defaults(),
        enabled=True,
        backend='rfdetr_seg_large',
        rf_mask_first=True,
        pose_second_pass=False,
        mask_keypoint_filtering=False,
    )
    settings.update(options)
    owner = RefinedPMPose(pose or Pose(), Instances(proposals, settings), settings)
    return wrap(owner, owner, None, 'cpu')


def test_global_margin_and_unmatched_options():
    table = np.array([[0.91, 0.86], [0.85, 0], [0, 0]])
    assert [(i, j) for i, j, _ in rf.assignment(table, 0.08)] == [(0, 1), (1, 0)]
    assert not list(rf.assignment(np.ones((2, 2)), 0))
    assert not list(rf.assignment(np.array([[0.99, 0.98]]), 0.08))
    assert not list(rf.assignment(np.empty((2, 0)), 0.08))


def test_matched_instances_require_distinct_support():
    a, b = rf.Proposal(7, mask(), 0.9), rf.Proposal(1, mask(60, 100), 0.95)
    boxes = [[20, 10, 100, 90]] * 2
    assert rf.match(boxes, [a, b], defaults())[0] == {}
    evidence = {0: pose_points(), 1: pose_points() + [40, 0]}
    selected, _ = rf.match(boxes, [b, a], defaults(), evidence=evidence)
    assert selected == {0: a, 1: b}
    assert rf.separate({0: a, 1: a}) == {}
    copied = prediction([pose_points()] * 2)
    assert select(boxes, copied, dedup())['kept_indices'] == [0]
    assert select(boxes, copied, dedup(), independent={0, 1})['kept_indices'] == [0, 1]
    result = select(boxes, copied, dedup(), reserves={1: 0}, independent={0, 1}, audit=True)
    assert result['audit']['reason_counts']['distinct_masks'] == 1


def test_soft_ownership_leaves_uncertain_pixels_unassigned():
    a, b = mask(), mask(55, 96)
    p, q = np.full(a.shape, 199, np.uint8), np.full(a.shape, 195, np.uint8)
    p[:, 55], q[:, 55] = 250, 140
    own, other = rf.Proposal(15, a, 0.99, p), rf.Proposal(22, b, 0.99, q)
    m1 = rf.owned_mask(own, [other], defaults())
    m2 = rf.owned_mask(other, [own], defaults())
    assert m1[50, 55] and not m2[50, 55]
    assert not m1[50, 57] and not m2[50, 57]
    rgb = rf.condition(np.full((*a.shape, 3), 100, np.uint8), own, [other], defaults())
    assert rgb[50, [30, 57, 75], 0].tolist() == [100, 75, 15]
    assert a[50, 57] and b[50, 57]


@pytest.mark.parametrize('angle', [45, 90, 180, 270, 315, 33])
def test_roll_undo_preserves_sides_and_rejects_padding(angle):
    matrix, size = rotation.transform(40, 80, angle)
    source = pose_points()
    xy = (source - BOX[:2]) @ matrix[:, :2].T + matrix[:, 2]
    xy[9] = (-1, -1)

    def predict(frames):
        assert frames[0][0].size == size
        return [prediction(xy)]

    with Image.new('RGB', (160, 100)) as image:
        pose = SimpleNamespace(predict_many=predict)
        points, scores, meta = rotation.rotated(pose, image, BOX, angle)
    source[9] = -1
    np.testing.assert_allclose(points[0], source, atol=1e-4)
    assert scores[0, 9] == meta['presence'][0, 9] == 0


def test_single_encoding_replay_and_lazy_verifier():
    model = pipeline([(31, mask(), 0.93)], rf_keypoint_check=True)
    model.verify = lambda image: pose_points()[None]
    with Image.new('RGB', (160, 100)) as image, capture(image, backend='pmpose') as history:
        row = model.predict(image, [BOX])[3][0]
        assert model.refined.segmenter.frames == 1
        assert 'overlap_mask' in row and row['mask_instance'] == 31
        assert row['rf_pose']['variants'][0]['verified'] == 17
        assert row['retry_budget']['used'] == {'rf_keypoint': 1}
        assert not hasattr(image, '_rf_state')
        with model.mask_frame(image) as replay:
            restored, _ = replay.predict_record(row, [], [])
            np.testing.assert_array_equal(restored, mask())
        assert history.people


def test_mask_without_pose_never_supplies_identity_or_measured_points():
    class Empty:
        batch_size = 1

        def predict_many(self, frames):
            return [prediction(np.full((17, 2), -1)) for _ in frames]

    model = pipeline([(4, mask(), 0.95)], pose=Empty(), pose_second_pass=True, rf_rotation='off')
    with Image.new('RGB', (160, 100)) as image:
        xy, _, _, (row,) = model.predict(image, [BOX])
        assert (xy == -1).all() and row['prompt_indices'] == []
        assert row['mask_valid'] and 'rf_seed' in row and not row['separated']
        assert not any(
            row['mask_usage'][k] for k in ('body_admission', 'contact_confirmation', 'body_encoder_input')
        )
        assert 'encoder_mask' not in row
    model = pipeline([(4, mask(), 0.51)], pose=Empty(), rf_rotation='off')
    with Image.new('RGB', (160, 100)) as image:
        assert 'overlap_mask' not in model.predict(image, [BOX])[3][0]


def test_fallback_is_lazy_replayable_and_budgeted():
    model = pipeline(rf_sam_fallback=True, rf_rotation='off')
    calls = []

    def prompted(image, points, negative):
        calls.append(len(points))
        return mask(), 0.89

    model.prompted = prompted
    with Image.new('RGB', (160, 100)) as image:
        row = model.predict(image, [BOX])[3][0]
        assert row['rf_sam'] and row['mask_valid'] and 'mask_instance' not in row
        assert row['retry_budget']['used']['rf_sam'] == 1 and len(calls) == 1
        with model.mask_frame(image) as replay:
            assert replay.predict_record(row, row['prompt_points'], [])[1] == 0.89
        assert len(calls) == 2


def test_cropped_retry_remaps_query_and_replay():
    model = pipeline(rf_roi_padding=0.0, rf_rotation='off')
    boxes = [BOX, [50, 10, 90, 90]]

    class Cropped(Instances):
        @contextmanager
        def frame(self, image):
            self.proposals = (
                []
                if image.width == 160
                else [(12, mask(20, 55)[10:90, 20:90], 0.97), (14, mask(55, 90)[10:90, 20:90], 0.95)]
            )
            with super().frame(image) as source:
                yield source

    model.refined.segmenter = Cropped([], model.settings)
    with Image.new('RGB', (160, 100)) as image:
        rows = model.predict(image, boxes)[3]
        assert [r['rf_pose']['query'] for r in rows] == [12, 14]
        assert rows[0]['retry_budget']['used']['rf_local'] == 1
        assert rows[0]['rf_roi'] == [20, 10, 90, 90]
        with model.mask_frame(image) as replay:
            restored, _ = replay.predict_record(rows[0], [], [])
            np.testing.assert_array_equal(restored, mask(20, 55))


def test_temporal_support_requires_current_measurement_and_continuous_shot():
    from stash_ai.recognition.perspective_shots import advance
    from stash_ai.recognition.temporal_prompts import capture as capture_cue

    xy = pose_points()
    with Image.new('RGB', (160, 100)) as image:
        image._recognition_scan = 's'
        image._recognition_cue_signature = advance(image, 0, None, evidence=True)
        valid = np.ones(17, bool)
        before = capture_cue(image, [BOX], xy[None], valid[None])
        image._recognition_cue_signature = advance(image, 1, image._recognition_cue_signature, evidence=True)
        now = capture_cue(image, [BOX], xy[None], valid[None])
    assert 9 in rotation.temporal_support([before], now, 0, xy, valid)
    valid[9] = False
    assert 9 not in rotation.temporal_support([before], now, 0, xy, valid)
    cut = (('s', 1, 100, *now[0][3:]), now[1])
    assert not rotation.temporal_support([before], cut, 0, xy, valid)


def test_configuration_contract_and_validation():
    base = dict(defaults(), enabled=True, backend='rfdetr_seg_large')
    assert contract(base) == contract(dict(base, rf_rotation='all', rf_rival=0))
    assert contract(dict(base, rf_mask_first=True)) != contract(base)
    assert (
        len(
            {
                contract(dict(base, backend=key))['mask_model']['weights']
                for key in ('rfdetr_seg_large', 'rfdetr_seg_xlarge', 'rfdetr_seg_2xlarge')
            }
        )
        == 3
    )
    for changes in (
        dict(rf_rotation='almost'),
        dict(backend='sam3'),
        dict(rf_min_joints=18),
        dict(rf_rival=0.9, rf_background=0.5),
        dict(rf_sam_fallback=2),
    ):
        with pytest.raises(ValueError):
            validate(dict(backend='pmpose', refinement=dict(base, rf_mask_first=True, **changes)))


def test_per_cue_limit_stops_rotations_and_releases_state():
    class Empty:
        batch_size = 1

        def predict_many(self, frames):
            return [prediction(np.full((17, 2), -1)) for _ in frames]

    model = pipeline(pose=Empty(), rf_rotation='all', max_retry_jobs_per_cue=1)
    with Image.new('RGB', (160, 100)) as image:
        row = model.predict(image, [BOX])[3][0]
        assert row['retry_budget']['used'] == {'rf_rotation': 1}
        assert row['retry_budget']['skipped'] == {'rf_rotation': 1}
        assert len(row['rf_pose']['variants']) == 2 and row['rf_pose']['angle'] == 0
        assert not hasattr(image, '_rf_state')
        model.refined.segmenter.frame = lambda _: pytest.fail('Simulated segmentation failure')
        with pytest.raises(pytest.fail.Exception, match='Simulated segmentation failure'):
            model.predict(image, [BOX])
        assert not hasattr(image, '_rf_state')


def test_adjacent_evidence_can_only_choose_a_current_peak():
    from stash_ai.recognition.perspective_shots import advance
    from stash_ai.recognition.temporal_prompts import capture as capture_cue

    xy = pose_points()
    with Image.new('RGB', (160, 100)) as image:
        image._recognition_scan = 's'
        image._recognition_cue_signature = advance(image, 0, None, evidence=True)
        valid = np.ones((1, 17), bool)
        before = capture_cue(image, [BOX], xy[None], valid)
        image._recognition_cue_signature = advance(image, 1, image._recognition_cue_signature, evidence=True)
        now = capture_cue(image, [BOX], xy[None], valid)
    raw = prediction(xy.copy())
    raw[0][0, 9] = [95, 55]
    raw[2].update({name: np.zeros((1, 17)) for name in ('alt_x', 'alt_y', 'alt_strength')})
    raw[2]['alt_x'][0, 9], raw[2]['alt_y'][0, 9] = 24 / 160, 0.56
    raw[2]['alt_strength'][0, 9] = 0.8
    trace = {}
    recovered = rotation.resolve_limbs(raw, ([before], now), 0, mask(), [], defaults(), trace)
    assert recovered[0][0, 9].tolist() == [24, 56]
    assert recovered[1][0, 9] == pytest.approx(0.95 * 0.8) and trace['adjacent_peak_indices'] == [9]
    assert raw[0][0, 9].tolist() == [95, 55]
    assert rotation.resolve_limbs(raw, ([], now), 0, mask(), [], defaults(), {}) is raw


def test_conflicting_mask_can_use_sam_without_extra_prompt_indices():
    # The two original RF masks have a shared strip containing neither torso.
    a, b = mask(20, 67), mask(53, 100)
    model = pipeline(
        [(2, a, 0.99), (3, b, 0.99)],
        rf_sam_fallback=True,
        rf_local_retry=False,
        rf_rotation='off',
        min_prompt_points=2,
        max_prompt_points=2,
        max_negative_prompt_points_per_neighbor=0,
    )
    model.prompted = lambda image, positive, negative: (
        (mask() if positive[0, 0] < 60 else mask(60, 100)),
        0.95,
    )
    with Image.new('RGB', (160, 100)) as image:
        records = model.predict(image, [BOX, [60, 10, 100, 90]])[3]
    assert all(r.get('rf_sam') and r.get('mask_valid') for r in records)
    assert all(r['rf_fallback']['rf_reason'] == 'shared_mask_pixels' for r in records)


def test_soft_mask_replay_uses_rival_query_ids():
    model = pipeline([(9, mask(), 0.91), (2, mask(58, 100), 0.9)], rf_rotation='off')

    class Soft(Instances):
        @contextmanager
        def frame(self, image):
            with super().frame(image) as source:
                source.probabilities = {k: np.full((100, 160), 180, np.uint8) for k in (9, 2)}
                yield source

    model.refined.segmenter = Soft(model.refined.segmenter.proposals, model.settings)
    with Image.new('RGB', (160, 100)) as image:
        row = model.predict(image, [BOX, [60, 10, 100, 90]])[3][0]
        assert row['rf_peers'] == [2]
        with model.mask_frame(image) as replay:
            restored, _ = replay.predict_record(row, [], [])
            assert not restored[50, 59] and restored[50, 57]
            assert replay.predict_record(dict(row, rf_peers=[55]), [], []) is None


def test_one_supported_joint_cannot_win_an_ambiguous_rotation(monkeypatch):
    empty = prediction(np.full((17, 2), -1))
    trial = prediction(np.full((17, 2), -1))
    trial[0][0, 9] = [35, 40]
    monkeypatch.setattr(rotation, 'rotated', lambda *args: trial)
    with Image.new('RGB', (160, 100)) as image:
        trace = {}
        selected = rotation.choose(
            None, image, image, BOX, 0, empty, None, [], None, defaults(), ([], None), trace
        )
        assert selected is empty and trace['angle'] == 0
        trial[0][0, 7] = [25, 30]
        selected = rotation.choose(
            None, image, image, BOX, 0, empty, None, [], None, defaults(), ([], None), trace
        )
        assert selected is trial and trace['angle'] == 90


def test_generic_estimator_keeps_proxy_visibility_and_mask_usage():
    from stash_ai.recognition.config import defaults as config_defaults
    from stash_ai.recognition.pose_deduplication import DeduplicatedPMPose
    from stash_ai.recognition.pose_masks import ConfidencePose, PoseMasks
    from stash_ai.recognition.sapiensid_backend import SapiensIDFaces

    data = config_defaults()
    settings = data['sapiensid']['pose']
    settings.update(backend='vitpose_plus_large')
    settings['deduplication']['enabled'] = True
    s = settings['refinement']
    s.update(
        enabled=True,
        backend='rfdetr_seg_large',
        rf_mask_first=True,
        rf_rotation='off',
        mask_contact_confirmation=True,
        mask_body_admission=True,
    )
    raw = SimpleNamespace(
        batch_size=3,
        predict_many=lambda frames: [(np.full((1, 17, 2), -1.0), np.zeros((1, 17))) for _ in frames],
    )
    pose = ConfidencePose(raw)
    owner = PoseMasks(pose, Instances([(4, mask(), 0.99)], s), s)
    model = wrap(DeduplicatedPMPose(pose, dedup(), owner), owner, None, 'cpu')
    detector = object.__new__(SapiensIDFaces)
    detector.config = SimpleNamespace(data=data)
    with Image.new('RGB', (160, 100)) as image:
        result = model.predict(image, [BOX])
        person = detector._people([BOX], [0.94], *result)[0]
    assert not person['keypoint_visibility_measured']
    assert person['pose_refinement']['mask_valid']
    assert not person['mask_usage']['contact_confirmation']
    assert not person['mask_usage']['body_admission']


def test_profile_file_and_tuner_validation():
    from benchmarks.benchmark_dance_contact import DATA, read_profiles
    from stash_ai.recognition.config import load
    from stash_ai.recognition.detection_parameters import apply_edits
    from stash_ai.recognition.tune_editor import Settings

    config, _ = apply_edits(
        load(DATA.parents[2] / 'facial_recognition.yml'), {'pose.mask.backend': 'rfdetr_seg_large'}
    )
    for edits in read_profiles(DATA / 'rf_recovery.yml').values():
        apply_edits(config, edits)
    editor = Settings(config)
    editor.edit('pose.mask.rf_min_joints', '9')
    editor.edit('pose.mask.rf_rotation', 'all')
    editor.edit('pose.mask.rf_mask_first', 'true')
    updated, _ = apply_edits(config, editor.differences())
    settings = updated.data['sapiensid']['pose']['refinement']
    assert settings['rf_mask_first'] and settings['rf_min_joints'] == 9
    assert settings['rf_rotation'] == 'all'


@pytest.mark.parametrize('background,rival', [(0.75, 0.15), (0.5, 0.05), (1., 0.), (0.123456, 0.98765)])
@pytest.mark.parametrize('soft', [True, False])
def test_condition_preserves_float32_rounding_and_overlap_precedence(background, rival, soft):
    # Every byte value in every region, including a non-contiguous source.
    rgb = np.broadcast_to(np.arange(256, dtype=np.uint8)[None, :, None], (5, 256, 3))[:, ::-1]
    def proposal(i, pattern, value):
        plane = np.tile(np.array(pattern, dtype=bool)[:, None], (1, 256))
        plane.flags.writeable = False
        return rf.Proposal(i, plane, .9, np.full(plane.shape, value, np.uint8))
    target = proposal(1, [0, 1, 0, 1, 1], 230)
    peers = [proposal(2, [0, 0, 1, 1, 0], 225), proposal(3, [0, 0, 1, 0, 1], 80)]
    options = dict(defaults(), rf_background=background, rf_rival=rival, rf_soft_masks=soft)
    gains = np.array([background, 1., rival, background if soft else 1., 1.], dtype=np.float32)
    expected = np.rint(rgb * gains[:, None, None]).astype(np.uint8)
    np.testing.assert_array_equal(rf.condition(rgb, target, peers, options), expected)
    gains[2:4] = [background, 1.]
    expected = np.rint(rgb * gains[:, None, None]).astype(np.uint8)
    np.testing.assert_array_equal(rf.condition(rgb, target, [], options), expected)


@pytest.mark.parametrize('which', ['target', 'peer', 'both'])
def test_short_soft_plane_budget_abstains_only_at_contact(which):
    a, b = mask(), mask(55, 96)
    p = np.full(a.shape, 250, np.uint8) if which == 'peer' else None
    q = np.full(a.shape, 130, np.uint8) if which == 'target' else None
    first, second = rf.Proposal(1, a, .99, p), rf.Proposal(2, b, .95, q)
    for proposal, peer in [(first, second), (second, first)]:
        owned = rf.owned_mask(proposal, [peer], defaults())
        np.testing.assert_array_equal(owned, proposal.mask & ~peer.mask)
        np.testing.assert_array_equal(rf.owned_mask(proposal, [], defaults()), proposal.mask)
        hard = dict(defaults(), rf_soft_masks=False)
        np.testing.assert_array_equal(rf.owned_mask(proposal, [peer], hard), proposal.mask)
    rgb = rf.condition(np.full((*a.shape, 3), 100, np.uint8), first, [second], defaults())
    assert rgb[50, [30, 57, 75], 0].tolist() == [100, 75, 15]
    assert a[50, 57] and b[50, 57]
