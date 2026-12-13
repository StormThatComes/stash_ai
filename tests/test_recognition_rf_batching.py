"""RF pose scheduling checks with deterministic CPU inputs."""

from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import profiling, rf_rotation
from stash_ai.recognition.pose_deduplication import DeduplicatedPMPose
from stash_ai.recognition.pose_deduplication_config import defaults as dedup
from tests.test_recognition_pose_refinement import BOX, Pose
from tests.test_recognition_rf_workflow import pipeline
from tests.test_recognition_rfdetr_mask_admission import mask


PROPOSALS = [(12, mask(), .91), (13, mask(80, 120), .93)]
HORIZONTAL = [77, 30, 140, 65]


class PixelPose(Pose):
    """Distinguish different cues even when the detector boxes are identical."""
    batch_size = 8

    def predict_many(self, frames):
        rows = super().predict_many(frames)
        for (image, _), (points, _, _) in zip(frames, rows):
            points[:, :, 0] += image.getpixel((image.width // 2, image.height // 2))[0] / 256
        return rows


def compare(actual, expected):
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(actual[1], expected[1])
    assert actual[2].keys() == expected[2].keys()
    for key in actual[2]:
        np.testing.assert_array_equal(actual[2][key], expected[2][key])
    assert actual[3:] == expected[3:]


@pytest.mark.parametrize('wrapped', [False, True])
def test_four_cues_batch_initial_views_and_adaptive_rotations(wrapped):
    def make(batch_size):
        pose = PixelPose()
        pose.batch_size = batch_size
        model = pipeline(PROPOSALS, pose=pose, rf_local_retry=False)
        if wrapped:
            model.pipeline = DeduplicatedPMPose(pose, dedup(), model.refined)
        return model, pose

    with ExitStack() as stack:
        frames = [(stack.enter_context(Image.new('RGB', (160, 100), (v, 0, 0))), [BOX, HORIZONTAL])
                  for v in (0, 20, 40, 60)]
        scalar, _ = make(1)
        expected = [scalar.predict(*frame) for frame in frames]
        model, pose = make(8)
        with profiling.pipeline_scope(True):
            result = model.predict_many(frames)
            counts = profiling.pipeline_snapshot()['counts']
        assert pose.calls == [('first', 8)] * 3
        assert counts['rf_mask_first_cues'] == 4
        assert counts['rf_first_pass_inputs'] == 8
        assert counts['refinement_retry_jobs_rf_rotation'] == 16
        assert counts['rf_rotation_batches'] == 2
        assert model.refined.segmenter.frames == 4
        for (image, _), actual, reference in zip(frames, result, expected, strict=True):
            compare(actual, reference)
            assert not hasattr(image, '_rf_state')


def test_mixed_windows_keep_empty_and_repeated_frames_in_order():
    with Image.new('RGB', (160, 100)) as a, Image.new('RGB', (160, 100), 'red') as b:
        frames = [(a, [BOX]), (b, []), (a, [HORIZONTAL]), (a, [BOX, HORIZONTAL]), (b, [BOX])]
        scalar = pipeline(PROPOSALS, pose=PixelPose(), max_retry_jobs_per_cue=2)
        expected = [scalar.predict(*frame) for frame in frames]
        model = pipeline(PROPOSALS, pose=PixelPose(), max_retry_jobs_per_cue=2)
        for actual, reference in zip(model.predict_many(frames), expected, strict=True):
            compare(actual, reference)
        assert not hasattr(a, '_rf_state') and not hasattr(b, '_rf_state')


def test_tiny_queue_uses_single_cues_and_single_rotation_crops():
    pose = PixelPose()
    model = pipeline(PROPOSALS, pose=pose, rf_rotation='quarter')
    model.refined.queue_bytes = 1
    with Image.new('RGB', (160, 100)) as a, Image.new('RGB', (160, 100)) as b:
        model.predict_many([(a, [HORIZONTAL]), (b, [HORIZONTAL])])
        assert pose.calls == [('first', 1)] * 8


def test_window_and_rotations_share_the_queue_budget():
    pose = PixelPose()
    model = pipeline(PROPOSALS, pose=pose, rf_rotation='quarter')
    # Two frames with 12 binary and probability planes each, one view per
    # frame, with room for just two 63 x 35 quarter-turn crops at a time.
    model.refined.queue_bytes = 2 * 160 * 100 * (24 + 4) + 2 * 63 * 35 * 4
    with ExitStack() as stack:
        frames = [(stack.enter_context(Image.new('RGB', (160, 100))), [HORIZONTAL]) for _ in range(3)]
        model.predict_many(frames)
    assert pose.calls == [('first', 2)] * 4 + [('first', 1), ('first', 3)]


def test_generic_estimator_batches_keep_scores_and_cue_order():
    from stash_ai.recognition.pose_masks import ConfidencePose, PoseMasks
    from stash_ai.recognition.rf_workflow import wrap

    def make(limit):
        source = pipeline(PROPOSALS, rf_rotation='quarter').refined
        raw = PixelPose()
        raw.batch_size = limit
        forward = raw.predict_many
        raw.predict_many = lambda frames: [row[:2] for row in forward(frames)]
        owner = PoseMasks(ConfidencePose(raw), source.segmenter, source.settings)
        return wrap(owner, owner, None, 'cpu'), raw

    with ExitStack() as stack:
        frames = [(stack.enter_context(Image.new('RGB', (160, 100), (v, 0, 0))), [BOX, HORIZONTAL])
                  for v in (10, 30)]
        scalar, _ = make(1)
        expected = [scalar.predict(*frame) for frame in frames]
        batched, pose = make(4)
        actual = batched.predict_many(frames)
        assert pose.calls == [('first', 4), ('first', 4), ('first', 2)]
        for result, reference in zip(actual, expected, strict=True):
            compare(result, reference)


def test_rotation_batch_limit_and_mixed_geometry_preserve_all_coordinates():
    pose = PixelPose()
    pose.batch_size = 3
    with Image.new('RGB', (160, 100), 'red') as image:
        jobs = [(image, box, angle) for box in (HORIZONTAL, BOX) for angle in (45, 270, 180, 34)]
        actual = rf_rotation.rotated_many(pose, jobs, 1024**2)
        assert pose.calls == [('first', 3), ('first', 3), ('first', 2)]
        for row, job in zip(actual, jobs, strict=True):
            compare(row, rf_rotation.rotated(pose, *job))


@pytest.mark.parametrize('fail', [False, True])
def test_invalid_retry_batch_releases_all_views_and_frame_state(fail):
    held = []

    def predict(frames):
        held.extend(view for view, _ in frames)
        if len(held) == 2:
            return Pose().predict_many(frames)
        if fail:
            raise RuntimeError('failed forward')
        return []

    model = pipeline(PROPOSALS, pose=SimpleNamespace(predict_many=predict, batch_size=8), rf_min_joints=17)
    with Image.new('RGB', (160, 100)) as a, Image.new('RGB', (160, 100)) as b:
        with pytest.raises(RuntimeError if fail else ValueError):
            model.predict_many([(a, [[20, 10, 60, 75]]), (b, [[20, 10, 60, 75]])])
        assert not hasattr(a, '_rf_state') and not hasattr(b, '_rf_state')
        assert len(held) > 2
        for view in held:
            with pytest.raises(ValueError):
                view.load()
        a.load()
        b.load()


def cache_settings(**params):
    from stash_ai.recognition.config import defaults

    config = SimpleNamespace(data=defaults())
    pose = config.data['sapiensid']['pose']
    pose['backend'] = 'pmpose'
    pose['refinement'].update(enabled=True, backend='rfdetr_seg_large', rf_mask_first=True,
                              pose_second_pass=False, recover_prompt_points=True,
                              mask_keypoint_filtering=False)
    pose['refinement'].update(params)
    return config


@pytest.mark.parametrize('mask_first', [False, True])
def test_local_rf_cache_reuses_masks_without_reusing_changed_inputs(tmp_path, mask_first):
    from contextlib import closing
    from stash_ai.recognition.cached_pose import Pose as Cached
    from stash_ai.recognition.inference_cache import Store, using
    from stash_ai.recognition.prompt_recovery import face_inputs
    from tests.helpers.recognition import FACE

    config = cache_settings(rf_mask_first=mask_first)
    settings = config.data['sapiensid']['pose']['refinement']
    model = pipeline(PROPOSALS, pose=PixelPose(), **settings)
    segmenter = (model.refined if mask_first else model).segmenter
    path = tmp_path / 'cache.sqlite'
    with Image.new('RGB', (160, 100)) as image:
        image._recognition_scan = 'scan'
        with closing(Store(path, 2**22)) as store, using(store):
            first = Cached(model, config, 'cpu').predict(image, [BOX])
            assert segmenter.frames == 1
        config.data['sapiensid']['collection']['max_kim_blur'] = .43
        with closing(Store(path, 2**22)) as store, using(store):
            cached = Cached(model, config, 'cpu')
            compare(cached.predict(image, [BOX]), first)
            assert segmenter.frames == 1
            with face_inputs([(image, [FACE])]):
                cached.predict(image, [BOX])
            assert segmenter.frames == 2
            image._recognition_pose_source = SimpleNamespace(cues=range(4096)), None
            image._recognition_cue_signature = (0, 0, '')
            cached.predict(image, [BOX])
            assert segmenter.frames == 3
            image.putpixel((11, 12), (80, 80, 80))
            cached.predict(image, [BOX])
            assert segmenter.frames == 4


@pytest.mark.parametrize('options', [
    dict(rf_temporal_limbs=True),
    dict(pose_second_pass=True),
    dict(rf_mask_first=False, pose_second_pass=True),
])
def test_temporal_inputs_cannot_reuse_local_pose_cache(tmp_path, options):
    from contextlib import closing
    from stash_ai.recognition.cached_pose import Pose as Cached
    from stash_ai.recognition.inference_cache import Store, using

    pose = PixelPose()
    cached = Cached(pose, cache_settings(**options), 'cpu')
    with closing(Store(tmp_path/'cache.sqlite', 2**22)) as store, using(store):
        with Image.new('RGB', (160, 100)) as image:
            image._recognition_scan = 'scan'
            for _ in range(2):
                cached.predict(image, [BOX])
    assert len(pose.calls) == 2


def test_profile_reports_rf_work_separately_from_sapiensid():
    from stash_ai.recognition.command_profile import Capture
    from tests.test_recognition_command_profile import Probe

    capture = Capture(Probe())
    with capture.recording('test'), profiling.pipeline_scope(True):
        profiling.pipeline_count('rf_rotation_batches', 3)
        profiling.pipeline_count('refinement_retry_jobs_rf_rotation', 23)
        profiling.pipeline_count('sapiensid_batch_4', 2)
        profiling.pipeline_count('inference_pose_hits', 4)
        profiling.pipeline_count('unrelated', 4)
    assert capture.inference_profile['counts'] == {
        'rf_rotation_batches': 3, 'refinement_retry_jobs_rf_rotation': 23,
        'sapiensid_batch_4': 2, 'inference_pose_hits': 4,
    }


@pytest.mark.parametrize('boundary', ['continuous', 'cut', 'scan', 'unverified', 'no_budget'])
def test_temporal_reuse_is_limited_to_verified_raw_neighbours(boundary):
    from stash_ai.recognition.perspective_shots import advance

    boxes = [BOX, HORIZONTAL]
    reads, detections = [], []

    def frame(cue):
        colour = 245 if boundary == 'cut' and cue >= 3 else 4 * cue
        return Image.new('RGB', (160, 100), (colour, 2, 0))

    def read(indices):
        for index in indices:
            reads.append(index)
            yield index, None, frame(index)

    def detect(image, *, faces, force_pose, _defer):
        detections.append(image)
        _defer.append((image, faces, boxes, [.9, .9]))

    source = SimpleNamespace(cues=range(6), frames_indices=read)
    detector = SimpleNamespace(detect=detect, config=cache_settings())
    options = dict(rf_temporal_limbs=True, rf_local_retry=False,
                   max_retry_jobs_per_cue=1 if boundary == 'no_budget' else 16)
    model = pipeline(PROPOSALS, pose=PixelPose(), **options)
    with ExitStack() as stack:
        previous = None
        frames = []
        for cue in range(5):
            image = stack.enter_context(frame(cue))
            previous = advance(image, cue, previous, evidence=True)
            image._recognition_scan = 'other' if boundary == 'scan' and cue >= 3 else 'scan'
            image._recognition_cue_signature = previous
            if boundary == 'unverified' and cue == 3:
                image._recognition_cue_signature = (*previous[:4], False)
            image._recognition_pose_source = source, detector
            if cue:
                frames.append((image, boxes))
        scalar = pipeline(PROPOSALS, pose=PixelPose(), **options)
        expected = [scalar.predict(*item) for item in frames]
        assert len(reads) == (0 if boundary == 'no_budget' else 8)
        reads.clear()
        detections.clear()
        with profiling.pipeline_scope(True):
            result = model.predict_many(frames)
            counts = profiling.pipeline_snapshot()['counts']
        for actual, reference in zip(result, expected, strict=True):
            compare(actual, reference)
        if boundary == 'no_budget':
            assert not reads and not detections
            assert 'rf_neighbour_reuses' not in counts
        elif boundary == 'continuous':
            assert reads == [0, 5] and len(detections) == 2
            assert counts['rf_neighbour_reuses'] == 6
        else:
            assert reads == [0, 3, 2, 5]
            assert counts['rf_neighbour_reuses'] == 4


@pytest.mark.parametrize('fail', [False, True])
def test_sam_reuses_features_only_within_one_cue_and_cleans_up_on_error(fail):
    from contextlib import contextmanager

    events = []

    @contextmanager
    def encode(image):
        events.append('encode')
        try:
            yield SimpleNamespace(predict=decode)
        finally:
            events.append('reset')

    def decode(positive, negative):
        events.append('decode')
        if fail and events.count('decode') == 2:
            raise RuntimeError('invalid prompt')
        return (mask() if positive[0, 0] < 60 else mask(60, 100)), .95

    model = pipeline([(2, mask(20, 67), .99), (3, mask(53, 100), .99)],
                     rf_sam_fallback=True, rf_local_retry=False, rf_rotation='off',
                     min_prompt_points=2, max_prompt_points=2, max_negative_prompt_points_per_neighbor=0)
    model.sam = SimpleNamespace(frame=encode)
    boxes = [BOX, [60, 10, 100, 90]]
    with Image.new('RGB', (160, 100)) as a, Image.new('RGB', (160, 100)) as b:
        if fail:
            with pytest.raises(RuntimeError, match='invalid prompt'):
                model.predict_many([(a, boxes), (b, boxes)])
        else:
            for row in model.predict_many([(a, boxes), (b, boxes)]):
                assert all(record['rf_sam'] and record['mask_valid'] for record in row[3])
        assert not hasattr(a, '_rf_state') and not hasattr(b, '_rf_state')
        assert events == ['encode', 'decode', 'decode', 'reset'] * (1 if fail else 2)


@pytest.mark.parametrize(('batch_size', 'expected_batches'), [(3, [3, 3, 2]), (4, [4, 4]), (8, [8])])
@pytest.mark.parametrize('rotation', ['off', 'targeted'])
def test_mask_first_batches_the_masked_pose_pass_across_cues(batch_size, expected_batches, rotation):
    from stash_ai.recognition.pose_masks import ConfidencePose, PoseMasks
    from stash_ai.recognition.rf_workflow import wrap

    class Raw(PixelPose):
        def predict_many(self, frames):
            return [row[:2] for row in super().predict_many(frames)]

    def make():
        raw = Raw()
        raw.batch_size = batch_size
        pose = ConfidencePose(raw)
        proposals = [(2, mask(), .99), (3, mask(60, 100), .99)]
        base = pipeline(proposals, pose=pose, rf_rotation=rotation, pose_second_pass=True,
                        mask_keypoint_filtering=True, min_keypoint_score=.45, min_presence=0., min_visibility=0.)
        owner = PoseMasks(pose, base.refined.segmenter, base.settings)
        return wrap(DeduplicatedPMPose(pose, dedup(), owner), owner, None, 'cpu'), raw

    # Both people have full skeletons. Slight overlap prevents the shortcut
    # for isolated people, so every cue needs two more masked pose inputs.
    with ExitStack() as stack:
        frames = [(stack.enter_context(Image.new('RGB', (160, 100), (v, 0, 0))),
                   [[20, 10, 62, 90], [60, 10, 100, 90]]) for v in (0, 20, 40, 60)]
        scalar, _ = make()
        expected = [scalar.predict(*frame) for frame in frames]
        model, raw = make()
        result = model.predict_many(frames)
        assert [n for _, n in raw.calls] == [8, *expected_batches]
        for (image, _), actual, reference in zip(frames, result, expected, strict=True):
            compare(actual, reference)
            assert all(record['status'] == 'refined' for record in actual[3])
            assert not hasattr(image, '_rf_state')


def test_rf_masked_pass_failure_cleans_window_and_drops_pending_jobs():
    from tests.test_recognition_profile3_batching import BatchedPose

    class Flaky(BatchedPose):
        batch_size = 4
        fail = True

        def predict_many(self, frames):
            if self.fail and frames and len(frames[0]) == 3:
                self.fail = False
                raise RuntimeError('masked pose failed')
            return super().predict_many(frames)

    raw = Flaky()
    model = pipeline([(2, mask(), .99), (3, mask(60, 100), .99)], pose=raw, rf_rotation='off',
                     pose_second_pass=True, min_presence=0., min_visibility=0.)
    with ExitStack() as stack:
        frames = [(stack.enter_context(Image.new('RGB', (160, 100))),
                   [[20, 10, 62, 90], [60, 10, 100, 90]]) for _ in range(2)]
        with pytest.raises(RuntimeError, match='masked pose failed'):
            model.predict_many(frames)
        assert all(not hasattr(image, '_rf_state') for image, _ in frames)
        assert model.refined.segmenter.masks is None
        raw.calls.clear()
        assert len(model.predict_many(frames)) == 2
        assert raw.calls == [('first', 4), ('masked_batch', 4)]
