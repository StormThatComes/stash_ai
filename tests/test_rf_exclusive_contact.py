"""Globally assigned, partially overlapping RF masks with copied raw poses."""
from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import pose_refinement_config as rules
from stash_ai.recognition.body_observations import compatible_contracts, contract
from stash_ai.recognition.config import defaults
from tests.test_recognition_rf_workflow import pipeline, prediction, pose_points, mask


def contact(overlap=10, *, fail=False, copied=True, reverse=False, **settings):
    a, b = mask(20, 60+overlap), mask(60, 110)
    boxes = [[20, 10, 70, 90], [60, 10, 110, 90]]
    if reverse:
        boxes.reverse()
    seen = []

    def predict(frames):
        result = []
        for image, (box,) in frames:
            isolated = image.getpixel((0, 0)) == (255,)*3
            if isolated:
                assert image.getpixel((65, 50)) == (255,)*3
                seen.append(box[0])
            shift = 54 if box[0] == 60 and (not copied or isolated and not fail) else 0
            points = pose_points() + [shift, 0]
            if not isolated and copied:
                points[[5, 6, 11, 12], 0] = 63
            result.append(prediction(points))
        return result

    flow = pipeline([(31, a, .99), (44, b, .65)], SimpleNamespace(batch_size=2, predict_many=predict),
                    mode='all', rf_rotation='off', min_prompt_points=1, **settings)
    with Image.new('RGB', (160, 100)) as image:
        rows = flow.predict(image, boxes)[3]
    return (rows[::-1] if reverse else rows), seen


@pytest.mark.parametrize('reverse', [False, True])
def test_pair_needs_two_measured_poses_without_shared_pixels(reverse):
    rows, seen = contact(reverse=reverse)
    assert sorted(seen) == [20, 60]
    assert all(r.get('mask_valid') for r in rows)
    assert [r['mask_instance'] for r in rows] == [31, 44]
    assert [r['rf_peers'] for r in rows] == [[44], [31]]
    assert all(r['rf_pose']['contact_split'] == 'exclusive_pose' for r in rows)


@pytest.mark.parametrize('options', [dict(overlap=23), dict(copied=False), dict(rf_local_retry=False),
                                     dict(rf_soft_masks=False),dict(max_retry_jobs_per_cue=1)])
def test_shared_foreground_or_insufficient_budget_cannot_force_pair(options):
    rows, seen = contact(**options)
    assert not seen
    assert not any(r['rf_pose'].get('contact_split') for r in rows)


def test_failed_second_pose_does_not_replace_first():
    rows, seen = contact(fail=True)
    assert seen == [20, 60]
    assert not any(r['rf_pose'].get('contact_split') for r in rows)


def test_legacy_pair_is_only_a_rival():
    cfg = SimpleNamespace(data=defaults())
    pose = cfg.data['sapiensid']['pose']
    pose.update(backend='pmpose', detector='rfdetr_xl')
    pose['refinement'].update(enabled=True, backend='rfdetr_seg_large', rf_mask_first=True, mode='all')
    with rules.previous_frame_ownership(4):
        prior = contract(cfg)
    assert prior != contract(cfg)
    assert prior in compatible_contracts(cfg)[1:]


def _confident_overlap(monkeypatch, prefer):
    from stash_ai.recognition import rf_instances as rf, rf_workflow
    raw = [rf.Proposal(query, mask(l, r), score,
                       np.full((100, 160), 255 if query == prefer else 130, np.uint8))
           for query, l, r, score in [(31, 20, 70, .99), (44, 60, 110, .65)]]
    monkeypatch.setattr(rf_workflow, 'extract', lambda *_: raw)
    return raw


@pytest.mark.parametrize('prefer', [31, 44])
@pytest.mark.parametrize('reverse', [False, True])
def test_confident_shared_pixels_never_reenter_copied_pose_pair(monkeypatch, prefer, reverse):
    from stash_ai.recognition.rf_selection import Replay
    raw = _confident_overlap(monkeypatch, prefer)
    rows, _ = contact(reverse=reverse)
    flow = pipeline()
    for row, own, rival in zip(rows, raw, reversed(raw)):
        expected = own.mask & ~rival.mask
        assert row['mask_valid'] and row['mask_pixels'] == expected.sum()
        assert row['rf_exclusive_peers'] == [rival.query]
        replay = Replay(flow, None)
        assert np.array_equal(replay.predict_record(row, [], [])[0], expected)
        assert replay.predict_record(dict(row, rf_peers=[]), [], []) is None
        assert replay.predict_record(dict(row, rf_roi=[0, 0, 160, 100]), [], []) is None
    assert raw[0].mask[50, 65] and raw[1].mask[50, 65]


def test_legacy_pose_only_marker_keeps_soft_replay(monkeypatch):
    from stash_ai.recognition.rf_selection import Replay
    _confident_overlap(monkeypatch, 31)
    row = dict(mask_instance=31, rf_peers=[44], rf_pose=dict(contact_split='exclusive_pose', query=31))
    assert Replay(pipeline(), None).predict_record(row, [], [])[0][50, 65]


def test_exclusive_mask_revision_preserves_preceding_gallery_as_rival():
    cfg = SimpleNamespace(data=defaults())
    pose = cfg.data['sapiensid']['pose']
    pose.update(backend='pmpose', detector='rfdetr_xl')
    pose['refinement'].update(enabled=True, backend='rfdetr_seg_large', rf_mask_first=True, mode='all')
    with rules.previous_frame_ownership(11):
        prior = contract(cfg)
    assert prior != contract(cfg) and prior in compatible_contracts(cfg)[1:]
    pose['refinement']['rf_soft_masks'] = False
    with rules.previous_frame_ownership(11):
        old = contract(cfg)
    assert old == contract(cfg)


def test_report_distinguishes_mask_exclusion_from_pose_only(monkeypatch):
    from stash_ai.recognition.fragmentation_records import quality_record
    from stash_ai.recognition.rf_mask_lifecycle import trace
    _confident_overlap(monkeypatch, 31)
    row = contact()[0][0]
    def report():
        return quality_record(dict(rf_quality=trace(row, None, None)))['rf_quality']
    assert report()['exclusive_mask_peers'] == 1
    row.pop('rf_exclusive_peers')
    assert report()['contact_split'] == 'exclusive_pose'
    assert 'exclusive_mask_peers' not in report()
