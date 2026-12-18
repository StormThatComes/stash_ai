from types import SimpleNamespace
import pytest

from stash_ai.recognition.config import defaults
from stash_ai.recognition.sapiensid_backend import SapiensIDFaces
from tests.test_recognition_rf_workflow import pipeline, mask
from tests.test_rf_seg_rotation import frame, proposals

WIDE = [20, 10, 100, 90]
SPLIT = [(1, mask(), .95), (2, mask(60, 100), .8)]


def detector():
    model = object.__new__(SapiensIDFaces)
    data = defaults()
    pose = data['sapiensid']['pose']
    pose.update(backend='pmpose')
    pose['refinement'].update(enabled=True, rf_recover_pair=True)
    model.config = SimpleNamespace(data=data)
    return model


@pytest.mark.parametrize('boxes', [[], [WIDE]])
def test_pair_runs_pose_and_preserves_score_source_and_input(boxes):
    model = pipeline(SPLIT, rf_recover_pair=True, rf_rotation='off', rf_local_retry=False)
    snapshot = list(boxes)
    with frame() as image:
        result = model.predict(image, boxes)
        assert not hasattr(image, '_rf_state')
        persons = detector()._people(boxes, [.98]*len(boxes), *result)
        assert [p['score'] for p in persons] == [.95, .8]
        assert all(p['score_source'] == 'rf_segmentation' for p in persons)
        assert all(r['retry_budget']['used']['rf_pair_pose'] == 2 for r in result[3])
        assert boxes == snapshot


def test_empty_frame_never_spends_beyond_quota_or_overrides_limit():
    model = pipeline(SPLIT, rf_recover_pair=True, rf_rotation='off', max_retry_jobs_per_cue=2)
    with frame() as image:
        assert model.predict(image, [])[3] == []
        model.config = detector().config
        model.config.data['sapiensid']['pose']['max_people_per_frame'] = 1
        assert model.predict(image, [])[3] == []
        assert model.refined.segmenter.frames == 0


def test_one_silhouette_does_not_trigger_extra_rotations(monkeypatch):
    calls = proposals(monkeypatch)
    model = pipeline(rf_recover_pair=True, rf_seg_rotation_retry=True, rf_local_retry=False,
                     rf_rotation='off')
    with frame() as image:
        assert len(model.predict(image, [WIDE])[3]) == 1
    assert calls == [0]


def test_no_pair_promotion_without_two_independent_cores(monkeypatch):
    from stash_ai.recognition import rf_pair_recovery
    model = pipeline(SPLIT, rf_recover_pair=True, rf_rotation='off', rf_local_retry=False)
    with frame() as image:
        monkeypatch.setattr(rf_pair_recovery, 'supported', lambda *args: False)
        row = model.predict(image, [WIDE])
        assert len(row[3]) == 1 and 'rf_recovered_score' not in row[3][0]
        assert row[3][0]['rf_pair_retry']['result'] == 'unconfirmed'
        assert not hasattr(image, '_rf_state')


def test_mixed_empty_and_single_frames_keep_order_and_share_retry_limits():
    model = pipeline(SPLIT, rf_recover_pair=True, rf_rotation='off', rf_local_retry=False)
    with frame() as a, frame() as b, frame() as c:
        c._rf_detection_skipped = True
        empty, single, skipped = model.predict_many([(a, []), (b, [WIDE]), (c, [])])
        assert [len(row[3]) for row in (empty, single, skipped)] == [2, 2, 0]
        assert empty[3][0]['retry_budget']['used'] == {'rf_pair_search': 1, 'rf_pair_pose': 2}
        assert single[3][0]['retry_budget']['used'] == {'rf_pair_pose': 2}


def test_overlapping_box_needs_exclusive_measured_torsos():
    from stash_ai.recognition.rf_pair_recovery import supported
    from stash_ai.recognition.rf_instances import Proposal
    from tests.test_recognition_pose_refinement import prediction, pose_points
    model = pipeline(SPLIT, rf_recover_pair=True, rf_rotation='off', rf_local_retry=False)
    with frame() as image:
        row = model.predict(image, [WIDE])
        copied = prediction([pose_points(), pose_points()])
        assert not supported((*copied, row[3]), [Proposal(*t) for t in SPLIT], model.settings)
