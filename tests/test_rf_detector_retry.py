from types import SimpleNamespace
import pytest

from stash_ai.recognition.rf_detector_retry import threshold, candidates
from stash_ai.recognition.rfdetr_detector import RFDETRDetector
from stash_ai.recognition.inference_contracts import detector as contract
from tests.test_recognition_rfdetr import detections
from tests.test_rf_pair_recovery import detector, SPLIT, pipeline, frame
from tests.test_rf_seg_rotation import BOXES


def model(**options):
    owner = detector()
    pose = owner.config.data['sapiensid']['pose']
    pose.update(detector='rfdetr_xl', score_threshold=.55)
    owner.pose_refiner = pipeline(SPLIT, rf_detector_retry_score=.45, rf_rotation='off',
                                  rf_local_retry=False, **options)
    pose['refinement'] = owner.pose_refiner.settings
    owner._owner = lambda: None
    owner._activate = lambda image, faces, people: people
    owner._prepared_frames = {}
    return owner


def raw(scores):
    torch = pytest.importorskip('torch')
    return SimpleNamespace(boxes=SimpleNamespace(xyxy=torch.tensor(BOXES), conf=torch.tensor(scores)))


@pytest.mark.parametrize('scores', [(.51, .47), (.96, .47)])
def test_retry_retains_actual_detector_confidences(scores):
    owner = model()
    with frame() as image:
        people = owner.detect(image, [], force_pose=True, _result=raw(scores))
        assert [p['score'] for p in people] == pytest.approx(scores)
        assert [p['score_source'] for p in people] == ['rf_detector'] * 2
        assert 'rf_detector_trial' in people[0]['pose_refinement']['retry_budget']['used']
        # Reusing a Pillow object cannot leak a previous reserve.
        assert not owner.detect(image, [], force_pose=True, _result=raw((.35, .37)))


def test_primary_survives_failed_confirmation_or_missing_budget(monkeypatch):
    from stash_ai.recognition import rf_detector_retry
    monkeypatch.setattr(rf_detector_retry, 'confirmed', lambda *args: False)
    for quota in (1, 16):
        owner = model(max_retry_jobs_per_cue=quota)
        with frame() as image:
            people = owner.detect(image, [], force_pose=True, _result=raw((.78, .50)))
            assert len(people) == 1 and people[0]['score'] == pytest.approx(.78)
            assert 'score_source' not in people[0]


def test_decoder_does_not_displace_strong_queries():
    data = detections()
    original = RFDETRDetector._decode(data, [(100, 100)], .55, .7, 2, True)[0].boxes
    retry = RFDETRDetector._decode(data, [(100, 100)], .55, .7, 2, True, retry_score=.45)[0].boxes
    assert retry.conf.tolist() == original.conf.tolist()
    one = RFDETRDetector._decode(data, [(100, 100)], .92, .7, 3, True, retry_score=.84)[0].boxes
    assert one.conf.tolist() == pytest.approx([.95, .90, .85])


def test_retry_is_scoped_to_rf_mask_first_and_does_not_promote_duplicates():
    owner = model()
    pose = owner.config.data['sapiensid']['pose']
    assert threshold(pose) == .45
    assert candidates(pose, (160, 100), [BOXES[0]]*2, [.52, .47], [], []) is None
    assert candidates(pose, (160, 100), [BOXES[0], [100, 15, 140, 50]], [.52, .47], [], []) is None
    active = contract(owner.config)
    pose['refinement']['rf_detector_retry_score'] = .55
    assert threshold(pose) is None and active != contract(owner.config)
    pose['refinement']['rf_detector_retry_score'] = .45
    pose['detector'] = 'yolo'
    assert threshold(pose) is None
