from stash_ai.recognition.pose_refinement_config import contract
from tests.test_recognition_rf_workflow import pipeline
from tests.test_rf_pair_recovery import WIDE, SPLIT, detector
from tests.test_rf_seg_rotation import frame


def test_local_pair_retains_unrelated_detector_score():
    model = pipeline(SPLIT, rf_contact_recovery=True, rf_rotation='off', rf_local_retry=False)
    boxes = [WIDE, [110, 10, 155, 90]]
    with frame() as image:
        row = model.predict(image, boxes)
    assert len(row[3]) == 3
    assert row[3][0]['rf_contact_check']['result'] == 'recovered'
    backend = detector()
    backend.config.data['sapiensid']['pose']['refinement']['rf_contact_recovery'] = True
    people = backend._people(boxes, [.95, .63], *row)
    assert [p['score'] for p in people] == [.95, .8, .63]
    assert 'score_source' not in people[-1]


def test_local_recovery_budget_and_legacy_contract():
    assert 'rf_contact_recovery' not in contract(pipeline().settings)
    model = pipeline(SPLIT, rf_contact_recovery=True, rf_rotation='off',
                     max_retry_jobs_per_cue=1, rf_local_retry=False)
    with frame() as image:
        row = model.predict(image, [WIDE])
        assert len(row[3]) == 1
        assert row[3][0]['rf_contact_check']['result'] == 'budget'
