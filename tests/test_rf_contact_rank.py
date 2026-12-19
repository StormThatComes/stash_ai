from stash_ai.recognition.rf_contact_rank import rank, preserves
from stash_ai.recognition.rf_instances import Proposal
from stash_ai.recognition.rf_seg_rotation import Pair
from tests.test_recognition_rf_workflow import pipeline
from tests.test_rf_pair_recovery import SPLIT, WIDE
from tests.test_rf_seg_rotation import frame


def test_rank_recovers_order_and_protects_both_people():
    workflow = pipeline(SPLIT, rf_rotation='off', rf_recover_pair=True)
    with frame() as image:
        row = workflow.predict(image, [WIDE])
    report = {}
    pair = Pair(90, tuple(Proposal(*s) for s in reversed(SPLIT)), 1., .8)
    rank(pair, row, [0, 1], workflow.settings, report)
    assert report['ranked'][0]['queries'] == [1, 2]
    assert report['ranked'][0]['weakest_chain'] > 0
    assert preserves(row, row, [0, 1], workflow.settings)
    repeated = (*row[:3], [row[3][0], row[3][0]])
    assert not preserves(row, repeated, [0, 1], workflow.settings)


def test_combined_rerank_and_bystander_recovery():
    model = pipeline(SPLIT, rf_contact_recovery=True, rf_contact_rank=True,
                     rf_rotation='off', rf_local_retry=False)
    with frame() as image:
        records = model.predict(image, [WIDE, [110, 10, 155, 90]])[3]
    assert len(records) == 3
    assert records[0]['rf_contact_check']['ranked']
