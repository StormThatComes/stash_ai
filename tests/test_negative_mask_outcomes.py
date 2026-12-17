import json

from benchmarks.negative_mask_outcomes import summarize
from stash_ai.recognition.fragmentation_records import negative_mask
from tests.test_rf_negative_mask import predict, workflow


def project(row):
    return negative_mask({'pose_refinement': row})


def test_paired_decode_is_separate_from_final_ownership():
    row, = predict(workflow())
    check = project(row)
    assert check['source'] == 'unassigned_face'
    assert check['scores'] == [.91, .94]
    assert check['before_pixels'] == check['after_pixels'] * 2
    assert check['retained_joints'] == check['supported_joints'] > 0
    assert check['final'] == 'corrected'
    assert 'query' not in check and 'digest' not in check and 'own' not in check
    assert project(dict(row, rf_negative=None))['final'] == 'original'
    blocked = project(dict(row, mask_conflict=True, mask_valid=False))
    result = summarize([dict(kind='body', negative_mask=c) for c in (check, blocked, None)])
    assert result['paired_decodes'] == 2 and result['without_record'] == 1
    assert result['transitions'] == {'applied/corrected': 1, 'applied/ownership_conflict': 1}
    json.dumps(result, allow_nan=False)


def test_refusals_do_not_look_like_selected_corrections():
    model = workflow()
    model.sam.scores[0] = .2
    row, = predict(model)
    check = project(row)
    assert (check['result'], check['final']) == ('low_sam_score', 'original')
    row, = predict(workflow(max_retry_jobs_per_cue=1))
    assert project(row)['scores'] is None
    assert project(row)['result'] == 'shared_retry_budget'
    assert project({}) is None
