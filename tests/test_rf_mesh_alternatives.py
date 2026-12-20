import pytest
from stash_ai.recognition import rf_mesh_prompts
from tests.test_rf_mesh_prompts import pipeline
from tests.test_rf_negative_mask import mask, predict


@pytest.mark.parametrize('jobs,n', [(16,2), (3,1)])
def test_unique_decodes_only_and_reserve_paired_retry(monkeypatch, jobs, n):
    def evidence(state, *args, **kwargs):
        original = [mask()]
        state.mesh_alternatives = [(('RF',), original), (('boxes',), [mask(20, 56)]),
                                   (('RF+points',), original)]
        return original
    monkeypatch.setattr(rf_mesh_prompts, 'evidence', evidence)
    w, _ = pipeline(rf_contact_mesh_multi_candidates=True, max_retry_jobs_per_cue=jobs)
    row, = predict(w)
    assert row['rf_mesh_generation']['variants'][-1]['mesh'] == 'duplicate_prompts'
    assert row['retry_budget']['used']['rf_contact_mesh_candidate'] == n
    assert row['rf_negative']['mesh_variant'] == ['RF']
    assert [c['mesh_variant'] for c in row['rf_contact_candidates']] == [['RF'], ['boxes']][:n]
    assert all(c['mesh_retained'] >= .9 for c in row['rf_contact_candidates'])
    assert row['mask_pixels'] == mask().sum()
