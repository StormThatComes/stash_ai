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


def test_joint_withdrawal_only_preserves_independently_verified_peer():
    import numpy as np
    from stash_ai.recognition.mask_candidates import _pack, _withdraw_correction, shared_masks
    masks = np.zeros((2, 20, 40), bool)
    masks[0, :, :25] = True
    masks[1, :, 15:] = True
    points = np.zeros((2,17,2))
    cores = [[5,6],[5,6]]
    points[0,5:7] = [(3,5),(5,5)]
    points[1,5:7] = [(30,5),(35,5)]
    evidence = [r[ks] for r,ks in zip(points,cores)]
    check = dict(result='applied', rf_reason='foreign_core_in_mask', supported_joints=4,
                 retained_joints=4, alternative='original_rejected')
    for scenario in ('safe','seed','joint','both','failed','fallback','sparse'):
        edits = [dict(mask_instance=2, rf_negative=check), dict(mask_instance=3)]
        records = [dict(rf_negative_check=check), {}]
        witnesses = list(evidence)
        active = list(cores)
        if scenario == 'seed':
            records[1]['rf_seed'] = [30,5]
        if scenario == 'both':
            edits[1]['rf_negative'] = check
        if scenario == 'failed':
            records[1]['reason'] = 'foreign_core_in_mask'
        if scenario == 'joint':
            witnesses[0] = np.array([[3,5],[5,5],[20,5]])
        if scenario == 'fallback':
            edits[1]['rf_original_fallback'] = True
        if scenario == 'sparse':
            active[1] = [5]
        candidates = {i:_pack(m, (0,0,40,20), [], 0, .9, edits[i]) for i,m in enumerate(masks)}
        conflicts = shared_masks(candidates, witnesses)
        assert conflicts == {0,1}
        _withdraw_correction(candidates, records, conflicts, witnesses, active, points)
        assert conflicts == ({0} if scenario == 'safe' else {0,1})
        result = project(records[0])
        assert result['joint_check']['overlap_pixels'] == 200
        assert result['joint_check']['peer_preserved'] == (scenario == 'safe')
        assert result['alternative'] == 'original_rejected' and result['lost_joints'] == 0


def test_negative_ownership_changes_cache_key_and_keeps_old_rivals():
    from types import SimpleNamespace
    from stash_ai.recognition.config import defaults
    from stash_ai.recognition.pose_refinement_config import previous_negative_ownership
    from stash_ai.recognition.body_observations import contract, compatible_contracts
    cfg = SimpleNamespace(data=defaults())
    body = cfg.data['sapiensid']
    body['collection'].update(enabled=True, measure_kim_blur=True)
    body['pose'].update(backend='pmpose', detector='rfdetr_xl')
    body['pose']['refinement'].update(enabled=True, backend='rfdetr_seg_large', mode='all',
                                      rf_mask_first=True, rf_local_retry=True, rf_negative_enabled=True)
    compatible = compatible_contracts(cfg)
    for version in ('validated-original-v1', 'joint-withdrawal-v2'):
        with previous_negative_ownership(version):
            old = contract(cfg)
        assert old != contract(cfg) and old in compatible[1:]
    body['pose']['refinement']['rf_negative_enabled'] = False
    current = contract(cfg)
    with previous_negative_ownership():
        assert contract(cfg) == current
