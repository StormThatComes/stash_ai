"""Small VTT masks. No detector, video or model downloads."""
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import rf_contact as contact, rf_contact_consensus as consensus
from stash_ai.recognition import rf_contact_rtmo as rtmo, rf_mesh_quality, rf_mesh_review
from stash_ai.recognition import rf_contact_signals, rf_pose_risk, rf_mesh_temporal
from stash_ai.recognition import rf_instances as rf, rf_single_box as single
from stash_ai.recognition import rf_mask_lifecycle, rf_workflow
from stash_ai.recognition.refinement_budget import budget
from stash_ai.recognition.rf_seg_rotation import Pair
from tests.test_recognition_rf_workflow import BOX, pipeline, mask
from tests.test_recognition_pose_refinement import pose_points, prediction


@pytest.mark.parametrize('end', [(146,2),(2,146),(146,146),(69,146)])
def test_no_missed_limb_gaps_and_no_penalty_for_preexisting_damage(end):
    before = np.ones((150,150),bool)
    xy = pose_points()
    xy[5], xy[7] = [2,2], end
    valid = np.isin(np.arange(17),[5,7])
    for n in range(3,144):
        after = before.copy()
        after.swapaxes(0,int(end[0] == 146))[n:n+3] = False
        assert not consensus.preserved(before,after,xy,valid)
        assert consensus.preserved(after,after,xy,valid)


def test_cut_requires_both_views_in_the_same_component():
    raw = np.ones((100,160),bool)
    xy = pose_points()
    remove = np.zeros_like(raw)
    remove[40:51,95:108] = remove[40:51,138:152] = True
    proposals = iter([~remove,remove]*4)
    workflow = NS(settings=dict(rf_negative_min_mask_score=.7,rf_negative_max_removed_fraction=.3),
                  prompted=lambda *args: (next(proposals),.9))
    report = dict(own=xy[[5,6,11,12]].tolist(),consensus_pose=list(enumerate(xy.tolist())),
                  island_views=[dict(angle=0,rival=[[100,42],[104,47]]),
                                dict(angle=90,rival=[[101,42],[104,46]])])
    out = consensus.decode(workflow,None,raw,report)
    assert report['removed_pixels'] == 143 and out[:,130:].all()
    report['island_views'][1]['rival'] = [[141,42],[144,46]]
    assert consensus.decode(workflow,None,raw,report) is None
    assert report['result'] == 'no_safe_consensus'


def test_half_torso_cannot_justify_a_distant_cut():
    raw = np.ones((100,160),bool)
    result = raw.copy()
    result[75:90,70:90] = False
    views = [dict(rival=[[75,80],[80,81]]),dict(rival=[[74,81],[80,82]])]
    report = {}
    valid = np.isin(np.arange(17), [0,5,6,7,8])
    assert consensus.skeleton(raw,pose_points(),valid) is not None
    assert consensus.connected(raw,result,views,pose_points(),valid,report) is None
    assert report['torso_coverage'] == 'shoulders'


def test_view_order_duplicates_outlier_and_split_clusters():
    a = np.array([[5.,8],[20,8]])
    b = a+[90,0]
    for same in (a[::-1], a[[1,0,1]], a[[0,0]]):
        assert not consensus.views([(.9,0,a),(.85,90,same)],4)
    ranked = [(.96,0,a),(.95,90,b),(.94,180,b+1)]
    trial = {}
    assert not consensus.views(ranked,4,trial=trial)
    assert trial['rtmo_consensus_trial']['angles'] == [90,180]
    assert [v['angle'] for v in consensus.views(ranked,4,explore=True)] == [90,180]
    assert not consensus.views(ranked+[(.9,270,a+1)],4,explore=True)


def test_landmarks_require_a_distinct_match_and_unique_winner():
    m = np.ones((100,160),bool)
    xy = np.zeros((2,17,2))
    scores = np.zeros((2,17))
    xy[0,:2] = [[11,10],[14,12]]
    xy[1,[5,7]] = [[50,50],[63,50]]
    scores[0,0] = scores[1,5] = scores[1,7] = 1
    def check():
        return rtmo.anchors(m,xy,scores,[.9,.9],np.array([[10.,9],[12,11]]),3)
    assert check() is None
    scores[0,1] = 1
    xy[0,1] = xy[0,0]
    assert check() is None
    xy[0,1] = [14,12]
    assert check()
    scores[1,:2] = 1
    xy[1,:2] = xy[0,:2]
    assert check() is None


@pytest.mark.parametrize('enabled,agree,cached,n',[(True,True,False,2),(True,False,False,4),
                                                  (False,True,False,4),(True,True,True,2)])
def test_decoder_reserve_releases_unused_rotation_budget(enabled,agree,cached,n):
    with Image.new('RGB',(160,100)) as im:
        state = NS(image=im,settings=dict(max_retry_jobs_per_cue=6,rf_contact_islands=enabled),
                   indices=[0],trace=[dict(contact_signals=['unsupported_area'])])
        def view(angle):
            return angle,angle,None,None
        if cached:
            state.rtmo_rgb = view(0)
        def hit(mask,angle,*args):
            points = np.array([[40,40],[50,50]]) + (int(angle != 0) if agree else angle)
            return .95, points
        with patch.object(rtmo,'_predict',side_effect=lambda s,i,a,o:view(a)) as invoke, \
                patch.object(rtmo,'anchors',side_effect=hit):
            for _ in range(2):
                rtmo.rivals(state,0,None,None,2)
            assert n <= len(state.rtmo_views) <= n+int(cached)
            assert invoke.call_count == len(state.rtmo_views)-int(cached)
            assert budget(im,state.settings).admit('rf_negative_mask',4) == (enabled and agree)


def test_unsafe_pair_cannot_take_the_last_scoring_slot():
    def pair(a,b):
        return Pair(0,(rf.Proposal(0,mask(a,a+40),.95),rf.Proposal(1,mask(b,b+40),.9)),.98,.98)
    wrong, good = pair(20,60), pair(60,115)
    state = NS(settings=dict(max_mask_combinations=1))
    original = (None,None,None,[dict(detector_bounds=BOX)])
    for order in [[wrong,good],[good,wrong]]:
        assert contact._shortlist(state,iter(order),original,[],[0],{}) == [good]
    stream = iter([wrong,wrong,good])
    assert not contact._shortlist(state,stream,original,[],[0],{})
    assert next(stream) is good


def test_adaptive_checks_scaled_projection_support():
    xy = pose_points()
    for size,expected in [(8,False),(80,True)]:
        plane = np.zeros((50,80),bool)
        plane[:size//2,-size:] = True
        metrics,score = rf_mesh_quality.measure(xy,plane,[0,0,160,100],(160,100),
            (xy,np.ones(17,bool)),mask=np.ones((100,160),bool))
        assert rf_mesh_review.full_support([NS(metrics=metrics,score=score)]) == expected


@pytest.mark.parametrize('second,accepted', [('hole',True),('negative',True),('tie',False),('both_bad',False)])
def test_retry_filters_before_ranking_without_redecoding(second,accepted):
    cfg = NS(data={'sapiensid':dict(pose={'refinement':dict(enabled=True,rf_mask_first=True,
            rf_local_retry=True,mode='all')},collection=dict(enabled=True,measure_kim_blur=True,
            min_person_pixels=10,min_keypoints=4))})
    positive = pose_points()[[5,11]]
    m = mask()
    hole = m.copy()
    hole[35,28] = hole[60,30] = False
    good,other = m.copy(),m.copy()
    if second in ('hole','both_bad'):
        other = hole
    if second == 'both_bad':
        good = hole
    if second == 'negative':
        good[42,40] = False
    pool = [rf.Proposal(1,good,.9),rf.Proposal(2,other,.9)]
    settings = pipeline(rf_local_retry=True).settings
    with Image.new('RGB',(160,100)) as im:
        state = NS(image=im,size=im.size,workflow=NS(config=cfg),settings=settings,bounds=[BOX],
                   trace=[{}],matches={},tried_rois=set())
        rec = dict(support_indices=[5,11],first_pass_pixels=pose_points())
        with patch.object(rf_workflow,'extract',return_value=pool) as extract:
            result = rf_mask_lifecycle.retry_supported(state,0,positive,
                [[40,42]] if second == 'negative' else [],rec,'missing_prompt_support')
            assert bool(result) == accepted
            if result:
                assert result[0] is pool[0]
            assert extract.call_count == 1
        if second == 'hole':
            assert state.trace[0]['local_retry']['torso_trial'] == 'unique'
            for indices in ([5,7],[5,6]):
                rec['support_indices'] = indices
                assert rf.torso_trial(BOX,pool,settings,rec,positive,[]) == 'unverified'
            rec['support_indices'] = [5,11]
            assert rf.torso_trial(BOX,pool,settings,rec,positive,[[40,42]]) == 'ambiguous'


def test_control_is_reproducible_without_aligning_to_scene_remainders():
    controls = []
    for scene in range(128):
        items = [i for i in range(256) if single.control_slot(scene,i)]
        assert len(items) == 16 and items == sorted(i for i in reversed(range(256)) if single.control_slot(scene,i))
        controls.extend(i % 16 for i in items)
    assert set(controls) == set(range(16))
    assert abs(controls.count(0)/len(controls)-1/16) < .02


@pytest.mark.parametrize('value,allowed',[(.19996,False),(.2,True),(.20004,True)])
def test_rounded_value_is_display_only(value,allowed):
    with Image.new('RGB',(160,100)) as im:
        state = NS(image=im,settings={'rf_contact_roi_retry':True},trace=[{}],indices=[0],pool=[],
                   contact_points=(pose_points()[None],np.ones((1,17),bool),[BOX]))
        with patch.object(rf_pose_risk,'unsupported',return_value=value), \
                patch.object(single,'signals',return_value=(None,[])):
            rf_contact_signals.measure(state,0,mask())
        assert state.trace[0]['contact_unsupported'] == .2
        assert ('unsupported_area' in state.trace[0]['contact_signals']) == allowed


@pytest.mark.parametrize('peers,status', [([1],'single'),([1,1],'single'),([1,2],'agreed'),([1,3],'conflict')])
def test_temporal_distinguishes_single_repeated_and_conflicting_sources(peers,status):
    xy = pose_points()
    now = (None,[(BOX,dict(enumerate(xy)))])
    state = NS(contact_window=(peers,now),settings={'rf_contact_mesh_temporal':True})
    def borrow(other,*args,local,projected):
        for k, point in local.items():
            projected[k] = point + (50 if other == 3 else 0)
    report = {}
    with patch.object(rf_mesh_temporal,'borrow',side_effect=borrow):
        refs = rf_mesh_temporal.references(state,[BOX],[(xy,np.ones(17,bool))],report)
    assert report['mesh_temporal_support'][0]['15']['status'] == status
    assert bool(refs) == (status != 'conflict')


def test_pair_overhang_is_only_reported_with_independent_head():
    parts = mask(20,60)
    parts[10:20,90:135] = parts[40:50,90:135] = True
    state = NS(settings={},trace=[{}],indices=[0],pool=[],
               contact_points=(pose_points()[None],np.ones((1,17),bool),[BOX]))
    for heads in ([1,2], []):
        with patch.object(single,'signals',return_value=(None,heads)):
            rf_contact_signals.measure(state,0,parts)
        trace = state.trace[0]
        assert 'unsupported_area' not in trace.get('contact_signals',())
        assert bool(trace.get('confirmed_overhang_trial',{}).get('flagged')) == bool(heads)


def test_confirmed_width_trials_existing_pool_once_without_charging_a_forward():
    with Image.new('RGB',(160,100)) as im:
        im._recognition_cue_signature = (3,0)
        settings = pipeline(rf_local_retry=True,rf_rerank_candidates=False,rf_single_box_risk=True).settings
        trace = dict(contact_signals=['wide_limb'],contact_priority='confirmed')
        state = NS(settings=settings,active={0},trace=[trace],bounds=[BOX],size=im.size,image=im,pool=[],matches={})
        with patch.object(single,'signals',return_value=(None,[])), \
                patch('stash_ai.recognition.rf_rerank.splits',return_value=[NS(query=5)]) as check:
            single.retry(state,prediction([pose_points()]))
            assert trace['local_retry']['confirmed_trial'] == [5]
            assert not budget(im,settings).used
            state.trace = [dict(contact_signals=['wide_limb'],contact_priority='observe')]
            single.retry(state,prediction([pose_points()]))
            assert check.call_count == 1


def test_control_slot_is_part_of_the_final_pose_cache_key(tmp_path):
    from contextlib import closing
    from stash_ai.recognition.cached_pose import Pose
    from stash_ai.recognition.inference_cache import Store, using
    from tests.test_recognition_rf_batching import cache_settings, PixelPose, PROPOSALS
    cfg = cache_settings(rf_local_retry=True,rf_unsupported_area=True)
    model = pipeline(PROPOSALS, pose=PixelPose(), **cfg.data['sapiensid']['pose']['refinement'])
    with Image.new('RGB',(160,100)) as im, closing(Store(tmp_path/'cache.sqlite',2**22)) as store, using(store):
        cached = Pose(model,cfg,'cpu')
        im._recognition_scan = 's'
        i = next(i for i in range(16) if single.control_slot('s',i))
        for cue in [i,(i+1)%16,(i+2)%16,i]:
            im._recognition_cue_signature = (cue,0,'')
            cached.predict(im,[BOX])
        assert model.refined.segmenter.frames == 2


def test_trial_report_excludes_prompt_data():
    from stash_ai.recognition.mask_attempts import contact_review, history
    record = dict(rf_pose=dict(local_retry=dict(control=True,budget_before=4,confirmed_trial=[12,15]),
                               rtmo_consensus_trial=dict(status='alternative',angles=[0,180])),
                  rf_mesh_generation=dict(mesh_temporal_support=[{'9':dict(status='single',sources=1)}]))
    assert contact_review(record) == dict(control=True,budget_before=4,rotations='alternative')
    projected = history(record,dict(torso_coverage='hips'),False)
    assert projected['torso_coverage'] == 'hips'
    assert projected['mesh_generation']['temporal_support'] == dict(single=1)


def test_control_report_stratifies_budget_without_counting_missing_rows(tmp_path):
    from zipfile import ZipFile
    import json
    from benchmarks.vtt_mesh_cost import controls
    path = tmp_path/'masks.zip'
    with ZipFile(path,'w') as archive:
        rows = [dict(kind='body',contact_trials=dict(budget_before=n,control=c))
                for n,c in [(2,True),(2,False),(1,False)]]
        archive.writestr('observations.jsonl','\n'.join(map(json.dumps,[*rows,{}])))
    result = controls(path)['by_initial_budget']
    assert result['2']['control']==result['2']['other']==result['1']['other']==1
    assert not result['1']['control']
