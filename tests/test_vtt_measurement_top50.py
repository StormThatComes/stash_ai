import json
from zipfile import ZipFile
from benchmarks import contact_outcomes, weak_bank_review, frame_controls, core_owner_review
from benchmarks.fixed_controls import location
from benchmarks.negative_mask_outcomes import summarize
from stash_ai.recognition.fragmentation_records import negative_mask


def test_single_paired_and_interrupted_decodes_have_separate_counters():
    def event(n, source):
        data = dict(scores=[.7]*n, source=source, decoder_calls=n, result='applied')
        return dict(kind='body',negative_mask=negative_mask(dict(pose_refinement=dict(rf_negative=data))))
    rows = [event(n,s) for n,s in ((1,'parts'),(2,'peer_keypoints'),(4,'rtmo_island'))]
    summary = summarize(rows)
    assert (summary['decoder_calls'],summary['candidate_decodes'],summary['paired_decodes'])==(7,3,1)
    assert summarize([event(2,'rtmo_island')])['decoder_calls']==2


def test_missing_area_is_not_a_measured_delta():
    old = dict(kind='body',id='old',control=dict(frame='frame',detector=[1,2,3,4]),scene='1',cue=7)
    new = dict(old,id='other',mask_stats=dict(mask_pixels=30),quality=dict(width=7,height=5))
    assert location(old)==location(new)
    for left,right,key in [(old,new,'gained'),(new,old,'lost'),(old,old,'both_missing')]:
        result=frame_controls.compare([left],[right])
        assert not result['changes'] and result['availability']['area'][key]==1
    assert frame_controls.compare([dict(old,mask_stats=dict(mask_pixels=0))],[new])['changes']=={'area':1}


def test_removed_corrections_and_group_specific_reviews(tmp_path):
    def write(path, previous):
        goals=dict(groups=[dict(index=i,members=[dict(identity=owner)]) for i,owner in enumerate('ab')],
                   positive_observations=[dict(group=0,physical_sample=['positive'])],
                   observation_exclusions=[dict(group=0,physical_sample=['x'],requested=['x'])])
        observation=dict(scene='1',cue=1,id='positive',kind='body',member='a' if previous else None,
                         mask_stats=dict(changed_sam3d=True,changed_fov=True) if previous else {})
        row=dict(observation,id='x',cue=2,mask_stats={},member='a' if previous else 'b',
                 decision=dict(status='accepted',reason='body_scene_core',role='anchor') if previous else
                 dict(status='accepted',reason='frozen_face_body_bank',role='auxiliary'))
        with ZipFile(path,'w') as archive:
            archive.writestr('goals.json',json.dumps(goals))
            archive.writestr('runs.json',json.dumps(dict(retained=[])))
            archive.writestr('observations.jsonl','\n'.join(map(json.dumps,[row,observation])))
        return path
    old,new=write(tmp_path/'a.zip',True),write(tmp_path/'b.zip',False)
    results=contact_outcomes.report(new,old)['corrections']
    assert all(results[k]['lost_correct']==1 for k in ('sam3d','fov','any'))
    assert results['any']['removed_unassigned']==1
    assert core_owner_review.review(old)[0]['review_anchors']
    assert weak_bank_review.review(new)['controls']==[]


def test_streamed_json_preserves_format_and_vector_cost_round_trip(tmp_path):
    from stash_ai.recognition.fragmentation_review import document
    from benchmarks.vtt_pair_storage import trial
    value={'entries':['żółć']*10000}
    path=tmp_path/'streamed.zip'
    with ZipFile(path,'w') as archive:
        document(archive,'large',value)
    with ZipFile(path) as archive:
        assert archive.read('large.json').decode()==json.dumps(value,sort_keys=True,indent=2)+'\n'
    result=trial(3)
    assert result['writes']==3 and result['accounted_scene_bytes']==3*(16384+128)
    assert result['sqlite_growth_bytes']>0 and result['wal_before_checkpoint_bytes']>0
