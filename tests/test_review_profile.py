import json
from zipfile import ZipFile

from stash_ai.recognition.command_profile import Capture
from stash_ai.recognition.kim_policy import METHOD
from stash_ai.recognition.review_profile import explain, Timeline, metrics
from tests.test_extended_review import Catalogue, export


def test_kim_absent_bad_channels_conflict_and_skip():
    def detail(q,pose=None,enabled=True,source='verified'):
        return explain(q,dict(pose_refinement=pose),None,dict(measure_kim_blur=enabled),source,'body')
    assert detail({},enabled=False)['reason']=='disabled'
    assert detail({},enabled=False,source='current_configuration_only_historical_unavailable')['required'] is None
    assert detail({})['reason']=='not_recorded'
    row=detail(dict(kim_blur=dict(status='measured',method=METHOD,sharp=.8,motion=.2,blur=.2)))
    assert row['reason']=='invalid_channels' and row['missing']==['defocus']
    q=dict(kim_blur=dict(status='mask_unavailable',region='sam_mask'),
           rf_quality=dict(kim_retry_skip='pose_required'),collection_failures=['person_keypoints'])
    assert detail(q)['attempts']==['skip.pose_required']
    assert detail(q,dict(mask_conflict=True))['reason']=='mask_conflict'
    assert detail(q)['other_failures']==['person_keypoints']
    q['rf_quality'].update(reason='weak_recovery_mask',kim_retry_skip='unsupported_rejection')
    row=detail(q)
    assert row['reason']=='weak_recovery_mask'
    assert row['retry_skip']=='unsupported_rejection'
    assert row['attempts']==['skip.unsupported_rejection']
    assert detail(q,dict(mask_conflict=True))['reason']=='mask_conflict'


def test_missing_capture_distinguishes_cache_hits_from_unknown_history():
    from stash_ai.recognition.review_profile import activity, coverage
    run=dict(counts=dict(scenes_processed=2, scenes_reused=2,face_cues=0,pose_cues=0))
    scenes={'1':dict(total=7),'2':dict(total=3,superseded_since_run=True)}
    info=dict(profiles={},inference=dict(counts={}),body_variants={})
    def result(*runs):
        info['profiles']['linked_activity']=activity(runs)
        return coverage(info,scenes)
    assert result(run)==dict(eligible_cues=7,traced_cues=0,variant_observations=0,
                             inference='no_new_inference',variants='no_new_inference')
    assert result(run,{})['inference']=='unavailable'
    assert result()['variants']=='unavailable'
    run['timeline']=dict(body_variants_requested=False)
    assert result(run)['variants']=='not_requested'
    info['inference']['counts']['cues']=3
    info['body_variants']['observations']=1
    assert result(run)['inference']=='partial' and result(run)['variants']=='recorded'


def test_resource_history_limit_and_selection():
    class Probe:
        def read(self):
            return dict(rss_bytes=21,torch_reserved_bytes=66),{}
    capture=Capture(Probe())
    capture.review=Timeline(limit=2)
    with capture.stage('face_model_load',boundary=True):
        capture.sample()
    row=capture.review.snapshot(capture)
    assert row['dropped']==dict(samples=1)
    assert row['models'][0]['stage']==dict(face_model_load=True)
    assert row['samples'][0]['gauges']['torch_reserved_bytes']==66
    assert metrics(dict(unsafe='private',**{'/local/private':.6,'token':42}))=={}


def test_traced_run_exports_linked_profile_and_kim(tmp_path,monkeypatch):
    from tests.test_recognition_run import setup, execute, SimpleNamespace
    cfg,_,services,_=setup(tmp_path,monkeypatch)
    args=SimpleNamespace(scene_id=['1'],all_scenes=False,progress_style='off',review_trace=True)
    assert execute(args,cfg,services=services)==0
    dest=tmp_path/'latest.zip'
    export(cfg,Catalogue(cfg).context,None,dest,mode='extended')
    with ZipFile(dest) as z:
        profile,=json.loads(z.read('profile.json'))['runs'].values()
        assert profile['timeline']['samples']
        assert 'face_model_load' in profile['pipeline_profile']['stages']
        assert str(tmp_path).encode() not in z.read('profile.json')
        assert len(z.read('kim.jsonl').splitlines())==len(z.read('observations.jsonl').splitlines())
