from types import SimpleNamespace
import sqlite3
import json
import numpy as np
from stash_ai.recognition import contact_measurements as audit, body_diagnostics as diag
from stash_ai.recognition.kim_policy import METHOD
from stash_ai.recognition.rf_instances import Proposal


def test_foreign_torso_is_distinct_from_intersection():
    points=[[-1,-1] for _ in range(17)]
    for k in (0,5,6,11,12):
        points[k]=[3,3]
    person=dict(bounds=[0,0,10,10], keypoints=points, keypoint_visibility=[.1]+[1]*16,
                pose_refinement=dict(rf_pose=dict(contact_signals=['wide_limb'])))
    other=dict(person)
    mask=np.ones((10,10),bool)
    masks={id(person):(mask,100), id(other):None}
    quality=dict(overlap=0.,overlap_basis='box',embedding_foreground='full')
    review=audit.describe(person,[person,other],masks,quality,{},False)
    assert review['risk']=='corroborated' and review['peers']['max_peer_core_hits']==4
    assert review['partner_data']=='partial' and not review['role_changed']
    assert audit.describe(person,[person],masks,quality,{},False)['partner_data']=='no_partner_data'
    roles=audit.roles(person)
    assert roles[0]['encoder'] and not roles[0]['head_check']
    assert quality['overlap']==0


def test_raw_primary_and_missing_filters_match_the_same_observation():
    db=sqlite3.connect(':memory:')
    diag.register(db)
    q=dict(quality=dict(collection_failures=[diag.KIM,diag.SIZE_FAILURE],keypoints=4,
                        kim_blur=dict(status='mask_unavailable')))
    for flag in ['raw/'+diag.KIM,'diagnosis/'+diag.INSUFFICIENT,'kim_missing_mask','kim_unavailable']:
        sql='SELECT 1 FROM (SELECT ? AS rejected,? AS quality) o WHERE '+diag.filter_sql(flag)
        assert db.execute(sql,(diag.KIM,json.dumps(q),flag)).fetchone()==(1,)
    db.close()


def test_kim_ab_never_substitutes_an_unmasked_result():
    a=dict(kim_region='sam_mask',kim_limits={'max_kim_blur':.3},kim_status='mask_unavailable')
    b=dict(a,kim_region='person_crop',kim_status='measured',
           kim=dict(method=METHOD,status='measured',blur=.5,sharp=.5,motion=.25,defocus=.25))
    result=audit.compare([(a,b)])
    assert result['counts']['unavailable']==1 and result['counts']['region_changes']==1
    assert result['exceedances']=={'b_blur':1}


def test_retry_key_checks_inputs_and_does_not_store_wall_time_in_evidence():
    proposal=Proposal(1,np.eye(4,dtype=bool),.7)
    pair=SimpleNamespace(proposals=[proposal],angle=90,roi=None)
    before=audit.fingerprint(pair)
    assert audit.fingerprint(pair)==before
    proposal.mask[1,2]=True
    assert audit.fingerprint(pair)!=before
    with audit.capture() as rows, audit.timed_trial([2,4],90):
        pass
    assert rows[0]['owners']==[2,4] and rows[0]['seconds']>=0


def test_silhouette_alarm_alone_never_changes_admission(monkeypatch):
    from stash_ai.recognition.rf_contact_priority import priority
    monkeypatch.setattr(audit, 'silhouette_signals', lambda *_:['wide_limb','unsupported_area'])
    person=dict(bounds=[0,0,20,20],keypoints=[[-1,-1]]*17)
    info=audit.describe(person,[person],{id(person):(np.ones((20,20),bool),400)},
                        {},{'foreground_probe':'audit'},False)
    assert info['priority']=='first' and info['role_changed'] is False
    assert priority(dict(contact_signals=info['signals'])) > priority(dict(contact_signals=['unsupported_area']))


def test_contact_collection_version_keeps_prior_vetoes_and_unaffected_keys():
    from stash_ai.recognition import body_observations as bodies
    from stash_ai.recognition.config import defaults
    from stash_ai.recognition.person_signal import contact_revision
    cfg=SimpleNamespace(data=defaults())
    body=cfg.data['sapiensid']
    body['collection']['enabled']=True
    before=bodies.contract(cfg)
    token=contact_revision.set(False)
    try:
        assert bodies.contract(cfg)==before
        body['collection']['foreground_probe']='audit'
        prior=bodies.contract(cfg)
    finally:
        contact_revision.reset(token)
    live=bodies.contract(cfg)
    keys=bodies.compatible_contracts(cfg)
    assert live==keys[0] and prior!=live and prior in keys[1:]
    assert bodies.contract(cfg)==live


def test_mixed_peer_head_hits_round_trip_in_body_quality():
    from stash_ai.recognition.database import encoded

    person = dict(bounds=[10, 10, 20, 20], keypoints=[])
    # Both points are valid for the peer. The second lies exactly on the
    # excluded right/bottom boundary of the reviewed person's local mask.
    masks = {id(person): (np.ones((10, 10), dtype=bool), 100)}
    for outside in ([20, 13], [14, 20], [9, 14], [13, 9]):
        peer = dict(bounds=[0, 0, 32, 32], keypoints=[[11, 12], outside])
        review = audit.describe(person, [person, peer], masks, {}, {}, False)
        payload = encoded(dict(quality=dict(contact_review=review)))
        assert json.loads(payload)['quality']['contact_review']['peer_head_hits'] == 1
        assert type(review['peer_head_hits']) is int
