import json
import sqlite3
from types import SimpleNamespace
import pytest

from stash_ai.recognition.body_identity import defaults, quality
from stash_ai.recognition.late_contact import refresh, arbitrate
from stash_ai.recognition.contact_face_evidence import retained
from stash_ai.recognition.retained_body_masks import compress_mask
from tests.test_contact_body_claims import body
from tests.test_recognition_contact_confirmation import sample, mask


@pytest.mark.parametrize('source', ['contact_head_source', 'rotated_head_source','replay_head_check'])
def test_rebuild_uses_the_final_face_and_all_stored_competitors(source):
    db = sqlite3.connect(':memory:')
    db.executescript('''CREATE TABLE observations(id,geometry,scan,cue);
        CREATE TABLE body_observations(id,geometry,scan,contract,cue);
        CREATE TABLE body_quality_masks(observation,mask);''')
    face, pose = sample()
    coords = [*face.box, *[x for p in face.landmarks for x in p], 74,110,86,110,.99]
    db.execute("INSERT INTO observations VALUES ('f',?,'s',1)", (json.dumps(coords),))
    for k,item in [('a',pose),('rival',sample(220)[1])]:
        mask(item)
        payload = compress_mask(item['pose_refinement'].pop('overlap_mask'))
        db.execute("INSERT INTO body_quality_masks VALUES (?,?)",(k,payload))
        db.execute("INSERT INTO body_observations VALUES (?,?,'s','v',1)",(k,json.dumps(item)))
    row = dict(body('a',1,80,'x',detected_people=2), contract='v',face='f',
               face_quality=json.dumps({source:'a'}))
    changes = db.total_changes
    refresh(db,[row],.25)
    proof = retained(row, quality(row))
    assert db.total_changes == changes
    assert proof['link_source']==source and proof['face']=='f'
    assert proof['confirmed'] and proof['peers'][0]['observation']=='rival'
    db.execute("DELETE FROM body_observations WHERE id='rival'")
    row['quality'] = json.dumps({'quality':{'detected_people':2}})
    refresh(db,[row],.25)
    assert retained(row,quality(row))['evidence_gap']=='incomplete_cue'
    assert retained(row,{'contact_face_evidence':{'version':'new'}})['evidence_gap']=='unsupported_version'
    db.close()


@pytest.mark.parametrize('owner,lead,temporal,held', [
    ('X',.24,'no_clean_neighbour',True), ('Y',.24,'no_clean_neighbour',False),
    ('X',.01,'no_clean_neighbour',False), ('X',.24,'temporal_identity_conflict',False),
    ('X',.24,'strong_singleton',False), ('X',.24,'contradiction',False)])
def test_comparison_does_not_transfer_a_missing_link(owner,lead,temporal,held):
    rows = [body('a',1,40,'p'),body('b',1,90)]
    d = dict(a=dict(person=None,reason='unconfirmed_contact_face'),
             b=dict(person=owner,reason='fragment_body_attachment',role='auxiliary',status='accepted'))
    checks = dict(a=dict(same_frame=dict(reason='same_frame_evidence_unavailable'),
                         temporal=dict(reason=temporal)))
    if temporal=='contradiction':
        checks['a']['same_frame'].update(full_body_reason='mask_conflict')
    def compare(query, refs):
        if refs[0]['id']=='strong':
            return .95,.95
        return (.5+lead if query[0]['id']=='a' else .5),.2
    frozen = SimpleNamespace(modes={'X':[[body('left',2,45),body('right',3,45)]]},
                             scores=SimpleNamespace(compare=compare))
    if temporal=='strong_singleton':
        frozen.modes['X'].append([body('strong',4,90)])
    settings = dict(defaults(),match_threshold=.4,cohesion_threshold=.1,min_appearance_distance=0)
    arbitrate(rows,d,checks,{'p':'X'},None,(),frozen,settings)
    assert (d['b']['person'] is None)==held
    assert d['a']['person'] is None
    if held:
        assert d['b']['claim_review']=='stronger_linked_body'
        assert checks['a']['competing_body']=='b'


def test_two_inputs_can_be_reviewed_without_a_live_audit(tmp_path):
    import numpy as np
    from stash_ai.recognition.contact_inputs import supply, compare, opposite_contract
    from stash_ai.recognition.body_observations import contract
    from stash_ai.recognition.contact_face_evidence import VERSION
    from stash_ai.recognition.fragmentation_records import decision, obs
    from tests.test_recognition_body_identity import configuration

    c = configuration(tmp_path)
    c.data['sapiensid']['collection']['foreground_probe']='off'
    c.data['sapiensid']['pose']['refinement']['masked_identity_crop']=False
    other = opposite_contract(c)
    assert contract(c)!=other
    u,v = np.eye(2,4096,dtype='<f4')
    rows = [body('first',1,40,'p',detected_people=2,embedding_foreground='full'),
            body('second',1,140,detected_people=2,embedding_foreground='full')]
    ref = dict(id='witness',_vector=u,embedding_foreground='full')
    with sqlite3.connect(':memory:') as db:
        db.execute('CREATE TABLE body_observations(scan,cue,contract,geometry,quality,embedding,rejected)')
        for r, original, alternate in zip(rows,(u,v),(v,u)):
            r['_vector']=original
            q = dict(quality=dict(source_pixel_digest=r['id'],embedding_foreground='masked'))
            db.execute("INSERT INTO body_observations VALUES ('s',1,?,?,?,?,NULL)",
                       (other,r['geometry'],json.dumps(q),alternate.tobytes()))
        supply(db,rows,c,1<<20)
        result = compare(*rows,[[ref]],.1)
        assert result['full']==dict(linked=1.,inferred=0.)
        assert result['masked']==dict(linked=-.1,inferred=.9)
        check = dict(compared_body='internal',input_comparison=result,same_frame=dict(version=VERSION))
        view = decision(dict(status='withheld',policy='a',id='first',decision_owner=None,face=None,role=None),
                        dict(reason='unconfirmed_contact_face',contact_confirmation=check),'a',body=True)
        exported = view['contact_confirmation']
        assert exported['input_comparison']==result and exported['compared_body']==obs('internal')
        assert exported['same_frame']['version']==VERSION
        assert 'internal' not in json.dumps(exported)
        for r in rows:
            del r['_contact_input']
        db.execute("UPDATE body_observations SET quality=json_set(quality,'$.quality.source_pixel_digest','x')")
        supply(db,rows,c,1<<20)
        assert compare(*rows,[[ref]],.1)==dict(status='alternate_unavailable')
    db.close()
