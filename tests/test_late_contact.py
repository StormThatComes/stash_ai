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


@pytest.mark.parametrize('source', ['contact_head_source', 'rotated_head_source'])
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
