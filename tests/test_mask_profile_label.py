"""Both frozen profile witnesses have to be the very faces in the new group."""
import json
import sqlite3
from contextlib import closing

import pytest

from stash_ai.recognition.contact_face_evidence import VERSION
from stash_ai.recognition.database import FaceDatabase, encoded
from tests.test_foreground_fragments import configured_cohort, fragment


@pytest.mark.parametrize('bad', [
    None, 'retained', 'stale', 'alias', 'conflicting_face', 'performer', 'known',
    'more', 'occupied', 'stale_group', 'extra_claim', 'extra_member', 'partial',
    'missing', 'wrong_root', 'rejected', 'already_linked', 'disabled', 'budget',
    'wrong_pair', 'not_frozen', 'extra_support', 'other_body', 'admitted_body',
])
def test_profile_body_label_follows_identical_face_pair_only(tmp_path, bad):
    from stash_ai.recognition.pooled_body_label import bindings
    cfg = configured_cohort(tmp_path)
    data = cfg.data['sapiensid']
    data['consolidation']['scope'] = 'retained' if bad == 'retained' else 'selected'
    if bad == 'budget':
        data['execution']['reference_bytes'] = 1
    if bad == 'disabled':
        data['global_matching']['enabled'] = False
    with FaceDatabase(cfg.database) as state, closing(sqlite3.connect(':memory:')) as replay:
        db = state.connection
        a, old = fragment(db, cfg, '1', 3 if bad == 'more' else 2, bad=bad)
        b, new = fragment(db, cfg, '2', 1)
        db.execute("DELETE FROM body_members WHERE person='2'")
        for face, oid in zip(('q', 'profile', 'v'), (old[0], old[1], new[0])):
            row = db.execute('SELECT * FROM body_observations WHERE id=?', (oid,)).fetchone()
            q = json.loads(row['quality'])
            if bad != 'missing' or face != 'q':
                q['quality']['contact_face_evidence'] = dict(version=VERSION, confirmed=face=='q',
                    reason='same_frame_single_shoulder' if face=='q' else 'face_landmarks_outside_mask', face=face)
            db.execute("""INSERT INTO observations SELECT ?,scan,cue,seconds,'','{}','{}','{}',NULL,2,
                       embedding,NULL FROM body_observations WHERE id=?""", (face, oid))
            db.execute("UPDATE body_observations SET face=?,quality=? WHERE id=?", (face, encoded(q), oid))
        if bad != 'admitted_body':
            db.execute("UPDATE body_observations SET rejected='invalid',embedding=NULL WHERE id=?", (new[0],))
        if bad == 'rejected':
            db.execute("UPDATE observations SET rejected='invalid',embedding=NULL WHERE id='q'")
        proof = dict(reason='mask_profile_support', mask_fragment=dict(
            witness_ids=[old[int(bad=='wrong_root')]], score=.29, control=.35, face_scores=[.27,.39],
            face_witnesses=['q','wrong' if bad=='wrong_pair' else 'v']))
        db.execute("UPDATE body_members SET status='accepted',proof=? WHERE person='1'", (encoded(proof),))
        if bad == 'partial':
            db.execute("UPDATE body_members SET proof='{}' WHERE observation=?", (old[1],))
        if bad == 'alias':
            db.execute("INSERT INTO identity_merges VALUES ('1','2',0,'{}','local')")
        if bad == 'other_body':
            db.execute("UPDATE body_members SET person='2' WHERE observation=?", (old[1],))
        if bad == 'conflicting_face':
            db.execute("INSERT INTO members VALUES ('profile','2')")
        if bad == 'performer':
            db.execute("UPDATE people SET performer='linked' WHERE id='1'")
        if bad == 'already_linked':
            db.execute("INSERT INTO members VALUES ('q','2')")
        db.execute("""INSERT INTO candidates VALUES ('q',?,'p',NULL,'withheld','{"observation":"q"}')""",
                   (a['scan'],))
        replay.row_factory = sqlite3.Row
        replay.executescript("""
            CREATE TABLE members(observation,person);
            INSERT INTO members VALUES ('v','new');
            CREATE TEMP TABLE pool_promotions(source,mode,selected_ids,proof);
            CREATE TEMP TABLE pool_claims(source,observation);
            INSERT INTO pool_claims VALUES ('g','q');
        """)
        promotion = dict(frozen=bad!='not_frozen', validation='coherent_frozen_union', mode='birth',
                         independent_support=3 if bad=='extra_support' else 2, required_support=2,
                         representative_ids=['v','other' if bad=='stale_group' else 'q'])
        replay.execute("""INSERT INTO pool_promotions VALUES ('g','birth','["v"]',?)""", (encoded(promotion),))
        if bad=='extra_claim':
            replay.execute("INSERT INTO pool_claims VALUES ('g','profile')")
        if bad=='extra_member':
            replay.execute("INSERT INTO members VALUES ('third','new')")
        mapping = {'g':'new','new':'new'}
        if bad == 'known':
            db.execute("UPDATE people SET id='new' WHERE id='2'")
        if bad == 'occupied':
            mapping['other'] = '1'
        before = db.total_changes
        result = bindings(db, replay, [b], cfg, mapping)
        assert db.total_changes == before
        if bad and bad != 'retained':
            assert not result
        else:
            assert set(result) == {'g','new'}
            assert result['g']['owner'] == '1'
            assert result['g']['basis'] == 'profile_face_witnesses'
            assert set(result['g']['witness_ids']) == set(old)


def test_inspect_names_the_actual_face_and_body_controls():
    from stash_ai.recognition.assignment_explanation import face
    from stash_ai.recognition.decision_evidence import recorded
    proof = dict(owner='old', basis='profile_face_witnesses', witness_ids=['a','b'], face_witnesses=['q','v'])
    payload = recorded(dict(reason='cross_scene_provisional', body_label_binding=proof))
    result = face([dict(supports_membership=True, matches_current_policy=True, recorded=payload,
                        policy='p', person_id='old', explanation='Face')],
                  dict(role='strict', evidence_status='recorded_current_policy'), {}, 'old')
    item = result['decisions'][0]
    assert item['metrics']['body_binding_basis'] == proof['basis']
    assert {(r['kind'],r['observation']) for r in item['references']} == {
        ('body','a'), ('body','b'), ('face','q'), ('face','v')}
