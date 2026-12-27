"""Fresh strict face owners can reuse an anonymous, independently proven body label."""
import json
import sqlite3
from contextlib import closing

import pytest

from stash_ai.recognition.contact_face_evidence import VERSION
from stash_ai.recognition.database import FaceDatabase, encoded
from tests.test_foreground_fragments import configured_cohort, fragment


@pytest.mark.parametrize('bad', [None, 'canonical', 'performer', 'known', 'occupied', 'missing', 'wrong_face',
                                 'stale', 'contaminated', 'duplicate', 'disabled', 'budget', 'support',
                                 'weak', 'conflicting_face', 'coincident', 'retained', 'incomplete'])
def test_frozen_label_without_changing_old_body_rows(tmp_path, bad):
    from stash_ai.recognition.pooled_body_label import bindings
    cfg = configured_cohort(tmp_path)
    data = cfg.data['sapiensid']
    data['consolidation']['scope'] = 'retained' if bad == 'retained' else 'selected'
    if bad == 'support':
        data['global_matching']['min_support'] = 3
    if bad == 'disabled':
        data['global_matching']['enabled'] = False
    if bad == 'budget':
        data['execution']['reference_bytes'] = 1
    with FaceDatabase(cfg.database) as state, closing(sqlite3.connect(':memory:')) as replay:
        db = state.connection
        a, old = fragment(db, cfg, '1', 2, bad=bad)
        b, new = fragment(db, cfg, '2', 2, bad=bad if bad == 'duplicate' else None)
        db.execute("""UPDATE body_members SET status='accepted',role='anchor',
                   proof='{"reason":"body_scene_core"}' WHERE person='1'""")
        db.execute("DELETE FROM body_members WHERE person='2'")
        for face, oid in zip(('q', 'u', 'v'), (old[1], *new)):
            r = db.execute('SELECT * FROM body_observations WHERE id=?', (oid,)).fetchone()
            q = json.loads(r['quality'])
            if bad != 'missing' or face != 'u':
                q['quality']['contact_face_evidence'] = dict(version=VERSION, confirmed=True,
                    reason='same_frame_head_torso', face='x' if bad == 'wrong_face' else face)
            db.execute("""INSERT INTO observations SELECT ?,scan,cue,seconds,'','{}','{}','{}',NULL,2,
                       embedding,NULL FROM body_observations WHERE id=?""", (face, oid))
            db.execute("UPDATE body_observations SET face=?,quality=? WHERE id=?", (face, encoded(q), oid))
        db.execute("INSERT INTO candidates VALUES ('q',?,'p',NULL,'withheld','{\"observation\":\"q\"}')", (a['scan'],))
        if bad == 'performer':
            db.execute("UPDATE people SET performer='linked' WHERE id='1'")
        if bad == 'incomplete':
            db.execute('DELETE FROM body_cues WHERE scan=?', (a['scan'],))
        if bad == 'coincident':
            db.execute('UPDATE body_observations SET cue=0 WHERE scan=?', (a['scan'],))
        if bad == 'conflicting_face':
            db.execute("INSERT INTO members VALUES ('q','2')")
        if bad == 'weak':
            db.execute("UPDATE body_observations SET embedding=? WHERE id=?",
                       (bytes.fromhex('000000000000803F') + bytes(16376), old[0]))
        replay.row_factory = sqlite3.Row
        replay.executescript("""
            CREATE TABLE members(observation,person);
            INSERT INTO members VALUES ('u','g'),('v','g');
            CREATE TEMP TABLE pool_promotions(source,mode,selected_ids,proof);
            CREATE TEMP TABLE pool_claims(source,observation);
            INSERT INTO pool_claims VALUES ('p','q');
            INSERT INTO pool_promotions VALUES ('p','known_view','["u","v"]',
               '{"view":{"authority":"strict"},"source_owner":"g","query_ids":["q"]}');
        """)
        mapping = {'g': '2' if bad == 'known' else 'new'}
        if bad == 'canonical':
            replay.execute("UPDATE members SET person='new'")
            mapping['new'] = 'new'
        if bad == 'occupied':
            mapping['other'] = '1'
        before = db.total_changes
        result = bindings(db, replay, [b], cfg, mapping)
        assert db.total_changes == before
        if bad and bad != 'canonical':
            assert not result
        else:
            assert result['g']['owner'] == '1'
            if bad == 'canonical':
                assert result['new'] == result['g']
            assert set(result['g']['witness_ids']) == set(old + new)


def test_inspect_preserves_body_witness_kind_on_a_face_assignment():
    from stash_ai.recognition.assignment_explanation import face
    from stash_ai.recognition.decision_evidence import recorded
    proof = dict(owner='old', minimum=.67, margin=.35, witness_ids=['a','b'])
    payload = recorded(dict(reason='candidate_group', body_label_binding=proof))
    result = face([dict(supports_membership=True, matches_current_policy=True, recorded=payload, policy='p', person_id='old', explanation='Face')],
                  dict(role='strict', evidence_status='recorded_current_policy'), {}, 'old')
    item = result['decisions'][0]
    assert item['metrics']['body_binding_minimum'] == .67
    assert {r['observation'] for r in item['references'] if r['kind'] == 'body'} == {'a','b'}
