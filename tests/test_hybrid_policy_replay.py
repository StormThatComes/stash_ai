"""Rebind fully selected local hybrid sources only in the rebuild transaction."""
import json

import pytest

from stash_ai.recognition.clustering import matching_policy
from stash_ai.recognition.database import FaceDatabase, encoded
from stash_ai.recognition.hybrid_merge import apply
from stash_ai.recognition.hybrid_replay import reopen
from stash_ai.recognition.rebuild import rebuild_selected
from tests.test_recognition_hybrid_merge import prepared
from tests.test_recognition_rebuild import changed


def selection(db):
    return [dict(scan=s,scene=k) for s,k in db.execute('SELECT id,scene FROM scans ORDER BY scene')]


def retune(config):
    return changed(config, recognition={'min_merge_support':config.data['recognition']['min_merge_support']+1})


@pytest.mark.parametrize('case', ['eligible', 'same', 'partial', 'pending', 'confirmed', 'observed',
    'chain', 'same_target', 'body_outside', 'legacy', 'guard', 'missing_face', 'missing_body', 'origin',
    'outside', 'different_contract', 'contradiction', 'missing_edge', 'stale_scan'])
def test_local_source_requires_complete_replay_and_original_evidence(tmp_path, case):
    old, (target,source) = prepared(tmp_path)
    cfg = old if case == 'same' else retune(old)
    with FaceDatabase(old.database) as state:
        db = state.connection
        items = selection(db)
        ns = db.execute('SELECT namespace FROM people LIMIT 1').fetchone()[0]
        db.execute('INSERT INTO identity_origins SELECT observation,person,observation FROM members')
        apply(state,items,old)
        proof = json.loads(db.execute('SELECT evidence FROM identity_merges').fetchone()[0])
        pair = proof['proofs'][0]
        if case == 'partial':
            items.pop()
        elif case in ('pending','confirmed','observed'):
            db.execute('UPDATE identity_merges SET status=?',(case,))
        elif case in ('chain','same_target'):
            db.execute("INSERT INTO people VALUES ('child','scope',?,9,NULL,'child')",(ns,))
            db.execute("INSERT INTO identity_merges VALUES ('child',?,1,'{}','local')",
                       (source if case == 'chain' else target,))
        elif case == 'body_outside':
            from tests.test_recognition_body_identity import scene
            from stash_ai.recognition.body_identity import policy
            third, ids = scene(db, old, '3')
            db.execute('UPDATE scans SET namespace=? WHERE id=?',(ns,third['scan']))
            db.executemany('INSERT INTO body_members VALUES (?,?,?,?,?,?)',
                           [(i,target,'auxiliary','accepted',policy(old),'{}') for i in ids])
        elif case == 'legacy':
            pair.pop('body_witness_observations')
        elif case == 'guard':
            pair['guard_observations'] = [['other'],[]]
        elif case == 'missing_face':
            db.execute('UPDATE observations SET rejected=? WHERE id=?',('blur',pair['observations'][0][0]))
        elif case == 'missing_body':
            db.execute('DELETE FROM person_evidence WHERE observation=?',(pair['body_witness_observations'][0][0],))
        elif case == 'origin':
            db.execute('DELETE FROM identity_origins WHERE person=?',(source,))
        elif case in ('outside','stale_scan'):
            scene = '3' if case == 'outside' else '1'
            db.execute("INSERT INTO scans SELECT 'another',scope,?,namespace,'replacement',policy_sha,"
                       "manifest,coverage,1,1,'complete' FROM scans LIMIT 1",(scene,))
            if case == 'outside':
                db.execute("INSERT INTO candidates VALUES ('extra','another','old',?,'accepted','{}')",(target,))
        elif case == 'different_contract':
            proof['contract'] = 'another'
        elif case == 'contradiction':
            pair['blockers'] = ['face_contradiction']
        elif case == 'missing_edge':
            proof['proofs'] = []
        db.execute('UPDATE identity_merges SET evidence=? WHERE source=?',(encoded(proof),source))
        before = list(db.execute('SELECT * FROM identity_merges ORDER BY source'))
        assert before
        reopen(db,items,cfg,'scope',ns)
        assert list(db.execute('SELECT * FROM identity_merges ORDER BY source')) == (
            [] if case == 'eligible' else before)
        assert {r[0] for r in db.execute('SELECT person FROM members')} == {target}
        assert db.execute('SELECT count(*) FROM people').fetchone()[0] >= 2


def test_rebuild_rollback_and_success_keep_both_original_labels(tmp_path, monkeypatch):
    cfg, people = prepared(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        items = selection(db)
        rebuild_selected(state,items,cfg)
        before = list(db.execute('SELECT * FROM identity_merges'))
        assert len(before) == 1
        members = list(db.execute('SELECT * FROM members ORDER BY observation'))
        fresh = retune(cfg)

        def stop(*args, **kwargs):
            assert not state.connection.execute('SELECT 1 FROM identity_merges').fetchone()
            raise RuntimeError('interrupted migration')

        with monkeypatch.context() as patch:
            patch.setattr('stash_ai.recognition.rebuild._apply',stop)
            with pytest.raises(RuntimeError,match='interrupted migration'):
                rebuild_selected(state,items,fresh)
        assert list(db.execute('SELECT * FROM identity_merges')) == before
        assert list(db.execute('SELECT * FROM members ORDER BY observation')) == members
        rebuild_selected(state,items,fresh)
        assert set(r[0] for r in db.execute('SELECT id FROM people')) == set(people)
        assert list(db.execute('SELECT * FROM members ORDER BY observation')) == members
        after = list(db.execute('SELECT * FROM identity_merges'))
        assert len(after) == 1 and json.loads(after[0]['evidence'])['policy'] == matching_policy(fresh)
        rebuild_selected(state,items,fresh)
        assert list(db.execute('SELECT * FROM identity_merges')) == after


def test_changed_face_floor_can_keep_two_real_sources_separate(tmp_path):
    cfg, people = prepared(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        items = selection(db)
        rebuild_selected(state,items,cfg)
        assert db.execute('SELECT count(*) FROM identity_merges').fetchone()[0] == 1
        strict = changed(cfg, sapiensid={'matching':dict(cfg.data['sapiensid']['matching'],face_floor=.89)})
        rebuild_selected(state,items,strict)
        assert not db.execute('SELECT 1 FROM identity_merges').fetchone()
        assert {p for p, in db.execute('SELECT person FROM members')} == set(people)
        assert all(n == 1 for n, in db.execute('SELECT count(DISTINCT m.person) FROM members m '
            'JOIN observations o ON o.id=m.observation GROUP BY o.scan'))
