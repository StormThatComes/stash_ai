import pytest

from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.final_body_pass import checked_root, confirmed_components, after_changes
from stash_ai.recognition.hybrid_sources import alias_guard
from stash_ai.recognition.person_signal import contract
from tests.test_recognition_observation_exclusions import linked_fixture


def decision(*people):
    return dict(people=list(people),outcome='merge',blockers=[])


def test_one_snapshot_requires_the_same_whole_component_on_both_routes():
    body = dict(decisions=[decision('a','b','c'), decision('d','e')])
    hybrid = dict(decisions=[decision('c','a','b'),decision('d','e')])
    assert list(confirmed_components(body,hybrid,{'a'})) == body['decisions'][:1]
    hybrid['decisions'][0] = decision('a','b')
    assert not list(confirmed_components(body,hybrid,{'a'}))
    hybrid['decisions'][0] = dict(decision('a','b','c'),blockers=['missing_original_core'])
    assert not list(confirmed_components(body,hybrid,{'a'}))


def test_history_requires_exact_observation_and_confirmed_chain(tmp_path):
    cfg, faces, _, owners = linked_fixture(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db=state.connection
        scope,ns=db.execute('SELECT scope,namespace FROM scans LIMIT 1').fetchone()
        def find():
            return alias_guard(db,faces[0],owners[1],scope,ns,contract(cfg))
        assert find() is None
        db.execute("INSERT INTO identity_merges VALUES (?,?,1,'{}','confirmed')", (owners[0],owners[1]))
        assert find()['id']==faces[0]
        assert checked_root(db,owners[0],scope,'different') is None
        db.execute('DELETE FROM members WHERE observation=?',(faces[0],))
        assert find() is None
        db.execute("INSERT INTO identity_merges VALUES (?,?,1,'{}','confirmed')", (owners[1],owners[0]))
        with pytest.raises(ValueError,match='cycle'):
            checked_root(db,owners[0],scope,ns)


def test_final_pass_sees_applied_changes_and_all_rivals_once(tmp_path,monkeypatch):
    cfg, _, _, owners = linked_fixture(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db=state.connection
        scope,ns=db.execute('SELECT scope,namespace FROM scans LIMIT 1').fetchone()
        calls=[]
        def plan(db, config, scope, namespace, **kw):
            assert not kw.get('focus')
            calls.append(kw)
            return dict(decisions=[decision(*owners[:2])])
        monkeypatch.setattr('stash_ai.recognition.body_global._report',plan)
        monkeypatch.setattr('stash_ai.recognition.hybrid_evidence.report',plan)
        selected={r[0] for r in db.execute('SELECT scene FROM scans')}
        applied = {}
        initial = [decision('x','y')]
        result = dict(decisions=initial)
        steps = after_changes(db,cfg,scope,ns,selected,initial,applied,result)
        assert next(steps) == initial[0] and not calls
        applied[('x','y')] = owners[0]
        extra = list(steps)
        assert len(extra)==1 and extra[0]['final_owner_recheck']
        assert len(calls)==2
        assert not list(after_changes(db,cfg,scope,ns,set(),[],applied,dict(decisions=[])))
