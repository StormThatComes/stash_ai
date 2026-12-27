"""One automatic retained replay, never an update based on a remembered ID."""
import pytest

from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.foreground_replay import expand
from stash_ai.recognition.foreground_scenes import reconcile
from tests.test_foreground_fragments import configured_cohort, fragment


@pytest.mark.parametrize('case', ['retained', 'selected', 'limit', 'allow', 'deny', 'obsolete',
                                  'missing', 'changed', 'accepted', 'other_scope', 'disabled', 'budget'])
def test_retained_contact_nominates_only_current_permitted_incomplete_members(tmp_path, case):
    cfg = configured_cohort(tmp_path)
    cfg.data['sapiensid']['consolidation'].update(scope='retained')
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        a, ids = fragment(db, cfg, '1', 2)
        b, _ = fragment(db, cfg, '2', 1)
        db.commit()
        reconcile(db, [b], cfg)
        options = cfg.data['sapiensid']['consolidation']
        if case == 'selected':
            options['scope'] = 'selected'
        if case == 'limit':
            options['max_scenes'] = 1
        if case in ('allow', 'deny'):
            options['scene_ids'] = ['1' if case == 'allow' else '3']
        if case == 'obsolete':
            db.execute("INSERT INTO scans SELECT 'later',scope,scene,namespace,'later',policy_sha,"
                       "manifest,coverage,total,0,'partial' FROM scans WHERE id=?", (a['scan'],))
        if case == 'missing':
            db.execute("DELETE FROM body_cues WHERE scan=?", (a['scan'],))
        if case == 'changed':
            db.executemany("UPDATE body_members SET policy='old' WHERE observation=?", [(i,) for i in ids])
        if case == 'accepted':
            db.executemany("UPDATE body_members SET status='accepted' WHERE observation=?", [(i,) for i in ids])
        if case == 'other_scope':
            db.execute("UPDATE scans SET scope='foreign' WHERE id=?", (a['scan'],))
        if case == 'disabled':
            cfg.data['sapiensid']['global_matching']['enabled'] = False
        if case == 'budget':
            cfg.data['sapiensid']['execution']['reference_bytes'] = 1
        before = db.total_changes
        expected = [a, b] if case in ('retained', 'allow') else [b]
        assert expand(db, [b], cfg) == expected
        assert expand(db, [a, b], cfg) == [a, b]
        assert db.total_changes == before


def test_rebuild_uses_a_joint_plan_once_and_keeps_stash_out_of_the_replay(tmp_path, monkeypatch):
    from stash_ai.recognition import foreground_replay
    from stash_ai.recognition.rebuild import rebuild_selected
    cfg = configured_cohort(tmp_path)
    cfg.data['sapiensid']['consolidation'].update(scope='retained')
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        a, _ = fragment(db, cfg, '1', 2)
        b, _ = fragment(db, cfg, '2', 1)
        db.commit()
        calls = []
        def suggest(db, selected, config):
            calls.append(selected)
            return [a, b]
        monkeypatch.setattr(foreground_replay, 'expand', suggest)
        rebuild_selected(state, [b], cfg)
        assert calls == [[b]]
        assert state.last_rebuild_selection == [a, b]
        assert db.execute('SELECT COUNT(*) FROM publications').fetchone()[0] == 0


@pytest.mark.parametrize('bad', [None, 'long', 'unrelated', 'competing', 'accepted', 'same', 'disabled'])
def test_profile_can_nominate_but_cannot_overwrite_a_frozen_owner(tmp_path, monkeypatch, bad):
    from stash_ai.recognition import foreground_replay as replay
    cfg = configured_cohort(tmp_path)
    local = dict(cfg.data['sapiensid']['identities'], scene_match_bonus=.09, contact_max_cues=8)
    if bad == 'disabled':
        local['scene_match_bonus'] = 0.
    scans = [dict(id=i, total=6 if bad == 'long' else 3) for i in ('a', 'b', 'c')]
    root = dict(id='seed', scan='a', face_person='current', person='frozen', face='head',
                proof=dict(reason='contact_birth_pending'), status='provisional', selected=bad == 'same')
    if bad == 'accepted':
        root.update(status='accepted', proof=dict(reason='measured_face_association'))
    q = dict(id='query', scan='b', selected=True, seconds=2.)
    rows = [root, q]
    if bad == 'competing':
        rows.append(dict(root, id='alt', scan='c'))
    monkeypatch.setattr(replay, 'profile', lambda row: 1. if row is q else None)
    monkeypatch.setattr(replay, 'anchors', lambda *args: {'head': {}})
    monkeypatch.setattr(replay, 'support', lambda q, r, *args: [bad != 'unrelated' and r['person'] == 'current'])
    assert list(replay.profiles(None, scans, rows, cfg, local)) == ([] if bad else ['a'])
    assert root['person'] == 'frozen'


@pytest.mark.parametrize('bad', [None, 'frozen', 'alias', 'assigned', 'unsupported', 'weak', 'conflict'])
def test_new_face_binding_only_nominates_an_anonymous_core(tmp_path, monkeypatch, bad):
    from stash_ai.recognition import foreground_replay as replay
    cfg = configured_cohort(tmp_path)
    local = dict(cfg.data['sapiensid']['identities'], match_threshold=.42, ambiguity_margin=.06)
    stale = dict(id='old', scan='a', face_person='current', person='frozen', face='head', cue=1,
                 proof=dict(reason='body_scene_core'), status='accepted', selected=False, role='anchor')
    if bad == 'assigned':
        stale.update(person='current')
    if bad == 'alias':
        stale['proof']['global_merge'] = True
    second = dict(stale, id='old2', cue=2, face_person='unrelated' if bad == 'conflict' else None)
    root = dict(stale, id='new', scan='b', selected=True, person='current',
                proof=dict(reason='measured_face_association'))
    monkeypatch.setattr(replay, 'writable', lambda *args: bad != 'frozen')
    monkeypatch.setattr(replay, 'evidence', lambda *args, **kw: True)
    monkeypatch.setattr(replay, 'independent', lambda group, _: group)
    monkeypatch.setattr(replay.Scores, 'compare_query', lambda *args: [.43 if bad == 'weak' else .8])
    rows = [stale, second, root]
    if bad != 'unsupported':
        rows.append(dict(root, id='new2', cue=2))
    scans = [dict(id=i, total=2) for i in ('a', 'b')]
    before = stale.copy()
    assert list(replay.rebindings(None, scans, rows, cfg, local)) == ([] if bad else ['a'])
    assert stale == before


@pytest.mark.parametrize('bad', [None, 'other', 'missing', 'single', 'done', 'different', 'weak'])
def test_mask_query_can_revisit_a_pending_companion_but_not_its_owner(bad):
    from stash_ai.recognition import foreground_replay as replay
    def row(oid, scan, person, status='accepted'):
        return dict(id=oid, scan=scan, person=person, selected=scan == 'b', role='anchor',
                    status=status, proof={'reason': 'body_scene_core'})
    a, b, q = row('1', 'a', 'core'), row('2', 'a', 'core'), row('3', 'b', 'core')
    q.update(role='auxiliary', proof=dict(reason='mask_core_query', reference_scope='scene',
             mask_fragment=dict(witness_ids=['1', '2', '3'])))
    old, new = row('4', 'a', 'old', 'provisional'), row('5', 'b', 'new', 'provisional')
    if bad == 'other':
        q['proof']['reason'] = 'another_reason'
    if bad == 'missing':
        old['scan'] = 'elsewhere'
    if bad == 'single':
        q['proof']['mask_fragment']['witness_ids'] = ['1', '3']
    if bad == 'done':
        new['status'] = 'accepted'
    if bad == 'different':
        b['person'] = 'unrelated'
    if bad == 'weak':
        old['proof']['reason'] = 'contact_birth_pending'
    assert set(replay.pending_companions([a, b, q, old, new])) == (set() if bad else {'a'})


def test_retained_reopens_both_pending_subjects_after_a_local_query(tmp_path):
    from stash_ai.recognition.database import encoded

    cfg = configured_cohort(tmp_path)
    cfg.data['sapiensid']['consolidation'].update(scope='retained')
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        a, (one, two, old) = fragment(db, cfg, '1', 3)
        b, (query, new) = fragment(db, cfg, '2', 2)
        db.execute("UPDATE body_members SET proof=?", (encoded(dict(reason='body_scene_core')),))
        db.execute("UPDATE body_members SET status='accepted',role='anchor' WHERE observation IN (?,?)",
                   (one, two))
        proof = dict(reason='mask_core_query', reference_scope='scene',
                     mask_fragment=dict(witness_ids=[one, two, query]))
        db.execute("UPDATE body_members SET person='1',status='accepted',proof=? WHERE observation=?",
                   (encoded(proof), query))
        db.execute("UPDATE body_members SET person='2' WHERE observation=?", (old,))
        db.commit()
        before = db.total_changes
        assert expand(db, [b], cfg) == [a, b]
        cfg.data['sapiensid']['consolidation']['scope'] = 'selected'
        assert expand(db, [b], cfg) == [b]
        assert db.total_changes == before


@pytest.mark.parametrize('changed,collect', [(True, True), (False, True), (True, False)])
def test_retained_body_request_never_repartitions_the_faces(tmp_path, monkeypatch, changed, collect):
    from stash_ai.recognition import foreground_replay, hybrid_merge
    from stash_ai.recognition.rebuild import rebuild_selected
    cfg = configured_cohort(tmp_path)
    cfg.data['sapiensid']['consolidation'].update(scope='retained')
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        state.collect_publication_results = collect
        a, _ = fragment(db, cfg, '1', 2)
        b, _ = fragment(db, cfg, '2', 1)
        db.commit()
        calls = []
        rebuild = hybrid_merge.rebuild
        def track(database, selected, *args):
            calls.append(('faces', selected))
            return rebuild(database, selected, *args)
        def suggest(db, selected, config):
            return foreground_replay.BodySelection([a, b])
        def verify(db, selected, expanded, config):
            calls.append(('bodies', selected, expanded))
            return changed
        monkeypatch.setattr(hybrid_merge, 'rebuild', track)
        monkeypatch.setattr(foreground_replay, 'expand', suggest)
        monkeypatch.setattr(foreground_replay, 'recheck', verify)
        result = rebuild_selected(state, [b], cfg)
        assert calls == [('faces', [b]), ('bodies', [b], [a, b])]
        assert state.last_rebuild_selection == ([a, b] if changed else [b])
        if collect:
            assert set(result) == {s['scan'] for s in state.last_rebuild_selection}
        assert db.execute('SELECT COUNT(*) FROM publications').fetchone()[0] == 0
