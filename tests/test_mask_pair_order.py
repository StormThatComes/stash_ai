"""Global confirmation may have a third witness outside the current scene."""
import json
import sqlite3
from contextlib import closing

import pytest

from stash_ai.recognition.database import encoded
from tests.test_mask_pair_evidence import pair
from tests.test_foreground_identity import trial


@pytest.mark.parametrize('bad',[None,'dual','incomplete','unrelated','protected','changed','confirmed'])
def test_local_pair_preserves_an_existing_global_query(bad):
    items = pair(faces=bad=='dual')
    if bad == 'protected':
        record = dict(protected_turn_owners=['p'])
    else:
        record = {}
    decisions = trial(items, record=record)
    if bad == 'protected':
        assert all(r['status']=='provisional' for r in decisions.values())
        return
    assert all(r['status']=='accepted' and r.get('reference_scope')=='scene' for r in decisions.values())
    if bad == 'dual':
        assert not any(d.get('mask_pair',{}).get('prior_query') for d in decisions.values())
        return
    assert all(d['mask_pair']['prior_query'] for d in decisions.values())
    from stash_ai.recognition.foreground_pair_evidence import pending, finish
    if bad=='unrelated':
        decisions['r0']['reason']='mask_pixel_pair'
    if bad=='incomplete':
        decisions.pop('r0')
    source = encoded(decisions)
    stage = pending(decisions)
    assert source == encoded(decisions)
    if bad in ('incomplete','unrelated'):
        assert not stage
        return
    with closing(sqlite3.connect(':memory:')) as db:
        db.execute('CREATE TABLE body_members(observation TEXT PRIMARY KEY,person,proof,status)')
        for k,r in stage.items():
            assert r['status']=='provisional' and r['role']=='auxiliary' and r['foreground_query']
            assert r['reason']=='contact_birth_pending' and not r.get('reference_scope')
            db.execute("INSERT INTO body_members VALUES (?, 'p', ?, 'provisional')", (k,encoded(r)))
        if bad=='changed':
            db.execute("UPDATE body_members SET person='different' WHERE observation='r1'")
        if bad=='confirmed':
            db.execute("""UPDATE body_members SET status='accepted',person='target',
                       proof='{"reason":"mask_global_confirmation"}'""")
        before=db.total_changes
        finish(db, decisions)
        if bad:
            assert db.total_changes==before
        else:
            assert all(status=='accepted' and json.loads(proof)==decisions[k]
                       for k,proof,status in db.execute('SELECT observation,proof,status FROM body_members'))


@pytest.mark.parametrize('bad', [None, 'reverse', 'face', 'alias', 'partial', 'extra', 'weak', 'margin',
                                  'scope', 'other', 'same', 'stale', 'blocked', 'anchor', 'incomplete'])
def test_replay_nominates_only_an_intact_pair_and_an_independent_singleton(monkeypatch, bad):
    from types import SimpleNamespace
    from stash_ai.recognition import body_identity, foreground_scenes
    from stash_ai.recognition.foreground_pair_evidence import companions
    from tests.test_foreground_identity import sample, change
    items = pair()
    trial(items)
    single, d = sample(3, person='q')
    d['foreground_query'] = True
    single.update(scan='other')
    rows = [dict(r, proof=p, person=p['person'], role=p['role'], status=p['status'], face=None,
                 selected=(r['scan']=='other') != (bad=='reverse')) for r,p in [*items,(single,d)]]
    if bad == 'face':
        rows[1]['face'] = 'f'
    if bad == 'alias':
        d['global_merge'] = dict(source='x')
    if bad == 'partial':
        rows.pop(0)
    if bad == 'scope':
        d['reference_scope'] = 'scene'
    if bad == 'other':
        d['person'] = 'someone'
    if bad == 'same':
        rows[-1]['selected'] = False
    if bad == 'stale':
        d.pop('foreground_query')
    if bad == 'anchor':
        rows[0]['role'] = 'anchor'
    if bad == 'incomplete':
        change(rows[-1],contact_review=dict(signals=['incomplete_close_view']))
    limits = dict(match_threshold=.36,cohesion_threshold=.315,contact_birth_support=2,ambiguity_margin=.01)
    config = SimpleNamespace(data=dict(sapiensid=dict(identities=limits)))
    def score(query, witnesses):
        assert query['id']=='r3' and [r['id'] for r in witnesses]==['r0','r1']
        return (.38 if bad=='weak' else .75, .32 if bad=='margin' else .66)
    monkeypatch.setattr(body_identity,'Scores',lambda c: SimpleNamespace(compare_query=score))
    monkeypatch.setattr(foreground_scenes,'writable',lambda *args: bad!='blocked')
    with closing(sqlite3.connect(':memory:')) as db:
        db.execute('CREATE TABLE body_members(person)')
        db.executemany('INSERT INTO body_members VALUES (?)',[(r['person'],) for r in rows])
        if bad=='extra':
            db.execute("INSERT INTO body_members VALUES ('p')")
        before = db.total_changes
        expected = ['scene'] if not bad else ['other'] if bad=='reverse' else []
        assert list(companions(db, rows, config, limits)) == expected
        assert before == db.total_changes
