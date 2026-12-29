"""One-sided face data must not endorse weak multi-scene contact matches."""
import json
import math

import pytest

from stash_ai.recognition.body_global import _report
from stash_ai.recognition.body_global_search import _pair_result
from stash_ai.recognition.body_identity import local_policy, policy, rebuild
from stash_ai.recognition.database import FaceDatabase, encoded
from tests.test_recognition_body_global import configured
from tests.test_recognition_body_identity import scene


def settings(tmp_path):
    cfg = configured(tmp_path)
    data = cfg.data['sapiensid']
    data['matching']['person_threshold'] = .30
    data['global_matching'].update(match_threshold=.14, cohesion_threshold=.03,
                                   min_support=2, ambiguity_margin=.01)
    return cfg


@pytest.mark.parametrize('flags,score,joined', [
    ([True, False, True], .17, False),
    ([False, True, True], .17, False),
    ([True, False, False], .17, True),
    ([None, None, None], .17, True),
    ([True, False, True], .48, True),
])
def test_contact_anchor_requires_corroboration_without_gallery_rival(tmp_path, flags, score, joined):
    cfg = settings(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        left, a = scene(db, cfg, '1', vectors=[[1., 0.]] * 3)
        right, b = scene(db, cfg, '2', vectors=[[score, math.sqrt(1.-score**2)]] * 3)
        for oid, flag in zip(b, flags, strict=True):
            if flag is None:
                continue
            q = json.loads(db.execute('SELECT quality FROM body_observations WHERE id=?', (oid,)).fetchone()[0])
            q['quality']['contact_review'] = dict(review_before_promotion=flag)
            db.execute('UPDATE body_observations SET quality=? WHERE id=?', (encoded(q), oid))
        db.commit()
        for item in (left, right):
            rebuild(state, [item], cfg, {item['scan']: []})
        for compact in (False, True):
            pair, = _report(db, cfg, 'scope', 'ns', compact=compact)['pairs']
            assert ('body_similarity' in pair['blockers']) == (not joined)
            if not joined:
                assert pair['required_body_mean'] == .30
        for _ in range(2):
            rebuild(state, [left, right], cfg, {x['scan']: [] for x in (left, right)})
            owners = dict(db.execute("SELECT observation,person FROM body_members WHERE status='accepted'"))
            assert set(owners) == set(a+b)
            assert len({owners[o] for o in a}) == len({owners[o] for o in b}) == 1
            assert (owners[a[0]] == owners[b[0]]) == joined


@pytest.mark.parametrize('reverse', [False, True])
def test_face_must_be_comparable_and_both_larger_floors_still_apply(tmp_path, reverse):
    cfg = settings(tmp_path)
    common = dict(support=3, cues=set(), missing_original=False)
    bank = {'a': dict(common, faces=['one'], contact_support=1), 'b': dict(common, faces=[])}
    def result(face, mean=.17):
        first, second = ('b', 'a') if reverse else ('a', 'b')
        return _pair_result(first, second, bank, cfg, mean=mean, minimum=.10,
                            face_min=face, core_blocked=False)['blockers']
    assert result(None) == ['body_similarity']
    assert result(None, .30) == []
    bank['b']['faces'] = ['two']
    assert result(.8) == []
    assert 'face_contradiction' in result(-.5)
    cfg.data['sapiensid']['global_matching']['match_threshold'] = .51
    assert result(None, .50) == ['body_similarity']


def test_changed_gallery_rules_invalidate_membership_but_reuse_local_plan(tmp_path, monkeypatch):
    cfg = settings(tmp_path)
    before, local = policy(cfg), local_policy(cfg)
    monkeypatch.setattr('stash_ai.recognition.body_cache.GLOBAL_POLICY_VERSION', 'prior-policy')
    assert policy(cfg) != before
    assert local_policy(cfg) == local
    before = policy(cfg)
    cfg.data['sapiensid']['matching']['person_threshold'] += .01
    assert policy(cfg) != before


@pytest.mark.parametrize('flags,dependent', [
    ([True, None, False], True),
    ([False, False, True], False),
    ([True, False, False], False),
    ([None, None, None], False),
])
def test_unmeasured_contact_cannot_clear_a_warning(flags, dependent):
    from stash_ai.recognition.body_global_banks import contact_support
    rows = [dict(quality=encoded({'quality': {} if flag is None else {
        'contact_review': {'review_before_promotion': flag}}})) for flag in flags]
    assert (contact_support(rows, {'min_support': 2}) is not None) is dependent


@pytest.mark.parametrize('clean,weakest,allowed', [
    (False, .24, False), (True, .24, True), (False, .30, True)
])
def test_unconfirmed_views_cannot_hide_a_weak_edge_under_the_mean(tmp_path, clean, weakest, allowed):
    cfg = settings(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        left, _ = scene(db, cfg, '1', vectors=[[1., 0.]] * 3)
        scores = [weakest, .35, .39]
        right, ids = scene(db, cfg, '2', vectors=[[v, math.sqrt(1.-v*v)] for v in scores])
        for i, oid in enumerate(ids):
            q = json.loads(db.execute('SELECT quality FROM body_observations WHERE id=?', (oid,)).fetchone()[0])
            q['quality']['contact_review'] = dict(review_before_promotion=not (clean and i == 0))
            db.execute('UPDATE body_observations SET quality=? WHERE id=?', (encoded(q), oid))
        db.commit()
        for item in (left, right):
            rebuild(state, [item], cfg, {item['scan']: []})
        for compact in (False, True):
            pair, = _report(db, cfg, 'scope', 'ns', compact=compact)['pairs']
            assert pair['score'] > .30
            assert ('body_cohesion' in pair['blockers']) == (not allowed)
            if not allowed:
                assert pair['required_body_minimum'] == .30


@pytest.mark.parametrize('flagged', [0, 1])
def test_confirmation_history_counts_regardless_of_surviving_owner(tmp_path, flagged):
    cfg = settings(tmp_path)
    cfg.data['sapiensid']['identities']['min_support'] = 3
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        sources = [scene(db, cfg, key, vectors=[[1., 0.]] * 2) for key in ('1', '2')]
        for oid in sources[flagged][1]:
            q = json.loads(db.execute('SELECT quality FROM body_observations WHERE id=?', (oid,)).fetchone()[0])
            q['quality']['contact_review'] = dict(review_before_promotion=True)
            db.execute('UPDATE body_observations SET quality=? WHERE id=?', (encoded(q), oid))
        db.commit()
        items = [source[0] for source in sources]
        rebuild(state, items, cfg, {x['scan']: [] for x in items})
        other, _ = scene(db, cfg, '3', vectors=[[.17, math.sqrt(1.-.17**2)]] * 3)
        rebuild(state, [other], cfg, {other['scan']: []})
        for compact in (True, False):
            pair, = _report(db, cfg, 'scope', 'ns', compact=compact)['pairs']
            assert sorted(pair['support']) == [3, 4]
            assert 'body_similarity' in pair['blockers']
            assert pair['required_body_mean'] == .30
