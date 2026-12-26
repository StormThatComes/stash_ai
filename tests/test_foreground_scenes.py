import json

import pytest

from stash_ai.recognition.body_identity import rebuild
from stash_ai.recognition.database import FaceDatabase
from tests.test_foreground_cohort import group
from tests.test_foreground_identity import change
from tests.test_recognition_body_global import configured, scene


def configured_cohort(tmp_path):
    cfg = configured(tmp_path)
    cfg.data['sapiensid']['identities'].update(
        min_support=2, match_threshold=.36, cohesion_threshold=.315, ambiguity_margin=.01,
        defer_contact_births=True, tracklet_matching=True, body_first_matching=True, scene_bonus_mode='evidence')
    cfg.data['sapiensid']['global_matching'].update(
        min_support=2, match_threshold=.32, cohesion_threshold=.3)
    return cfg


def cohort(db, cfg, key, *, offset=0, signature='20'):
    item, ids = scene(db, cfg, key, vectors=[[1, 0]] * 8, times=[0] * 4 + [1] * 4)
    for oid, (r, _) in zip(ids, group(0, offset=offset) + group(1, offset=offset)):
        change(r, pixel_digest=oid, sharpness=100., frame_signature=signature * 48)
        db.execute('UPDATE body_observations SET geometry=?,quality=? WHERE id=?',
                   (r['geometry'], r['quality'], oid))
    db.commit()
    return item, ids[:4]


def owners(db, ids):
    return [db.execute('SELECT person FROM body_members WHERE observation=?', (oid,)).fetchone()[0]
            for oid in ids]


@pytest.mark.parametrize('mode', ['batch', 'reverse', 'sequential', 'disabled', 'background', 'motion',
                                  'third', 'obsolete', 'unrelated', 'support'])
def test_whole_frame_continuation(tmp_path, mode):
    cfg = configured_cohort(tmp_path)
    if mode == 'disabled':
        cfg.data['sapiensid']['global_matching']['enabled'] = False
    if mode == 'support':
        cfg.data['sapiensid']['global_matching']['min_support'] = 3
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        a, first = cohort(db, cfg, '1')
        b, second = cohort(db, cfg, '2', offset=60 if mode == 'motion' else 5,
                           signature='50' if mode == 'background' else '21')
        batch = [a, b]
        if mode == 'third':
            batch.append(cohort(db, cfg, '3')[0])
        if mode == 'reverse':
            batch.reverse()
        if mode in ('sequential', 'obsolete', 'unrelated'):
            rebuild(state, [a], cfg, {a['scan']: []})
            frozen = list(map(tuple, db.execute('SELECT * FROM body_members ORDER BY observation')))
            if mode == 'obsolete':
                db.execute("INSERT INTO scans SELECT 'later',scope,scene,namespace,'later',policy_sha,"
                           "manifest,coverage,total,0,'partial' FROM scans WHERE id=?", (a['scan'],))
            if mode == 'unrelated':
                db.execute("UPDATE scans SET scope='foreign' WHERE id=?", (a['scan'],))
            db.commit()
            batch = [b]
        for _ in range(2):
            rebuild(state, batch, cfg, {item['scan']: [] for item in batch})
            expected = mode in ('batch', 'reverse', 'sequential')
            left, right = owners(db, first), owners(db, second)
            assert all(left + right) and len(set(left)) == len(set(right)) == 4
            assert (left == right) == expected
            if len(batch) == 1:
                assert frozen == list(map(tuple, db.execute(
                    'SELECT m.* FROM body_members m JOIN body_observations b ON b.id=m.observation '
                    'WHERE b.scan=? ORDER BY observation', (a['scan'],))))
            assert not db.execute('SELECT 1 FROM identity_merges').fetchone()
            for r in db.execute("SELECT proof FROM body_members WHERE person IS NOT NULL"):
                assert json.loads(r[0])['reference_scope'] == 'scene'


@pytest.mark.parametrize('stage', [None, 'global_body_merge', 'hybrid', 'global_view_merge'])
def test_private_replay_respects_only_requested_omission(tmp_path, stage):
    from stash_ai.recognition.replay_intervention import trial
    cfg = configured_cohort(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        a, first = cohort(db, cfg, '1')
        b, second = cohort(db, cfg, '2', offset=5, signature='21')
        counts = {}
        with trial(stage, counts):
            rebuild(state, [a, b], cfg, {a['scan']: [], b['scan']: []})
        assert counts['global_body_merge'] == 1
        assert (owners(db, first) == owners(db, second)) == (stage != 'global_body_merge')


@pytest.mark.parametrize('key', ['plan_bytes', 'reference_bytes', 'max_candidate_pairs'])
def test_optional_match_abstains_as_one_group_if_capacity_is_insufficient(tmp_path, key):
    from stash_ai.recognition.foreground_scenes import reconcile
    cfg = configured_cohort(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        a, first = cohort(db, cfg, '1')
        b, second = cohort(db, cfg, '2', offset=5, signature='21')
        from stash_ai.recognition.replay_intervention import trial
        with trial('global_body_merge', {}):
            rebuild(state, [a, b], cfg, {a['scan']: [], b['scan']: []})
        previous = owners(db, first + second)
        assert len(set(previous)) == 8
        cfg.data['sapiensid']['execution'][key] = 1
        reconcile(db, [a, b], cfg)
        assert owners(db, first + second) == previous


@pytest.mark.parametrize('bad', [None, 'rival', 'background', 'partial'])
def test_unconfirmed_single_frame_needs_a_complete_reciprocal_layout(tmp_path, bad):
    cfg = configured_cohort(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        a, first = cohort(db, cfg, '1')
        b, second = scene(db, cfg, '2', vectors=[[1, 0]] * 4, times=[0]*4)
        for oid, (r, _) in zip(second, group(0, offset=35 if bad == 'rival' else 4)):
            change(r, pixel_digest=oid, sharpness=100.,
                   frame_signature=('60' if bad == 'background' else '20') * 48,
                   detected_people=5 if bad == 'partial' else 4)
            db.execute('UPDATE body_observations SET geometry=?,quality=? WHERE id=?',
                       (r['geometry'], r['quality'], oid))
        selected = [a, b]
        if bad == 'rival':
            selected.append(cohort(db, cfg, '3', offset=70)[0])
        db.commit()
        rebuild(state, selected, cfg, {s['scan']: [] for s in selected})
        assert (owners(db, first) == owners(db, second)) == (bad is None)
        assert not db.execute("SELECT 1 FROM identity_merges").fetchone()


@pytest.mark.parametrize('bad', [None, 'selected', 'limit', 'camera', 'missing', 'unrelated'])
def test_layout_can_nominate_an_earlier_query_but_never_write_it(tmp_path, bad):
    from stash_ai.recognition.foreground_replay import expand
    cfg = configured_cohort(tmp_path)
    cfg.data['sapiensid']['consolidation'].update(scope='selected' if bad == 'selected' else 'retained')
    if bad == 'limit':
        cfg.data['sapiensid']['consolidation']['max_scenes'] = 1
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        b, second = scene(db, cfg, '2', vectors=[[1, 0]] * 4, times=[0]*4)
        for oid, (r, _) in zip(second, group(0, offset=4)):
            change(r, pixel_digest=oid, sharpness=100.,
                   frame_signature=('60' if bad == 'camera' else '20') * 48,
                   detected_people=6 if bad == 'unrelated' else 4)
            db.execute('UPDATE body_observations SET geometry=?,quality=? WHERE id=?',
                       (r['geometry'], r['quality'], oid))
        db.commit()
        rebuild(state, [b], cfg, {b['scan']: []})
        a, first = cohort(db, cfg, '1')
        rebuild(state, [a], cfg, {a['scan']: []})
        if bad == 'missing':
            db.execute('DELETE FROM body_cues WHERE scan=?', (b['scan'],))
        before = db.total_changes
        assert expand(db, [a], cfg) == ([a] if bad else [a, b])
        assert db.total_changes == before
        if not bad:
            rebuild(state, [a, b], cfg, {s['scan']: [] for s in (a, b)})
            assert all(owners(db, first)) and owners(db, first) == owners(db, second)
