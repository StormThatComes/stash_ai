import math

import pytest

from stash_ai.recognition.body_global import report
from stash_ai.recognition.body_identity import rebuild
from stash_ai.recognition.database import FaceDatabase
from tests.test_recognition_body_global import configured, scene


@pytest.mark.parametrize('cosine,confirmed', [(.22, False), (.65, True)])
def test_two_faceless_singletons_cannot_bypass_local_thresholds(tmp_path, cosine, confirmed):
    config = configured(tmp_path)
    config.data['sapiensid']['identities'].update(
        min_support=2, attach_min_support=1, match_threshold=.36, cohesion_threshold=.31)
    config.data['sapiensid']['global_matching'].update(
        min_support=2, match_threshold=.14, cohesion_threshold=.03)
    with FaceDatabase(config.database) as state:
        db = state.connection
        a, _ = scene(db, config, '1', vectors=[[1, 0]])
        b, _ = scene(db, config, '2', vectors=[[cosine, math.sqrt(1 - cosine ** 2)]])
        db.commit()
        selected = [a, b]
        for order in (selected, selected[::-1]):
            rebuild(state, order, config, {s['scan']: [] for s in order})
            assert bool(db.execute('SELECT 1 FROM identity_merges').fetchone()) is confirmed
            rows = db.execute('SELECT status,person FROM body_members').fetchall()
            assert len({r['person'] for r in rows}) == (1 if confirmed else 2)
            assert all(r['status'] == ('accepted' if confirmed else 'provisional') for r in rows)
            if not confirmed:
                pairs = report(db, config, 'scope', 'ns')['pairs']
                assert 'weak_singleton_pair' in pairs[0]['blockers']


@pytest.mark.parametrize('core,success', [
    ([.32, .32], False),  # passes the loose global floors only
    ([.34, .41, .40], False),  # a good mean hides a weak view
    ([.64, .62], True),
])
def test_one_unconfirmed_view_needs_support_from_every_core_witness(tmp_path, core, success):
    config = configured(tmp_path)
    config.data['sapiensid']['identities'].update(
        min_support=2, attach_min_support=1, match_threshold=.36, cohesion_threshold=.31)
    config.data['sapiensid']['global_matching'].update(
        min_support=2, match_threshold=.14, cohesion_threshold=.03)
    with FaceDatabase(config.database) as state:
        db = state.connection
        a, ids = scene(db, config, '1', vectors=[[x, math.sqrt(1 - x*x)] for x in core])
        b, (single,) = scene(db, config, '2', vectors=[[1, 0]])
        db.commit()
        for order in ([a, b], [b, a]):
            rebuild(state, order, config, {s['scan']: [] for s in order})
            members = {r['observation']: r for r in db.execute('SELECT * FROM body_members')}
            assert all(members[oid]['status'] == 'accepted' for oid in ids)
            assert len({members[oid]['person'] for oid in ids}) == 1
            assert (members[single]['status'] == 'accepted') is success
            assert (members[ids[0]]['person'] == members[single]['person']) is success
            if not success:
                assert 'weak_singleton_pair' in report(db, config, 'scope', 'ns')['pairs'][0]['blockers']


@pytest.mark.parametrize('bad,similarity,accepted', [
    (None, .45, False), (None, .68, True), ('large', .45, True),
    ('uncrowded', .45, True), ('unknown', .45, True)])
def test_two_small_crowded_singletons_need_independent_support(tmp_path, bad, similarity, accepted):
    config = configured(tmp_path)
    config.data['sapiensid']['identities'].update(
        min_support=2, attach_min_support=1, match_threshold=.36, cohesion_threshold=.31)
    config.data['sapiensid']['global_matching'].update(
        min_support=2, match_threshold=.14, cohesion_threshold=.03)
    with FaceDatabase(config.database) as state:
        db = state.connection
        a, _ = scene(db, config, '1', vectors=[[1, 0]])
        b, _ = scene(db, config, '2', vectors=[[similarity, math.sqrt(1 - similarity**2)]])
        db.execute("""UPDATE body_observations SET quality=json_set(quality,
            '$.quality.frame_size',json_array(800,600),'$.quality.width',100,
            '$.quality.height',400,'$.quality.detected_people',6)""")
        if bad:
            field, value = {'large': ('width', 400), 'uncrowded': ('detected_people', 2),
                            'unknown': ('frame_size', None)}[bad]
            db.execute("UPDATE body_observations SET quality=json_set(quality,?,?) WHERE scan=?",
                       ('$.quality.' + field, value, a['scan']))
        db.commit()
        rebuild(state, [a, b], config, {a['scan']: [], b['scan']: []})
        assert bool(db.execute('SELECT 1 FROM identity_merges').fetchone()) is accepted
        if not accepted:
            assert 'weak_singleton_pair' in report(db, config, 'scope', 'ns')['pairs'][0]['blockers']


@pytest.mark.parametrize('cosine,rival,confirmed', [
    (.48, 'separate', True), (.44, 'separate', False),
    (.48, 'close', False), (.48, 'absent', False)])
def test_crowd_pair_requires_reciprocal_separation(tmp_path, cosine, rival, confirmed):
    config = configured(tmp_path)
    config.data['sapiensid']['identities'].update(
        min_support=2, attach_min_support=1, match_threshold=.36, cohesion_threshold=.31)
    config.data['sapiensid']['global_matching'].update(
        min_support=2, match_threshold=.14, cohesion_threshold=.03)
    with FaceDatabase(config.database) as state:
        db = state.connection
        a, left = scene(db, config, '1', vectors=[[1, 0], [0, 0, 1]], times=[0, 0])
        views = [[cosine, math.sqrt(1 - cosine ** 2)]]
        if rival != 'absent':
            views.append([.4, 0, 0, math.sqrt(.84)] if rival == 'close' else [0, 0, 0, 1])
        b, right = scene(db, config, '2', vectors=views, times=[0] * len(views))
        db.execute("""UPDATE body_observations SET quality=json_set(quality,
            '$.quality.frame_size',json_array(800,600),'$.quality.width',100,
            '$.quality.height',400,'$.quality.detected_people',4)""")
        db.commit()
        for order in ([a, b], [b, a]):
            rebuild(state, order, config, {s['scan']: [] for s in order})
            people = dict(db.execute("SELECT observation,person FROM body_members WHERE status='accepted'"))
            if confirmed:
                assert set(people) == {left[0], right[0]}
                assert people[left[0]] == people[right[0]]
            else:
                assert not people


@pytest.mark.parametrize('reverse,peer_only,accepted', [
    (False, [6], False), (True, [12], False), (False, [10], True), (True, [], True),
])
def test_one_small_crowded_crop_has_foreign_torso_support(tmp_path,reverse,peer_only,accepted):
    import json
    config = configured(tmp_path)
    config.data['sapiensid']['identities'].update(
        min_support=2, attach_min_support=1, match_threshold=.36, cohesion_threshold=.31)
    config.data['sapiensid']['global_matching'].update(
        min_support=2, match_threshold=.14, cohesion_threshold=.03)
    with FaceDatabase(config.database) as state:
        db = state.connection
        a, _ = scene(db, config, '1', vectors=[[1, 0]])
        b, _ = scene(db, config, '2', vectors=[[.417, math.sqrt(1 - .417**2)]])
        db.execute("""UPDATE body_observations SET quality=json_set(quality,
            '$.quality.frame_size',json_array(800,600),'$.quality.width',100,
            '$.quality.height',400,'$.quality.detected_people',2)""")
        db.execute("""UPDATE body_observations SET quality=json_set(quality,
            '$.quality.detected_people',9,'$.quality.contact_review.peer_only_joints',json(?))
            WHERE scan=?""",(json.dumps(peer_only),(b if reverse else a)['scan']))
        db.commit()
        rebuild(state, [a,b],config,{a['scan']:[],b['scan']:[]})
        assert bool(db.execute('SELECT 1 FROM identity_merges').fetchone()) is accepted
        if not accepted:
            assert 'weak_singleton_pair' in report(db,config,'scope','ns')['pairs'][0]['blockers']


@pytest.mark.parametrize('core,success', [([.29, .35], False), ([.64, .62], True)])
def test_permissive_anonymous_return_needs_direct_person_evidence(tmp_path, core, success):
    config = configured(tmp_path)
    config.data['sapiensid']['identities'].update(
        min_support=2, attach_min_support=1, match_threshold=.05, cohesion_threshold=0.,
        scene_bonus_mode='evidence', tracklet_matching=True, body_first_matching=True,
        defer_contact_births=True)
    config.data['sapiensid']['matching'].update(person_threshold=.30)
    config.data['sapiensid']['global_matching'].update(
        min_support=2, match_threshold=.14, cohesion_threshold=.03)
    with FaceDatabase(config.database) as state:
        db = state.connection
        a, ids = scene(db, config, '1', vectors=[[x, math.sqrt(1-x*x)] for x in core])
        b, (single,) = scene(db, config, '2', vectors=[[1,0]])
        db.commit()
        for order in ([a,b],[b,a]):
            rebuild(state, order, config, {s['scan']: [] for s in order})
            members = {r['observation']: r for r in db.execute('SELECT * FROM body_members')}
            assert all(members[oid]['status']=='accepted' for oid in ids)
            assert (members[single]['status']=='accepted') is success
            assert (members[ids[0]]['person']==members[single]['person']) is success
            if not success:
                assert 'weak_singleton_pair' in report(db,config,'scope','ns')['pairs'][0]['blockers']
