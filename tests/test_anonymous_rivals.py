import json

import pytest

from stash_ai.recognition.body_identity import scene_plan
from stash_ai.recognition.database import FaceDatabase
from tests.test_foreground_identity import sample
from tests.test_recognition_body_identity import configuration, scene


@pytest.mark.parametrize('reverse', (True, False))
def test_two_consistent_bodies_must_not_exchange_ids_in_a_later_cue(tmp_path, reverse):
    cfg = configuration(tmp_path)
    s = cfg.data['sapiensid']['identities']
    s.update(tracklet_matching=True, body_first_matching=True, defer_contact_births=True,
             scene_bonus_mode='evidence', match_threshold=.05, cohesion_threshold=0.,
             ambiguity_margin=.001, min_support=2)
    views = [[1., .08, .10], [.08, 1., 0.], [1., .08, -.10], [.08, 1., .01],
             [1., .08, .30], [.08, 1., .2], [1., .08, .31], [.08, 1., -.2]]
    if reverse:
        views.reverse()
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        item, ids = scene(db, cfg, vectors=views, times=[i//2 for i in range(len(views))])
        for i, oid in enumerate(ids):
            row, _ = sample(i//2, name=oid)
            shape = json.loads(row['geometry'])
            if i%2:
                shape['bounds'] = shape['pose_refinement']['bounds'] = [420, 80, 620, 460]
            q = json.loads(row['quality'])
            q['quality'].update(keypoints=10, sharpness=100., box_overlap=0.)
            db.execute("UPDATE body_observations SET geometry=?,quality=? WHERE id=?",
                       (json.dumps(shape), json.dumps(q), oid))
        d = scene_plan(db, item['scan'], cfg)[2]
        owners = [d[oid]['person'] for oid in ids]
        assert None not in owners
        assert owners[0] != owners[1]
        assert owners == owners[:2]*4


def settings():
    return dict(tracklet_matching=True, body_first_matching=True, defer_contact_births=True,
                scene_bonus_mode='evidence', match_threshold=.05, cohesion_threshold=0.,
                ambiguity_margin=.001, min_appearance_distance=0)


@pytest.mark.parametrize('bad', [None, 'duplicate', 'near', 'missing', 'face', 'two', 'disabled', 'gap'])
def test_swap_veto_requires_unique_independent_pairs_in_three_cues(bad):
    from types import SimpleNamespace
    from stash_ai.recognition.body_seed_competition import competition
    from tests.test_foreground_identity import change
    rows = []
    for cue in range(3):
        for who in ('a','b'):
            r, _ = sample(cue, name=f'{who}-{cue}')
            r['_vector'] = who
            rows.append(r)
    if bad == 'duplicate':
        change(rows[-1], pixel_digest=rows[1]['id'])
    if bad == 'face':
        rows[-1]['_face_vector'] = [1]
    if bad == 'missing':
        change(rows[-1], contact_review={})
    if bad == 'two':
        rows = rows[:4]
    if bad == 'near':
        rows[-1]['_vector'] = 'a'
    config = settings()
    if bad == 'disabled':
        config.update(tracklet_matching=False)
    score = SimpleNamespace(face_similarity=lambda x,y: .85 if x == y else (.68 if bad == 'gap' else .19))
    permits = competition(rows, config, score)
    assert (permits is not None and not permits(rows[0], [rows[3]])) == (bad is None)
    if permits:
        assert permits(rows[0], [rows[2]])


@pytest.mark.parametrize('bad', [None, 'face', 'unsupported', 'weak', 'different', 'closer', 'defaults'])
def test_weak_roster_query_cannot_displace_a_strong_visible_body(bad):
    from stash_ai.recognition.body_seed_competition import protect_occupied
    cfg = settings()
    query, _ = sample(2)
    peer, d = sample(2, name='occupied')
    d.update(status='accepted', reason='body_core_attachment',
             minimum=.6 if bad == 'weak' else .85,
             reference_count=1 if bad == 'unsupported' else 3)
    if bad == 'face':
        query['_face_vector'] = [1]
    if bad == 'defaults':
        cfg.update(match_threshold=.36, cohesion_threshold=.315)
    claims = {'r2': (.7 if bad == 'closer' else .18, 'other' if bad == 'different' else 'p')}
    protect_occupied(claims, {2: [query,peer]}, {'r2':query}, {'r2':{}, 'occupied':d}, cfg)
    assert bool(claims) == bool(bad)
    assert d['status'] == 'accepted'
