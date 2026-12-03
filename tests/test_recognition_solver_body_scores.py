import math

import pytest

from stash_ai.recognition.body_identity import Scores, scene_plan, vector
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.hybrid_query_observer import observe_queries
from stash_ai.recognition.merge_goal_sets import freeze_set
from stash_ai.recognition.merge_solver_feedback import QueryFeedback
from stash_ai.recognition.merge_solver_feasibility import Feasibility
from stash_ai.recognition.merge_solver_targeted import plan
from tests.test_recognition_body_identity import configuration, scene


def goals_for(db, item, *members):
    groups = []
    for index, ids in enumerate(members):
        owner = str(index)
        observations = []
        for oid in ids:
            row = db.execute('SELECT id,scan,cue,seconds,quality FROM body_observations WHERE id=?', (oid,)).fetchone()
            observations.append(dict(row, scene=item['scene'], evidence_kind='person', goal_role='reference'))
        groups.append(dict(index=index, construction_evidence=freeze_set(observations), members=[dict(performer_id=owner, identity_id=owner,
                                                       observations=observations)]))
    return dict(goal_policy=dict(name='strict'), groups=groups)


def targeted(db, config, item, goals, membership, feedback):
    frozen = Feasibility(db, config, goals, [dict(id=item['scan'])])
    return plan(db, config, goals, frozen, membership, feedback, {})


def direction(cosine, side=1):
    return [cosine, side * math.sqrt(1 - cosine**2)]


def local_scene(db, config, references, query_domain):
    vectors = [vector for vector, _ in references] + [[1, 0]]
    item, ids = scene(db, config, vectors=vectors)
    domains = [domain for _, domain in references] + [query_domain]
    db.executemany("UPDATE body_observations SET quality=json_set(quality,'$.quality.embedding_foreground',?) WHERE id=?",
                   [(domain, oid) for domain, oid in zip(domains, ids) if domain is not None])
    db.execute("UPDATE body_observations SET quality=json_set(quality,'$.quality.keypoints',4) WHERE id=?", (ids[-1],))
    return item, ids


def observed_scene(db, config, item, goals, *, hint_comparisons=None):
    observer = QueryFeedback(goals)
    if hint_comparisons is not None:
        observer.local_budget.start(observer.visits, hint_comparisons)
    with observe_queries(observer):
        _, _, decisions = scene_plan(db, item['scan'], config)
    return decisions, observer.finish(config)


@pytest.mark.parametrize('count', [255, 256, 257])
def test_local_body_proposal_replays_across_page_boundary(tmp_path, count):
    config = configuration(tmp_path)
    settings = config.data['sapiensid']['identities']
    settings.update(mixed_mask_score_penalty=.1, match_threshold=.8, cohesion_threshold=.8)
    with FaceDatabase(config.database) as state:
        db = state.connection
        item, ids = local_scene(db, config, [(direction(.84), 'full')] * count, 'masked')
        query = ids[-1]
        goals = goals_for(db, item, [ids[0], query])
        decisions, feedback = observed_scene(db, config, item, goals)
        assert decisions[query]['status'] == 'withheld'
        hint, = feedback['local_body']
        assert hint['observation'] == query and hint['support'] == count
        assert (hint['mean'], hint['minimum']) == pytest.approx((.74, .74))
        assert (decisions[query]['score'], decisions[query]['minimum']) == (hint['mean'], hint['minimum'])
        assert feedback['local_body_coverage'][0]['comparisons'] == 1

        membership = {oid: decision['person'] for oid, decision in decisions.items() if decision['person']}
        report = targeted(db, config, item, goals, membership, dict(query=feedback))
        patch, = [c['patch'] for c in report['candidates'] if c['route'] == 'local_body']
        assert patch == {'sapiensid.identities.match_threshold': .739999,
                         'sapiensid.identities.cohesion_threshold': .739999}
        if count == 257:
            assert decisions == scene_plan(db, item['scan'], config)[2]
            for path, value in patch.items():
                settings[path.rsplit('.', 1)[-1]] = value
            accepted = scene_plan(db, item['scan'], config)[2][query]
            assert (accepted['status'], accepted['role'], accepted['person']) == (
                'accepted', 'auxiliary', membership[ids[0]])


def test_local_body_hint_uses_production_rival_and_discards_partial_ranking(tmp_path):
    count = 257
    config = configuration(tmp_path)
    config.data['sapiensid']['identities'].update(mixed_mask_score_penalty=.1, match_threshold=.78,
                                                  cohesion_threshold=.78, ambiguity_margin=.025)
    with FaceDatabase(config.database) as state:
        db = state.connection
        references = [(direction(.84), 'full')] * count + [(direction(.80, -1), 'masked')] * 3
        item, ids = local_scene(db, config, references, 'masked')
        query = ids[-1]
        goals = goals_for(db, item, [query])
        decisions, feedback = observed_scene(db, config, item, goals)
        chosen = decisions[query]
        assert chosen['person'] == decisions[ids[count]]['person'] and chosen['rival'] == decisions[ids[0]]['person']
        hint, = feedback['local_body']
        assert set(hint['witnesses']) == set(ids[count:-1])
        assert (hint['mean'], hint['minimum'], hint['gap']) == pytest.approx((chosen['score'], chosen['minimum'], .06))
        assert chosen['runner'] == pytest.approx(.74)
        limited, feedback = observed_scene(db, config, item, goals, hint_comparisons=1)
        assert limited == decisions
        assert feedback['local_body'] == [] and 'local_body_budget' in feedback['truncation_reasons']
        coverage, = feedback['local_body_coverage']
        assert coverage['comparisons'] == coverage['incomplete_rankings'] == 1


@pytest.mark.parametrize(('query_domain', 'ref_domain', 'penalty', 'expected_difference'), [
    ('full', 'masked', .1, .1), ('masked', 'masked', .1, 0), (None, 'full', .1, 0),
    ('masked', None, .1, 0), ('full', 'masked', 0, 0),
])
def test_local_hint_retains_duplicate_vector_veto_and_domain_controls(
        tmp_path, query_domain, ref_domain, penalty, expected_difference):
    config = configuration(tmp_path)
    config.data['sapiensid']['identities'].update(mixed_mask_score_penalty=penalty,
                                                  match_threshold=.85, cohesion_threshold=.80)
    with FaceDatabase(config.database) as state:
        db = state.connection
        references = [(direction(.84), ref_domain)] * 256 + [(direction(.70), ref_domain)]
        item, ids = local_scene(db, config, references, query_domain)
        db.execute("UPDATE body_observations SET quality=json_set(quality,'$.quality.pixel_digest',"
                   "(SELECT json_extract(quality,'$.quality.pixel_digest') FROM body_observations WHERE id=?)) WHERE id=?",
                   (ids[0], ids[-2]))
        from stash_ai.recognition.body_guards import FaceGuard
        from stash_ai.recognition.local_body_hints import observe
        rows = [dict(row, _vector=vector(row), _face_vector=None)
                for row in db.execute('SELECT * FROM body_observations WHERE scan=? ORDER BY cue', (item['scan'],))]
        bank, query = rows[:-1], rows[-1]
        observer = QueryFeedback(goals_for(db, item, [query['id']]))
        production_scores = Scores(config)
        with observe_queries(observer):
            observe([query], [bank], {}, production_scores, FaceGuard(db, config), config)
        assert production_scores.count == 0
        hint, = observer.finish(config)['local_body']
        assert hint['support'] == 256
        expected = (.84 - expected_difference, .70 - expected_difference)
        assert (hint['mean'], hint['minimum']) == pytest.approx(expected)
        assert production_scores.compare([query], bank) == pytest.approx(expected)


@pytest.mark.parametrize(('rival_cosine', 'middle_swaps_domains', 'penalty', 'unknown', 'separate_boxes', 'should_propose'), [
    (.94, True, .1, False, False, False), (.99, False, .1, False, False, True),
    (.94, True, 0, False, False, True), (.99, False, 0, False, False, False),
    (.94, True, .1, True, False, True), (.99, False, .1, True, False, False),
    (.99, False, 0, False, True, True),
], ids=['mixed-swap', 'mixed-preserve', 'zero-swap', 'zero-preserve', 'unknown-swap',
        'unknown-preserve', 'geometric-veto'])
def test_contact_threshold_proposal_matches_two_physical_tracks(
        tmp_path, rival_cosine, middle_swaps_domains, penalty, unknown, separate_boxes, should_propose):
    import json
    import numpy as np
    from stash_ai.recognition.body_perspectives import _build_track_links, _PerspectiveScene
    from stash_ai.recognition.crossing_tracks import crossings
    from stash_ai.recognition.perspective_shots import boundaries

    config = configuration(tmp_path)
    settings = config.data['sapiensid']['identities']
    settings.update(mixed_mask_score_penalty=penalty, track_similarity_threshold=.96, ambiguity_margin=.025)
    # Both labelled tracks enter at cosine .89. Their middle poses can be swapped and later
    # returned to the same endpoints, so a single transition cannot establish the winning path.
    entry_angle = math.acos(.89)
    rival_angle = math.acos(rival_cosine)
    angles = [-entry_angle, rival_angle + entry_angle] + [0, rival_angle] * 3
    with FaceDatabase(config.database) as state:
        db = state.connection
        item, ids = scene(db, config, vectors=[[math.cos(a), math.sin(a)] for a in angles],
                          times=[0, 0, 1, 1, 2, 2, 3, 3])
        signature = '15' * 48
        for i, oid in enumerate(ids):
            cue, lane = divmod(i, 2)
            mask = bool(lane) ^ (middle_swaps_domains and cue == 2)
            domain = None if unknown else 'masked' if mask else 'full'
            x = lane * (200 if separate_boxes else 8)
            db.execute("UPDATE body_observations SET quality=json_set(quality,'$.quality.frame_signature',?,"
                       "'$.quality.embedding_foreground',?,'$.quality.view_shot',0,'$.quality.detected_people',2), "
                       "geometry=? WHERE id=?", (signature, domain, json.dumps(dict(bounds=[x, 0, x+40, 100])), oid))

        _, rows, _ = scene_plan(db, item['scan'], config)
        by_id = {r['id']: r for r in rows}
        by_cue = {t: [by_id[ids[2*t]], by_id[ids[2*t+1]]] for t in range(4)}
        geometry = {r['id']: (json.loads(r['quality'])['quality'], json.loads(r['geometry'])['bounds'],
                              np.frombuffer(bytes.fromhex(signature), dtype=np.uint8).astype(float)) for r in rows}
        shot_ids, boundary = boundaries(by_cue, geometry)
        scene_data = _PerspectiveScene(rows, by_id, {}, by_cue, geometry, shot_ids, boundary)

        def track_links():
            return _build_track_links(scene_data, settings, Scores(config), {}, (), (), None, '')

        _, _, incoming, _, _ = track_links()
        blocker = incoming[ids[2]][1]
        assert blocker['peer'] == ids[0] and blocker['reason'] == 'body_similarity'
        assert blocker['measured'] == pytest.approx(.89)
        trace = dict(blocker, observation=ids[2], reason='track_body_similarity', scene=item['scene'])
        goals = goals_for(db, item, ids[::2], ids[1::2])
        endpoints = {ids[i]: str(i % 2) for i in (0, 1, 6, 7)}
        report = targeted(db, config, item, goals, endpoints, dict(provenance=dict(blocker_trace=[trace])))
        patch = {'sapiensid.identities.track_similarity_threshold': .889999}
        assert [c['patch'] for c in report['candidates'] if c['route'] == 'local_body_track'] == (
            [patch] if should_propose else [])
        interval, = report['sets'][0]['contact_paths']
        assert interval['separated'] is should_propose

        settings['track_similarity_threshold'] = patch['sapiensid.identities.track_similarity_threshold']
        _, _, _, transition, margin = track_links()
        if separate_boxes:
            assert transition(by_cue[1][0], by_cue[2][1], raw=True) is None
        claims = crossings(by_cue, endpoints, {oid: {} for oid in ids}, transition, margin,
                           raw=lambda a, b: transition(a, b, raw=True))
        correct = all(oid in claims and claims[oid][0] == str(i % 2) for i, oid in enumerate(ids) if 2 <= i < 6)
        assert correct is should_propose
