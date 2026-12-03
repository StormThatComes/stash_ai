"""Persisted local body assignments at the support, cohesion and rival gates."""
from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
import pytest

from stash_ai.recognition.body_identity import rebuild
from stash_ai.recognition.config import load, plain
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.visibility import CONTRACT_ID, TUNED_CONTRACT_ID
from tests.test_recognition_body_identity import configuration
from tests.test_recognition_pose_anchor_rules import metadata
from tests.test_recognition_scene_body_anchors import body_scene


def saved(state, item, config):
    rebuild(state, [item], config, {})
    return {row['observation']: json.loads(row['proof'])
            for row in state.connection.execute('SELECT observation, proof FROM body_members')}


def replace_vectors(db, ids, vectors):
    for oid, vector in zip(ids, vectors, strict=True):
        sample = np.zeros(4096, dtype='<f4')
        sample[:len(vector)] = vector
        sample /= np.linalg.norm(sample)
        db.execute('UPDATE body_observations SET embedding=? WHERE id=?', (sample.tobytes(), oid))


def test_frozen_bank_records_independent_votes_for_the_selected_mode(tmp_path):
    config = configuration(tmp_path)
    config.data['sapiensid']['identities']['attach_min_support'] = 2
    with FaceDatabase(config.database) as state:
        db = state.connection
        item, ids = body_scene(db, config, [0, 0, 0], ['A', 'A', None])
        db.executemany("UPDATE body_observations SET quality=json_set(quality,'$.quality.pixel_digest','repeat') "
                       "WHERE id=?", [(oid,) for oid in ids[:2]])
        db.commit()
        proof = saved(state, item, config)[ids[-1]]
        assert proof['reason'] == 'ambiguous_or_insufficient_face_body_bank'
        assert proof['independent_support'] == 1
        assert proof['required_support'] == proof['reference_count'] == 2


def test_shipped_policy_checks_every_pose_from_the_same_pixels(tmp_path):
    profile = Path(__file__).resolve().parents[1] / 'facial_recognition.yml'
    config = load(profile, database=tmp_path / 'body.sqlite', device='cpu')
    with FaceDatabase(config.database) as state:
        db = state.connection
        item, ids = body_scene(db, config, [0, 40, 0, -50], ['A', 'A', 'A', None])
        db.execute("UPDATE candidates SET payload=json_set(payload,'$.reason','known_identity')")
        cutoff = config.data['detection']['faceocc_logit_threshold']
        face = dict(pixels=140, sharpness=90, pose_deviation=0, visible_face_fraction=1,
                    visibility=dict(contract=TUNED_CONTRACT_ID if cutoff else CONTRACT_ID, logit_threshold=cutoff))
        db.execute('UPDATE observations SET quality=?', (json.dumps(face),))
        for oid, pixel in zip(ids, ['repeat', 'repeat', 'other', 'query'], strict=True):
            body = metadata()
            body['person']['bounds'] = [0, 0, 128, 240]
            body['quality'].update(width=128, pixel_digest=pixel, embedding_foreground='full')
            db.execute('UPDATE body_observations SET quality=? WHERE id=?', (json.dumps(body), oid))
        db.commit()
        unpenalized = replace(config, data=plain(config.data))
        unpenalized.data['sapiensid']['identities']['mixed_mask_score_penalty'] = 0.
        for policy in (unpenalized, config):
            decision = saved(state, item, policy)[ids[-1]]
            assert (decision['person'], decision['status'], decision['role']) == (None, 'withheld', 'auxiliary')
            assert decision['score'] == pytest.approx(.6427876)
            assert decision['minimum'] == 0.


@pytest.mark.parametrize('case,low,high,rival,expected_score,expected_check', [
    ('repeated_cue', .42, .49, .44, .355, 'body_match_or_cohesion'),
    ('repeated_target', .475, .485, .49, .380, 'competing_body_identity'),
    ('strong', .48, .51, .44, .395, 'confirmed'),
])
def test_contextual_anchor_uses_the_same_domain_score_for_independent_votes(
        tmp_path, case, low, high, rival, expected_score, expected_check):
    settings = dict(match_threshold=.360113, cohesion_threshold=.315, ambiguity_margin=.009,
                    attach_min_support=1, mixed_mask_score_penalty=.1,
                    tracklet_matching=True, body_first_matching=True)
    for extra in (False, True):
        location = tmp_path / str(extra)
        location.mkdir()
        config = configuration(location)
        config.data['sapiensid']['identities'].update(settings)
        first = [low, math.sqrt(1-low**2), 0]
        diagonal = math.sqrt((1-high**2)/2)
        second = [high, diagonal, diagonal]
        target = [1, 0, 0]
        other = [rival, 0, -math.sqrt(1-rival**2)]
        query = [math.sqrt(1-.05**2), 0, -.05]
        vectors = [first, second, target, other, other, query]
        owners = ['A', 'A', 'A', 'B', 'B', None]
        cues = list(range(6))
        domains = ['full', 'full', 'masked', 'full', 'full', 'masked']
        if extra:
            owners.append('A')
            repeat_target = case == 'repeated_target'
            cues.append(6 if repeat_target else 1)
            vectors.append(target if repeat_target else second)
            domains.append('masked' if repeat_target else 'full')
        with FaceDatabase(config.database) as state:
            db = state.connection
            item, ids = body_scene(db, config, [0]*len(cues), owners, cues=cues)
            replace_vectors(db, ids, vectors)
            db.executemany("UPDATE body_observations SET quality=json_set(quality,'$.quality.embedding_foreground',?) WHERE id=?",
                           zip(domains, ids, strict=True))
            if extra and case == 'repeated_target':
                db.execute("UPDATE body_observations SET quality=json_set(quality,'$.quality.pixel_digest','1-2') WHERE id=?", (ids[-1],))
            db.commit()
            decisions = saved(state, item, config)
            anchor = decisions[ids[2]]
            assert anchor['person'] == 'A'
            assert anchor['independent_support'] == 2
            assert set(anchor['witness_ids']) == set(ids[:2])
            assert anchor['minimum'] == pytest.approx(low-.1)
            assert anchor['runner'] == pytest.approx(rival-.1)
            assert anchor['rival'] == 'B'
            assert anchor['score'] == pytest.approx(expected_score)
            assert anchor['scene_anchor_check'] == expected_check
            assert (anchor['role'], anchor.get('reference_scope')) == (
                ('anchor', 'scene') if case == 'strong' else ('auxiliary', None))
            if case == 'repeated_cue':
                downstream = decisions[ids[5]]
                assert (downstream['person'], downstream['status'], downstream['role']) == ('B', 'accepted', 'auxiliary')
                assert set(downstream['witness_ids']) == set(ids[3:5])


COS_30 = float(np.float32(math.cos(math.radians(30))))


@pytest.mark.parametrize('minimum,accepted', [
    (.90, False), (.85, True), (COS_30, True),
    (math.nextafter(COS_30, 1.), False), (math.nextafter(COS_30, 0.), True),
])
def test_independent_strict_looks_respect_the_inclusive_minimum(tmp_path, minimum, accepted):
    config = configuration(tmp_path)
    config.data['sapiensid']['identities'].update(
        match_threshold=.8, cohesion_threshold=minimum, attach_min_support=2, ambiguity_margin=.05)
    with FaceDatabase(config.database) as state:
        item, ids = body_scene(state.connection, config, [-30, 30, 0], ['A', 'A', None])
        state.connection.commit()
        proof = saved(state, item, config)[ids[2]]
        assert proof['role'] == 'auxiliary'
        assert proof['minimum'] == COS_30
        assert proof['independent_support'] == proof['required_support'] == 2
        assert (proof['person'], proof['status']) == (('A', 'accepted') if accepted else (None, 'withheld'))
        assert set(proof['witness_ids']) == set(ids[:2])


def test_weak_independent_look_cannot_be_dropped_to_beat_a_rival(tmp_path):
    config = configuration(tmp_path)
    config.data['sapiensid']['identities'].update(
        match_threshold=.8, cohesion_threshold=.9, attach_min_support=2, ambiguity_margin=.05)
    with FaceDatabase(config.database) as state:
        db = state.connection
        item, ids = body_scene(db, config, [0]*6, ['A', 'A', None, 'A', 'B', 'B'])
        y = math.sqrt(1-.96**2)
        rival = [.88, 0, math.sqrt(1-.88**2)]
        replace_vectors(db, ids, [[.96, y, 0], [.96, -y, 0], [1, 0, 0],
                                  [.84, 0, math.sqrt(1-.84**2)], rival, rival])
        db.commit()
        proof = saved(state, item, config)[ids[2]]
        assert (proof['status'], proof['person'], proof['rival']) == ('withheld', None, 'B')
        assert proof['runner'] == pytest.approx(.88)
        assert proof['score'] == proof['minimum'] == pytest.approx(.84)
        assert set(proof['witness_ids']) == {ids[0], ids[1], ids[3]}
