"""Check local body seeds before they can become frozen attachment targets."""
import json
import math

import pytest

from stash_ai.recognition.body_identity import rebuild, scene_plan
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.fragmentation_records import decision
from tests.test_recognition_body_identity import configuration, scene


def vector(degrees):
    angle = math.radians(degrees)
    return [math.cos(angle), math.sin(angle)]


def setup_core(tmp_path, support=2):
    config = configuration(tmp_path)
    config.data['sapiensid']['identities'].update(
        min_support=support, match_threshold=.85, cohesion_threshold=.80)
    return config


@pytest.mark.parametrize('support', [2, 3])
def test_review_precedes_support_origins_and_auxiliary_attachment(tmp_path, support):
    config = setup_core(tmp_path, support)
    with FaceDatabase(config.database) as state:
        db = state.connection
        # The last seed clears the running mean. The first seed's mean
        # against the other two is only 0.842 without its own vote.
        item, (bad, left, right, weak) = scene(db, config, vectors=list(map(vector, [0, 29, 36, 32])))
        db.execute("UPDATE body_observations SET quality=json_set(quality,'$.quality.sharpness',0) WHERE id=?",
                   (weak,))
        db.commit()
        _, _, plan = scene_plan(db, item['scan'], config)
        failed = plan[bad]
        assert failed['reason'] == 'body_core_inconsistent'
        assert failed['status'] == 'withheld' and failed['person'] is None
        assert failed['core_review']['reason'] == 'weak_mean'
        assert failed['score'] < .85 and failed['minimum'] >= .80
        assert set(failed['witness_ids']) == {left, right}
        assert plan[left]['person'] == plan[right]['person']
        for oid in (left, right):
            assert plan[oid]['independent_support'] == 2
            assert plan[oid]['core_review']['reference_count'] == 1
            assert plan[oid]['core_review']['reason'] == 'confirmed'
        if support == 2:
            assert plan[left]['status'] == 'accepted'
            assert plan[weak]['person'] == plan[left]['person']
            assert plan[weak]['reason'] == 'body_core_attachment'
            assert set(plan[weak]['witness_ids']) == {left, right}
        else:
            assert plan[left]['status'] == 'provisional'
            assert plan[weak]['person'] is None
            assert plan[weak]['attachment_blocker'] == 'no_eligible_core'

        rebuild(state, [item], config, {item['scan']: []})
        assert {r[0] for r in db.execute('SELECT observation FROM body_origins')} == {left, right}
        row = db.execute('SELECT *,observation AS id,person AS decision_owner,NULL AS face '
                         'FROM body_members WHERE observation=?', (bad,)).fetchone()
        payload = json.loads(row['proof'])
        payload['core_review']['extra'] = bad
        report = decision(row, payload, row['policy'], body=True)
        assert report['core_review'] == failed['core_review']
        assert all(oid not in json.dumps(report) for oid in (bad, left, right))


@pytest.mark.parametrize('duplicate', ['pixel_digest', 'appearance_hash'])
def test_repeated_crop_cannot_confirm_the_first_seed(tmp_path, duplicate):
    config = setup_core(tmp_path)
    config.data['sapiensid']['identities']['min_appearance_distance'] = 2
    with FaceDatabase(config.database) as state:
        db = state.connection
        item, ids = scene(db, config, vectors=list(map(vector, [0, 0, 29, 36])))
        values = ['a', 'a'] if duplicate == 'pixel_digest' else ['01', '03']
        db.executemany("UPDATE body_observations SET quality=json_set(quality,?,?) WHERE id=?",
                       [('$.quality.' + duplicate, value, oid) for value, oid in zip(values, ids)])
        db.commit()
        _, _, plan = scene_plan(db, item['scan'], config)
        for oid in ids[:2]:
            assert plan[oid]['reason'] == 'body_core_inconsistent'
            assert set(plan[oid]['witness_ids']) == set(ids[2:])
        assert all(plan[oid]['independent_support'] == 2 for oid in ids[2:])


def test_cohesive_core_can_have_a_pair_below_the_mean_gate(tmp_path):
    config = setup_core(tmp_path, support=3)
    with FaceDatabase(config.database) as state:
        item, ids = scene(state.connection, config, vectors=list(map(vector, [0, 25, 35])))
        state.connection.commit()
        _, _, plan = scene_plan(state.connection, item['scan'], config)
        assert all(plan[oid]['status'] == 'accepted' for oid in ids)
        assert all(plan[oid]['core_review']['reference_count'] == 2 for oid in ids)
        proof = plan[ids[0]]['core_review']
        assert proof['minimum'] < .85 <= proof['score']
        assert proof['reason'] == 'confirmed'


def test_peer_review_preserves_mixed_mask_penalty(tmp_path):
    config = setup_core(tmp_path)
    config.data['sapiensid']['identities']['mixed_mask_score_penalty'] = .1
    with FaceDatabase(config.database) as state:
        db = state.connection
        item, ids = scene(db, config, vectors=list(map(vector, [0, 16, 25])))
        db.executemany("UPDATE body_observations SET quality=json_set(quality,'$.quality.embedding_foreground',?) "
                       "WHERE id=?", zip(('full', 'masked', 'masked'), ids))
        db.commit()
        _, _, plan = scene_plan(db, item['scan'], config)
        proof = plan[ids[0]]['core_review']
        assert proof['score'] == pytest.approx((vector(16)[0] + vector(25)[0]) / 2 - .1)
        assert plan[ids[0]]['reason'] == 'body_core_inconsistent'
        assert all(plan[oid]['status'] == 'accepted' for oid in ids[1:])
