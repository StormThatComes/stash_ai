import sqlite3
import pytest
from stash_ai.recognition.stage_checkpoints import Plans,scope,report
from stash_ai.recognition.database import FaceDatabase
from tests.test_recognition_body_identity import configuration,scene


def test_stage_plan_survives_main_rollback_and_raw_edits_invalidate(tmp_path):
    config=configuration(tmp_path);config.data['execution']['rebuild_checkpoint_scenes']=1
    calls=[]
    with FaceDatabase(config.database) as state:
        item,ids=scene(state.connection,config);state.connection.commit()
        def build():calls.append(1);return dict(decisions=[],proof='all original witnesses')
        for attempt in range(2):
            state.connection.execute('BEGIN')
            with scope(state,config):assert report(state.connection,[item],config,'body-global',build)['decisions']==[]
            state.connection.rollback()
        assert len(calls)==1
        state.connection.execute("UPDATE body_observations SET quality=json_set(quality,'$.new_evidence',1) WHERE id=?",(ids[0],))
        state.connection.commit()
        with scope(state,config):report(state.connection,[item],config,'body-global',build)
        assert len(calls)==2


def test_stage_corruption_is_miss_and_foreign_file_is_preserved(tmp_path):
    store=Plans(tmp_path/'faces',1048576)
    try:
        store.put('body-scene','input',{'one':'decision'})
        store.db.execute("UPDATE plans SET payload='{}'");store.db.commit()
        assert store.get('body-scene','input') is None
    finally:store.close()
    path=tmp_path/'foreign.stage-plans.sqlite3'
    with sqlite3.connect(path) as db:db.execute('CREATE TABLE valuable(value)')
    original=path.read_bytes()
    with pytest.raises(ValueError,match='foreign'):Plans(tmp_path/'foreign',1048576).open()
    assert path.read_bytes()==original


@pytest.mark.parametrize('correct_links', [False, True])
@pytest.mark.parametrize('legacy_scene', [False, True])
def test_old_contact_scene_plan_reuse_depends_on_correction(tmp_path, monkeypatch, correct_links, legacy_scene):
    from stash_ai.recognition import body_identity, stage_checkpoints
    from stash_ai.recognition.clustering import matching_policy
    from stash_ai.recognition.config import digest
    from stash_ai.recognition.rooted_witnesses import VIEW_POLICY
    from stash_ai.recognition.scene_artifacts import body_key

    config = configuration(tmp_path)
    config.data['execution']['rebuild_checkpoint_scenes'] = 1
    identities = config.data['sapiensid']['identities']
    identities['correct_contact_face_links'] = correct_links
    # Plans predating the scene rule change must always miss, even with correction off.
    old_policy = digest([body_identity.LOCAL_POLICY_VERSION, body_identity.contract(config),
                         matching_policy(config), identities, VIEW_POLICY, 'anonymous-track-lineage-v2'])
    with FaceDatabase(config.database) as state, scope(state, config):
        item, _ = scene(state.connection, config, '1')
        plans = stage_checkpoints.current()
        with monkeypatch.context() as previous:
            if legacy_scene:
                previous.setattr(body_identity, 'local_policy', lambda _: old_policy)
            else:
                # Isolate the original-face proof revision, retaining all other policy stamps.
                def without_original_face(inputs):
                    return digest([v for v in inputs if v != 'contact-correction-original-face-v1'])
                previous.setattr(body_identity, 'digest', without_original_face)
            old_key = body_key(state.connection, item['scan'], config)
            plans.put('body-scene', old_key, {'old': 'plan'})
        current = plans.get('body-scene', body_key(state.connection, item['scan'], config))
        assert current == (None if legacy_scene or correct_links else {'old': 'plan'})


@pytest.mark.parametrize('revision', ['local', 'global'])
def test_previous_body_policy_rebuilds_only_selected_decisions_from_retained_embeddings(tmp_path, monkeypatch, revision):
    from stash_ai.recognition import body_cache, body_identity, stage_checkpoints
    from stash_ai.recognition.publication import PendingRecognition
    from stash_ai.recognition.publication_queue import plan, validate
    from stash_ai.recognition.rebuild import rebuild_selected
    from stash_ai.recognition.scanning import scan_identity
    from stash_ai.recognition.scene_artifacts import body_key

    config = configuration(tmp_path)
    config.data['execution'].update(rebuild_checkpoint_scenes=1, derived_cache_bytes=0)
    config.data['sapiensid']['global_matching']['enabled'] = revision == 'global'

    def queue(db):
        return {entry['scene']: entry for entry in plan(db, 'scope', 'ns', config)}

    def evidence(db):
        return list(db.execute('SELECT id, face, contract, embedding FROM body_observations ORDER BY id'))

    def assignments(db):
        return list(db.execute('SELECT observation, person, role, status, proof FROM body_members ORDER BY observation'))

    def checkpoint(state, item):
        with scope(state, config):
            key = body_key(state.connection, item['scan'], config)
            return stage_checkpoints.current().get('body-scene', key)

    with monkeypatch.context() as previous:
        if revision == 'local':
            previous.setattr(body_identity, 'LOCAL_POLICY_VERSION', 'body-local-v56-witness-cohesion')
        else:
            # The previous final membership policy was the scene policy alone.
            previous.setattr(body_identity, 'policy', body_identity.local_policy)
            previous.setattr(body_cache, 'GLOBAL_POLICY_VERSION', 'body-global-fragments-v3')
        old_policy = body_identity.policy(config)
        with FaceDatabase(config.database) as state:
            db = state.connection
            first, first_ids = scene(db, config, '1')
            second, _ = scene(db, config, '2', vectors=[[0., 1.]] * 3)
            db.execute('UPDATE scans SET policy_sha=?', (scan_identity(config, 'ns'),))
            db.commit()
            original_evidence = evidence(db)
            rebuild_selected(state, [first, second], config)
            # The first rebuild created durable origins. Store a scene plan and a warm
            # stamp for this selection with those same origins present on the next run.
            rebuild_selected(state, [first], config)
            rebuild_selected(state, [first], config)
            assert state.body_rebuild_mode == 'warm'
            old_queue = queue(db)
            assert {scene: entry['status'] for scene, entry in old_queue.items()} == {'1': 'ready', '2': 'ready'}
            old_assignments = assignments(db)
            assert len(old_assignments) == len(original_evidence) == 6
            assert all(row['status'] == 'accepted' and row['person'] for row in old_assignments)
            assert set(checkpoint(state, first)) == set(first_ids)

    with FaceDatabase(config.database) as state:
        db = state.connection
        stale = queue(db)
        assert {scene: entry['status'] for scene, entry in stale.items()} == {'1': 'blocked', '2': 'blocked'}
        with pytest.raises(PendingRecognition, match='policy changed'):
            validate(db, 'scope', 'ns', old_queue['1'], config)
        if revision == 'global':
            assert set(checkpoint(state, first)) == set(first_ids)
        else:
            assert checkpoint(state, first) is None

        rebuild_selected(state, [first], config)
        assert state.body_rebuild_mode == 'cold'
        assert set(checkpoint(state, first)) == set(first_ids)
        current = queue(db)
        assert current['1']['status'] == 'ready'
        assert current['1']['people'] == old_queue['1']['people']
        assert current['1']['revision'] != old_queue['1']['revision']
        assert current['2'] == stale['2']
        assert assignments(db) == old_assignments
        assert evidence(db) == original_evidence
        policies = db.execute('SELECT DISTINCT b.scan, m.policy FROM body_observations b '
                              'JOIN body_members m ON m.observation=b.id')
        assert {tuple(row) for row in policies} == {
            (first['scan'], body_identity.policy(config)), (second['scan'], old_policy)
        }

        rebuild_selected(state, [first], config)
        assert state.body_rebuild_mode == 'warm'
        assert queue(db) == current
