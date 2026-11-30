"""Publication must consume terminal decisions for the requested face policy."""
import json

import pytest
import yaml

from stash_ai.recognition.clustering import matching_policy
from stash_ai.recognition.config import digest, load
from stash_ai.recognition.config_layout import v2_document
from stash_ai.recognition.database import FaceDatabase
from tests.test_recognition_rebuild import changed
from tests.test_recognition_run import independent_media, run, setup


def config_version(config, version, tmp_path):
    if version == 1:
        return config
    document = v2_document(config.data)
    execution = tmp_path / 'facial_recognition_execution.yml'
    execution.write_text(yaml.safe_dump(dict(version=2, execution=document.pop('execution'))))
    document['execution_file'] = execution.name
    path = tmp_path / 'face-v2.yml'
    path.write_text(yaml.safe_dump(document))
    return load(path)


@pytest.mark.parametrize('version', [1, 2])
def test_returning_to_previous_policy_restores_terminal_decisions(tmp_path, monkeypatch, version):
    config, client, services, backends = setup(tmp_path, monkeypatch)
    independent_media(monkeypatch)
    first = config_version(config, version, tmp_path)
    second = config_version(changed(config, recognition=dict(ambiguity_margin=.13)), version, tmp_path)
    decisions = []
    for index, current in enumerate((first, second, first, first)):
        assert run(current, services, '1') == 0
        with FaceDatabase(current.database) as state:
            db = state.connection
            if version == 2:
                if index == 0:
                    descriptor = json.loads(db.execute("SELECT value FROM metadata "
                        "WHERE key LIKE 'identity-rebuild:%'").fetchone()[0])
                elif index == 1:
                    # Old versions could certify this superseded descriptor at the current generation.
                    from stash_ai.recognition.dependencies import version as generation
                    with db:
                        db.execute("UPDATE evidence_fingerprints SET version=?,digest=? "
                                   "WHERE kind='completed' AND policy=?",
                                   (generation(db), digest(descriptor), descriptor['fingerprint']))
            rows = db.execute(
                "SELECT o.id,m.person,c.policy,c.status,json_extract(c.payload,'$.reference_role') "
                "FROM observations o JOIN members m ON m.observation=o.id JOIN candidates c "
                "ON c.rowid=(SELECT max(h.rowid) FROM candidates h "
                "WHERE json_extract(h.payload,'$.observation')=o.id) ORDER BY o.id").fetchall()
            assert len(rows) == 3 and all(row['policy'] == matching_policy(current) for row in rows)
            decisions.append([(r[0], r[1], r[3], r[4]) for r in rows])
    assert all(result == decisions[0] for result in decisions)
    assert len(backends) == 1
    assert [event[0] for event in client.writes] == ['create', 'link']


@pytest.mark.parametrize('version', [1, 2])
def test_weak_detections_publish_withheld_decisions_without_creating_people(tmp_path, monkeypatch, version):
    from stash_ai.recognition.models import checked_detection
    from tests.helpers.recognition import Backend, FACE

    class WeakBackend(Backend):
        def detect(self, image):
            return [checked_detection([*FACE.row[:-1], .7])]

    config, client, services, _ = setup(tmp_path, monkeypatch)
    config = changed(config, detection=dict(score_threshold=.8, candidate_score_threshold=.5))
    config = config_version(config, version, tmp_path)
    independent_media(monkeypatch)
    backend = WeakBackend()
    services.backend = lambda *args: backend
    for _ in range(2):
        assert run(config, services, '1') == 0
        with FaceDatabase(config.database) as state:
            db = state.connection
            assert db.execute('SELECT COUNT(*) FROM people').fetchone()[0] == 0
            rows = db.execute(
                "SELECT o.id FROM observations o JOIN candidates c ON json_extract(c.payload,'$.observation')=o.id "
                "WHERE o.rejected IS NULL AND o.embedding IS NOT NULL AND json_extract(o.quality,'$.query_only') "
                "AND c.policy=? AND c.status='withheld' AND c.person IS NULL "
                "AND json_extract(c.payload,'$.reason')='auxiliary_unmatched'", (matching_policy(config),))
            assert len(list(rows)) == 3
    assert backend.calls == 3
    assert not client.writes


@pytest.mark.parametrize('support,enabled,rival,expected', [
    (2, True, False, 'auxiliary_identity'),
    (3, True, False, 'auxiliary_insufficient_support'),
    (2, False, False, 'auxiliary_disabled'),
    (2, True, True, 'auxiliary_ambiguous'),
])
def test_weak_face_uses_frozen_anchors_and_auxiliary_guards(tmp_path, support, enabled, rival, expected):
    import numpy as np
    from stash_ai.recognition.rebuild import rebuild_selected
    from tests.test_recognition_clustering import scan, setup as cluster_config
    from tests.test_recognition_pose_policy import membership

    config = cluster_config(tmp_path, dict(auxiliary_min_support=support, auxiliary_matching=enabled))
    with FaceDatabase(config.database) as state:
        first, second = np.eye(4)[:2]
        query = (first + second) / np.sqrt(2) if rival else first
        evidence = [[first] * 3]
        if rival:
            evidence.append([second] * 3)
        evidence.append([query] * 2)
        selected = []
        for scene, vectors in enumerate(evidence, 1):
            key, _ = scan(state, config, str(scene), vectors, count=len(vectors))
            selected.append(dict(scene=str(scene), scan=key))
        state.connection.execute("UPDATE observations SET quality=json_set(quality,'$.query_only',json('true')) "
                                 "WHERE scan=?", (key,))
        state.connection.commit()
        rebuild_selected(state, selected, config)
        rows = membership(state, key)
        assert len(rows) == 2
        for row in rows:
            payload = json.loads(row['payload'])
            assert payload['reason'] == expected
            assert (row['status'], payload['reference_role']) == (
                'accepted' if expected == 'auxiliary_identity' else 'withheld', 'attachment')
            assert not payload['reference_selected']


def test_ready_checkpoint_missing_weak_face_decisions_repeats_auxiliary_stage(tmp_path, monkeypatch):
    from stash_ai.recognition import rebuild
    from tests.test_recognition_clustering import setup as cluster_config
    from tests.test_recognition_replay_checkpoints import configured, selection

    config = configured(cluster_config(tmp_path))
    with FaceDatabase(config.database) as state:
        selected = selection(state, config, count=1)
        db = state.connection
        db.execute("UPDATE observations SET quality=json_set(quality,'$.query_only',json('true'))")
        db.commit()
        with monkeypatch.context() as old:
            old.setattr(rebuild, 'apply_auxiliary', lambda *args, **kwargs: None)
            def stop(*args, **kwargs):
                raise RuntimeError('interrupted after saving the ready checkpoint')
            old.setattr(rebuild, '_apply', stop)
            with pytest.raises(RuntimeError, match='after saving the ready checkpoint'):
                rebuild.rebuild_selected(state, selected, config)
        assert not list(db.execute('SELECT id FROM candidates'))
        result = rebuild.rebuild_selected(state, selected, config)
        assert result[selected[0]['scan']] == [dict(person=None, status='withheld', observations=3)]
        assert state.last_rebuild_profile['counts']['checkpoint_rejections'] >= 1
