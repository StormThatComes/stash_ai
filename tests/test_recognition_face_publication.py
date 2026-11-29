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
