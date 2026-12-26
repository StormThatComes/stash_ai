"""Measure current post-rebuild outcomes without copying membership proofs."""
import json

from stash_ai.recognition.body_identity import policy
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.run_diagnostics import body_assignment_counts
from tests.test_recognition_body_identity import configuration, scene


def test_active_body_assignment_counts_exclude_rejections_and_stale_members(tmp_path):
    cfg = configuration(tmp_path)
    cfg.data['execution']['profile_rebuild'] = True
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        item, ids = scene(db, cfg, vectors=[[1, 0]]*10)
        scene(db, cfg, scene='2')
        stamp = policy(cfg)
        cases = [
            ('accepted', '{}'), ('provisional', '{}'),
            ('withheld', '{"reason":"body_anchor_keypoint_rules"}'),
            ('withheld', '{"reason":"body_anchor_keypoint_rules_missing"}'),
            ('withheld', '{"reason":"private/path"}'), ('withheld', 'null'),
            ('withheld', '{"reason":"body_anchor_pixels"}'),
            ('accepted', '{}'), ('accepted', '{}'), ('accepted', '{}')]
        for i, (status, proof) in enumerate(cases):
            db.execute("INSERT INTO body_members VALUES (?,NULL,'auxiliary',?,?,?)",
                       (ids[i], status, 'old' if i == 7 else stamp, proof))
        db.execute("UPDATE body_observations SET rejected='person_overlap' WHERE id=?", (ids[8],))
        db.execute("UPDATE body_observations SET contract='old' WHERE id=?", (ids[9],))
        result = body_assignment_counts(db, cfg, [item, item])
        assert result == dict(body_members_accepted=1, body_members_provisional=1,
                              body_members_withheld=5, body_members_unassigned=1,
                              body_withheld_keypoint_rules=2, body_withheld_pixels=1)
        assert 'private' not in json.dumps(result)
        assert db.in_transaction
        assert body_assignment_counts(db, cfg, []) == {}
        cfg.data['sapiensid']['identities']['enabled'] = False
        assert body_assignment_counts(db, cfg, [item]) == {}


def test_disabled_profile_does_not_read_memberships(tmp_path):
    cfg = configuration(tmp_path)
    cfg.data['execution']['profile_rebuild'] = False
    assert body_assignment_counts(None, cfg, [{'scan': '1'}]) == {}


def test_offline_profile_records_assignment_counts(tmp_path, monkeypatch):
    from dataclasses import replace
    from stash_ai.recognition import run_diagnostics
    from stash_ai.recognition.config import plain
    from tests.test_recognition_run import run, setup

    config, client, services, _ = setup(tmp_path, monkeypatch)
    config = replace(config, data=plain(config.data))
    config.data['execution']['profile_rebuild'] = True
    def counts(db, cfg, selected):
        assert len(selected) == 1
        assert db.execute('SELECT status FROM scans WHERE id=?', (selected[0]['scan'],)).fetchone()[0] == 'complete'
        return {'body_members_accepted': 2, 'body_members_withheld': 1}
    monkeypatch.setattr(run_diagnostics, 'body_assignment_counts', counts)
    assert run(config, replace(services, publish_results=False), '1') == 0
    assert not client.writes
    with FaceDatabase(config.database) as state:
        values = json.loads(state.connection.execute('SELECT summary FROM runs').fetchone()[0])['counts']
        assert values['body_members_accepted'] == 2 and values['body_members_withheld'] == 1
