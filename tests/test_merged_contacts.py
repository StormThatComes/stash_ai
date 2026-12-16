import json

import pytest

from stash_ai.recognition.contact_face_evidence import VERSION
from stash_ai.recognition.database import FaceDatabase, encoded
from stash_ai.recognition.merged_contacts import recheck
from tests.test_recognition_observation_exclusions import linked_fixture


def withheld(db, faces, bodies, people, cue, rival, *, confirmed=True):
    scan = db.execute("SELECT scan FROM observations WHERE id=?", (faces[cue],)).fetchone()[0]
    temporal = dict(reason='temporal_identity_conflict', original_owner=people[0], neighbours=[
        dict(cue=rival, credible_rival=True, rival_owner=people[1],
             rival_observation=bodies[rival], rival_face=faces[rival])])
    local = dict(confirmed=confirmed, version=VERSION, face=faces[cue], reason='same_frame_upper_body')
    proof = dict(reason='unconfirmed_contact_face', status='withheld', person=None, role='auxiliary',
                 contact_confirmation=dict(same_frame=local, temporal=temporal),
                 track_blocker=dict(reason='unresolved_partner'))
    db.execute("UPDATE body_members SET status='withheld',person=NULL,role='auxiliary',proof=? "
               "WHERE observation=?", (encoded(proof), bodies[cue]))
    return [dict(scan=scan)]


def alias(db, people):
    db.execute("INSERT INTO identity_merges VALUES (?,?,1,?,'local')",
               (people[1], people[0], encoded(dict(route='body_global'))))


def test_unresolved_then_committed_rivals_can_only_be_attachments(tmp_path):
    cfg, faces, groups, owners = linked_fixture(tmp_path)
    bodies = groups[0]
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        selected = withheld(db, faces, bodies, owners, 0, 1)
        recheck(db, selected, cfg)
        assert not db.execute("SELECT person FROM body_members WHERE observation=?", (bodies[0],)).fetchone()[0]
        alias(db, owners)
        recheck(db, selected, cfg)
        recheck(db, selected, cfg)
        owner, status, role, raw = db.execute("SELECT person,status,role,proof FROM body_members WHERE observation=?",
                                              (bodies[0],)).fetchone()
        assert (owner, status, role) == (owners[0], 'accepted', 'auxiliary')
        proof = json.loads(raw)
        assert proof['reference_scope'] == 'none' and proof['reason'] == 'contact_face_attachment'
        assert proof['claim_review'] == 'resolved_temporal_rival' and 'track_blocker' not in proof
        assert proof['contact_confirmation']['temporal']['reason'] == 'temporal_identity_conflict'
        assert [p['reason'] for p in proof['previous_attempts']] == ['unconfirmed_contact_face']


@pytest.mark.parametrize('block', ['occupied', 'rival_changed', 'missing_local', 'different_face',
                                   'second_rival', 'query_only', 'lost_member', 'duplicate_claim', 'pending', 'pending_chain'])
def test_committed_alias_cannot_override_local_or_current_conflicts(tmp_path, block):
    cfg, faces, groups, owners = linked_fixture(tmp_path)
    bodies = groups[0]
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        selected = withheld(db, faces, bodies, owners, 0, 1, confirmed=block!='missing_local')
        alias(db, owners)
        if block == 'pending':
            db.execute("UPDATE identity_merges SET status='pending' WHERE source=?", (owners[1],))
        elif block == 'pending_chain':
            db.execute("UPDATE identity_merges SET target=? WHERE source=?", (owners[2], owners[1]))
            db.execute("INSERT INTO identity_merges VALUES (?,?,1,'{}','pending')", (owners[2], owners[0]))
        elif block == 'occupied':
            db.execute("UPDATE body_observations SET cue=0 WHERE id=?", (bodies[2],))
        elif block == 'rival_changed':
            db.execute("UPDATE members SET person=? WHERE observation=?", (owners[2], faces[1]))
        elif block == 'different_face':
            db.execute("UPDATE body_observations SET face=? WHERE id=?", (faces[2], bodies[1]))
        elif block == 'second_rival':
            db.execute("UPDATE body_members SET proof=json_insert(proof,"
                       "'$.contact_confirmation.temporal.neighbours[#]',json(?)) WHERE observation=?",
                       (encoded(dict(credible_rival=True, rival_owner=owners[2], cue=1,
                                     rival_observation=bodies[1], rival_face=faces[1])), bodies[0]))
        elif block == 'query_only':
            db.execute("UPDATE body_observations SET quality=json_set(quality,'$.quality.query_only',1) "
                       "WHERE id=?", (bodies[0],))
        elif block == 'lost_member':
            db.execute("DELETE FROM members WHERE observation=?", (faces[1],))
        elif block == 'duplicate_claim':
            withheld(db, faces, bodies, owners, 2, 1)
            db.execute("UPDATE observations SET cue=0 WHERE id=?", (faces[2],))
            db.execute("UPDATE body_observations SET cue=0 WHERE id=?", (bodies[2],))
        recheck(db, selected, cfg)
        assert db.execute("SELECT status FROM body_members WHERE observation=?", (bodies[0],)).fetchone()[0] == 'withheld'
