import json

import numpy as np
import pytest

from stash_ai.recognition.body_global import banks, reconcile
from stash_ai.recognition.body_identity import policy, rebuild
from stash_ai.recognition.database import FaceDatabase, encoded
from stash_ai.recognition.hybrid_evidence import Identity
from stash_ai.recognition.hybrid_guards import retain
from stash_ai.recognition.resource_errors import ResourceLimit
from tests.test_recognition_body_identity import configuration, scene


def face(db, scan, cue, identifier):
    db.execute('INSERT INTO observations VALUES (?,?,?,?,?,?,?,?,?,?,?,NULL)',
               (identifier, scan, cue, float(cue), '', '[]', '[]', '{}', None, 2,
                np.array([1., 0.], dtype='<f4').tobytes()))


def correct(db, body, face_id):
    db.execute("UPDATE body_members SET proof=json_set(proof,'$.contact_correction',json(?)) WHERE observation=?",
               (encoded(dict(original_face=face_id)), body))


def save(db, alias, proof):
    db.execute('UPDATE identity_merges SET evidence=? WHERE source=?', (encoded(proof), alias['source']))


def faces(db, config, alias):
    return list(banks(db, config, 'scope', 'ns')[alias['target']]['face_ids'])


def guards(db, config, alias):
    identity = Identity(alias['target'], (), np.empty((0, 2)), np.empty((0, 4096)), ())
    return retain(db, config, 'scope', 'ns', [identity])[0]


@pytest.fixture
def global_alias(tmp_path):
    config = configuration(tmp_path)
    with FaceDatabase(config.database) as state:
        db = state.connection
        first, bodies = scene(db, config, '1')
        second, _ = scene(db, config, '2')
        db.commit()
        selected = [first, second]
        local = rebuild(state, selected, config, {s['scan']: [] for s in selected})
        owner = local[first['scan']][0]['person']
        for cue, identifier in enumerate(('pointer', 'independent', 'later')):
            face(db, first['scan'], cue, identifier)
        for body, identifier in zip(bodies, ('pointer', 'independent')):
            db.execute('UPDATE body_observations SET face=? WHERE id=?', (identifier, body))
        db.execute('INSERT INTO members VALUES (?,?)', ('independent', owner))
        config.data['sapiensid']['global_matching']['enabled'] = True
        db.execute('UPDATE body_members SET policy=?', (policy(config),))
        reconcile(state, selected, config)
        alias = db.execute('SELECT source,target,evidence FROM identity_merges').fetchone()
        yield db, config, bodies, owner, alias


def test_only_the_specific_corrected_link_loses_its_veto(global_alias):
    db, config, bodies, owner, alias = global_alias
    proof = json.loads(alias['evidence'])
    assert proof['face_witnesses'][owner] == ['independent', 'pointer']
    assert proof['face_witness_body_links'] == {owner: {'pointer': [bodies[0]]}}
    correct(db, bodies[0], 'pointer')
    correct(db, bodies[1], 'independent')
    assert db.execute('SELECT face FROM body_observations WHERE id=?', (bodies[0],)).fetchone()[0] == 'pointer'
    assert faces(db, config, alias) == ['independent']
    guarded = guards(db, config, alias)
    assert guarded.guard_observations == ('independent',) and not guarded.guard_missing

    # The correction still identifies the historic wrong link after a new raw association.
    db.execute("UPDATE body_observations SET face='later' WHERE id=?", (bodies[0],))
    assert faces(db, config, alias) == ['independent', 'later']
    assert guards(db, config, alias).guard_observations == ('independent',)
    db.execute("UPDATE body_observations SET face='pointer' WHERE id=?", (bodies[1],))
    assert faces(db, config, alias) == ['independent', 'later', 'pointer']


def test_complete_and_legacy_history_retain_only_justified_vetoes(global_alias):
    db, config, bodies, owner, alias = global_alias
    proof = json.loads(alias['evidence'])
    correct(db, bodies[0], 'pointer')
    del proof['face_witness_body_links']
    save(db, alias, proof)
    # The old, untyped explicit witness might have come from a facial membership.
    assert faces(db, config, alias) == ['independent', 'pointer']
    assert guards(db, config, alias).guard_missing == ('pointer',)

    proof['face_witnesses'] = {owner: ['independent']}
    proof['face_witness_body_links'] = {}
    save(db, alias, proof)
    # The old correction cannot identify the raw association it disavowed.
    db.execute("UPDATE body_members SET proof=json_remove(proof,'$.contact_correction.original_face') "
               'WHERE observation=?', (bodies[0],))
    assert faces(db, config, alias) == ['independent', 'pointer']
    assert guards(db, config, alias).guard_observations == ('independent',)

    # Only the old core address can now corroborate the pointer. The explicitly complete
    # snapshot excludes it, while a legacy snapshot retains the original veto.
    db.execute('DELETE FROM body_members WHERE observation=?', (bodies[0],))
    assert faces(db, config, alias) == ['independent']
    del proof['face_witness_body_links']
    del proof['face_witnesses']
    save(db, alias, proof)
    assert faces(db, config, alias) == ['independent', 'pointer']
    assert guards(db, config, alias).guard_missing == ('pointer',)


def test_long_inherited_provenance_obeys_plan_bytes(global_alias):
    db, config, _, owner, alias = global_alias
    proof = json.loads(alias['evidence'])
    proof['face_witness_body_links'] = {owner: {'pointer': [f'body-{i}' for i in range(512)]}}
    save(db, alias, proof)
    config.data['sapiensid']['execution']['plan_bytes'] = len(encoded(proof)) + 1024
    with pytest.raises(ResourceLimit, match='plan_bytes'):
        faces(db, config, alias)
    with pytest.raises(ResourceLimit, match='plan_bytes'):
        guards(db, config, alias)


def test_scene_promotion_freezes_only_valid_detector_links(tmp_path):
    config = configuration(tmp_path)
    with FaceDatabase(config.database) as state:
        db = state.connection
        item, bodies = scene(db, config)
        db.commit()
        selected = [item]
        local = rebuild(state, selected, config, {item['scan']: []})
        origin = local[item['scan']][0]['person']
        db.execute("INSERT INTO people VALUES ('face-owner','scope','ns',0,NULL,'face-token')")
        for cue, identifier in enumerate(('eligible', 'corrected')):
            face(db, item['scan'], cue, identifier)
            db.execute('UPDATE body_observations SET face=? WHERE id=?', (identifier, bodies[cue]))
        db.execute("INSERT INTO members VALUES ('eligible','face-owner')")
        db.execute("UPDATE body_members SET person='face-owner'")
        correct(db, bodies[1], 'corrected')
        reconcile(state, selected, config)
        alias = db.execute('SELECT source,target,evidence FROM identity_merges').fetchone()
        proof = json.loads(alias['evidence'])
        assert proof['route'] == 'body_scene'
        assert proof['face_witnesses'] == {origin: ['eligible']}
        assert proof['face_witness_body_links'] == {origin: {'eligible': [bodies[0]]}}
        assert guards(db, config, alias).guard_observations == ('eligible',)
