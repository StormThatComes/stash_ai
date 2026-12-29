"""Reusing an earlier VTT measurement must preserve its admission policy."""
from contextlib import closing

import numpy as np
import pytest

from stash_ai.recognition import body_observations, person_signal
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.media import SpriteInput
from stash_ai.recognition.person_collection import PersonCollector
from stash_ai.recognition.scanning import scan_scene
from tests.helpers.recognition import Backend, MediaClient
from tests.test_recognition_body_collection import Persons, settings


@pytest.mark.parametrize('first,second', [(64, 200), (200, 64)])
def test_body_policy_round_trip_repairs_cached_projection_without_inference(tmp_path, monkeypatch, first, second):
    monkeypatch.setattr('stash_ai.recognition.sapiensid_v1.prepare_person_input', lambda *args: (np.zeros(1),) * 3)
    config, client, model = settings(tmp_path), MediaClient(), Persons(1)
    with FaceDatabase(config.database) as state, SpriteInput(client, client.scene, config) as source:
        db = state.connection
        for index, minimum in enumerate((first, second, first, second, second)):
            config.data['sapiensid']['collection']['min_person_pixels'] = minimum
            scan, reused = scan_scene(state, 'scope', client.scene, config, 'ns', source, Backend)
            assert reused == bool(index)
            with closing(PersonCollector(config, {}, lambda *args: model)) as collector:
                assert collector.enrich(db, scan, source) == (3 if index < 2 else 0)
            bodies = body_observations.coverage(db, config, [scan])
            views = person_signal.coverage(db, config, [scan])
            assert bodies['ready'] == views['ready'] == (3 if minimum == 64 else 0)
            assert bodies['rejected'] == views['unavailable'] == 3 - bodies['ready']
            assert db.execute('SELECT COUNT(*) FROM person_evidence').fetchone()[0] == 3
            assert not db.execute('PRAGMA foreign_key_check').fetchall()
        assert (model.calls, model.embedded) == (6, 3)


@pytest.mark.parametrize('prepared', [False, True])
def test_direct_face_collection_does_not_reuse_an_independent_rejection(tmp_path, monkeypatch, prepared):
    from tests.test_recognition_person_collection import Person

    class Prepared(Person):
        def person_input(self, image, face):
            return [0, 0, image.width, image.height], []

        def embed_inputs(self, inputs):
            self.calls += len(inputs)
            return [np.ones(4096) for _ in inputs]

    monkeypatch.setattr('stash_ai.recognition.sapiensid_v1.prepare_person_input', lambda *args: (np.zeros(1),) * 3)
    config, client, direct = settings(tmp_path), MediaClient(), Prepared() if prepared else Person()
    config.data['sapiensid']['collection']['min_person_pixels'] = 200
    with FaceDatabase(config.database) as state, SpriteInput(client, client.scene, config) as source:
        db = state.connection
        scan, _ = scan_scene(state, 'scope', client.scene, config, 'ns', source, Backend)
        with closing(PersonCollector(config, {}, lambda *args: Persons(1))) as collector:
            collector.enrich(db, scan, source)
        assert person_signal.coverage(db, config, [scan])['unavailable'] == 3
        config.data['sapiensid']['collection']['enabled'] = False
        with closing(PersonCollector(config, {}, lambda *args: direct)) as collector:
            assert collector.enrich(db, scan, source) == 3
            assert collector.enrich(db, scan, source) == 0
        assert direct.calls == 3
        assert person_signal.coverage(db, config, [scan])['ready'] == 3
        config.data['sapiensid']['collection']['enabled'] = True
        with closing(PersonCollector(config, {}, lambda *args: pytest.fail('must use retained projections'))) as collector:
            assert collector.enrich(db, scan, source) == 0
        assert person_signal.coverage(db, config, [scan])['unavailable'] == 3


def test_repair_matches_the_active_body_and_declines_duplicate_associations(tmp_path):
    from tests.test_recognition_scale2_projections import setup

    with FaceDatabase(tmp_path / 'db') as state:
        db = state.connection
        config, vector, metadata = setup(db)
        projection = person_signal.contract(config)
        active = body_observations.contract(config)
        for floor, body in ((64, 'original'), (72, 'changed')):
            config.data['sapiensid']['collection']['min_person_pixels'] = floor
            key = body_observations.contract(config)
            metadata['_body']['contract'] = key
            body_observations.save_records(db, config, [(body, metadata, vector, None),
                (None, {'_body_cue': ('s', key, 0)}, None, None)])
        config.data['sapiensid']['collection']['min_person_pixels'] = 64
        assert body_observations.contract(config) == active
        assert body_observations.repair_projections(db, config, 's') == 1
        assert db.execute('SELECT embedding FROM person_evidence').fetchone()[0] == b'body:original'
        assert body_observations.repair_projections(db, config, 's') == 0
        metadata['_body']['contract'] = active
        body_observations.save_records(db, config, [('extra', metadata, vector, None)])
        assert body_observations.repair_projections(db, config, 's') == 1
        assert person_signal.read(db, 'f', projection)['status'] == 'unavailable'
        assert body_observations.repair_projections(db, config, 's') == 0
