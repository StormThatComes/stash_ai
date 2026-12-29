"""Recovered faces require the same durable cue context as regular detections."""
import json

from PIL import Image
import pytest

from stash_ai.recognition import contact_face_review, rotated_faces
from stash_ai.recognition.database import FaceDatabase, encoded
from tests.test_recognition_contact_faces import Backend, CUE, LEFT, configuration, face, pose, run, setup_scene


def test_interrupted_contact_revocation_rolls_back_both_links_and_projections(tmp_path, monkeypatch):
    cfg = configuration(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        faces = [face(66), face(79)]
        scan, bodies = setup_scene(db, cfg, faces, ['1', '0'])
        with db:
            db.executemany('UPDATE body_observations SET geometry=? WHERE id=?',
                           [(encoded(pose(f)), body) for f, body in zip(faces, bodies)])
            contact_face_review.repair_projections(db, cfg, scan)

        def rows():
            return (list(db.execute('SELECT id,face,rejected,quality FROM body_observations ORDER BY id')),
                    list(db.execute('SELECT * FROM person_evidence ORDER BY observation')))

        before = rows()
        assert len(before[1]) == 2

        def interrupted(*args, **kwargs):
            raise KeyboardInterrupt('projection interrupted')

        with monkeypatch.context() as patch:
            patch.setattr(contact_face_review, 'repair_projections', interrupted)
            with pytest.raises(KeyboardInterrupt, match='projection interrupted'):
                run(db, scan, cfg, Backend())
        assert not db.in_transaction
        assert rows() == before
        run(db, scan, cfg, Backend())
        assert [tuple(row[1:3]) for row in rows()[0]] == [(None, 'contact_head_owner_conflict')] * 2
        assert [row['status'] for row in rows()[1]] == ['unavailable', 'unavailable']
        assert not db.execute('PRAGMA foreign_key_check').fetchall()


@pytest.mark.parametrize('replace', [False, True])
def test_recovered_faces_keep_original_vtt_position_and_transition(tmp_path, replace):
    cfg = configuration(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        scan, bodies = setup_scene(db, cfg, [LEFT.without_landmarks()] if replace else [], [None, None], strict=replace)
        context = dict(source_cue=27, source_seconds=0., source_gap=True, transition_verified=False, view_shot=0)
        if replace:
            db.execute("UPDATE observations SET quality=? WHERE id='0'", (encoded(context),))
        else:
            db.execute('UPDATE body_observations SET quality=? WHERE id=?',
                       (encoded(dict(quality=dict(view_shot=0, transition_verified=False))), bodies[0]))
        with db, Image.new('RGB', CUE.rect[2:]) as image:
            if not replace:
                image.info['_vtt_origin'] = (27, 0., True)
            assert rotated_faces.store_recovered(
                db, scan, 0, CUE, image, cfg, Backend(), None, LEFT, {'id': bodies[0]},
                contract_key='test', provenance={'contact_head_source': bodies[0]}, original='0' if replace else None)
        stored = json.loads(db.execute('SELECT quality FROM observations').fetchone()[0])
        assert {k: stored.get(k) for k in context} == context


def test_cached_recovered_measurement_restores_context_without_a_second_inference(tmp_path):
    from stash_ai.recognition import dependencies
    from stash_ai.recognition.media import SpriteInput
    from stash_ai.recognition.scanning import scan_scene
    from tests.helpers.recognition import Backend as Scanner, MediaClient

    cfg, client = configuration(tmp_path), MediaClient()
    cfg.data['models']['detector'] = 'retinaface_r50'
    with FaceDatabase(cfg.database) as state, SpriteInput(client, client.scene, cfg) as source:
        db = state.connection
        scan, _ = scan_scene(state, 'scope', client.scene, cfg, 'ns', source, Scanner)
        key = 'verified-scan-geometry:' + scan
        with db:
            db.execute("UPDATE observations SET quality=json_set(json_remove(quality,'$.source_cue',"
                       "'$.source_gap','$.source_seconds','$.transition_verified'),'$.rotated_head_source','old') WHERE cue=1")
            policy = db.execute('SELECT policy_sha FROM scans').fetchone()[0]
            legacy = encoded([4, source.fingerprint, policy, dependencies.version(db, 'raw-observations', scan)])
            db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)', (key, legacy))

        def cached():
            return scan_scene(state, 'scope', client.scene, cfg, 'ns', source, lambda: pytest.fail('unexpected inference'))

        assert cached() == (scan, True)
        row = json.loads(db.execute('SELECT quality FROM observations WHERE cue=1').fetchone()[0])
        assert row['source_cue'] == 1 and row['source_seconds'] == 1.
        assert row['source_gap'] is False and row['transition_verified'] is True
        clock = dependencies.version(db, 'raw-observations', scan)
        assert cached() == (scan, True)
        assert dependencies.version(db, 'raw-observations', scan) == clock
