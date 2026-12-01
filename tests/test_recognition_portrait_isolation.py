"""Final-crop face isolation across portrait sources, ownership and cache reuse."""
import json
import uuid

import pytest

from stash_ai.recognition.database import encoded
from stash_ai.recognition.media import SpriteInput
from stash_ai.recognition.portrait_isolation import measure
from tests.test_recognition_paired_portraits import paired, SMALL_FACE
from tests.test_recognition_portrait_precedence import evidence, choose, add_body


def bystander(db, target_id, box):
    row = dict(db.execute('SELECT * FROM observations WHERE id=?', (target_id,)).fetchone())
    row.update(id=str(uuid.uuid4()), geometry=encoded([*box, *SMALL_FACE.row[4:]]),
               rejected='face_too_small', embedding=None, crop=None)
    db.execute('INSERT INTO observations VALUES (' + ','.join('?' for _ in row) + ')', tuple(row.values()))
    db.commit()
    return row['id']


def test_visible_fraction_of_each_extra_face():
    boxes = [(110, 0, 20, 20), (100, 15, 5, 15), (90, 50, 20, 20), (10, 10, 8, 8)]
    result = measure((0, 0, 100, 100), boxes)
    assert result['other_faces_in_crop'] == 2
    assert result['face_isolation'] == pytest.approx(1 / (1 + .5 + 1))


@pytest.mark.parametrize('kind', ['face', 'face+pose'])
def test_foreign_geometry_invalidates_ranking_and_weight_zero_restores_winner(evidence, kind):
    state, config, _, _, ids = evidence
    policy = config.data['portraits']
    if kind == 'face+pose':
        paired(evidence, index=1)
        paired(evidence, index=2)
    else:
        policy['kind'] = 'face'
        state.connection.execute('UPDATE observations SET geometry=?', (encoded(SMALL_FACE.row),))
    for name in policy['weights']:
        policy['weights'][name] = 0
    policy['weights'].update(resolution=1, face_isolation=5)
    assert json.loads(choose(evidence)['metadata'])['observation'] == ids[1]

    # Inside the person crop, outside the padded face crop.
    stranger = bystander(state.connection, ids[1], (92, 75, 12, 12))
    winner = json.loads(choose(evidence)['metadata'])
    assert winner['observation'] == (ids[2] if kind == 'face+pose' else ids[1])
    state.connection.execute('UPDATE observations SET geometry=? WHERE id=?',
                             (encoded([55, 18, 12, 12, *SMALL_FACE.row[4:]]), stranger))
    state.connection.commit()
    winner = json.loads(choose(evidence)['metadata'])
    assert winner['observation'] == ids[2]
    assert winner['quality']['face_isolation'] == 1
    assert winner['quality']['other_faces_in_crop'] == 0
    policy['weights']['face_isolation'] = 0
    assert json.loads(choose(evidence)['metadata'])['observation'] == ids[1]


def test_pose_excludes_own_face_and_counts_unassigned_face(evidence):
    state, config, _, _, ids = evidence
    body = add_body(evidence)
    config.data['portraits']['kind'] = 'person'
    db = state.connection
    db.execute('UPDATE body_observations SET face=? WHERE id=?', (ids[0], body))
    db.commit()
    assert json.loads(choose(evidence)['metadata'])['quality']['other_faces_in_crop'] == 0
    bystander(db, ids[0], (25, 30, 20, 20))
    quality = json.loads(choose(evidence)['metadata'])['quality']
    assert (quality['other_faces_in_crop'], quality['face_isolation']) == (1, .5)
    db.execute('UPDATE body_observations SET face=NULL WHERE id=?', (body,))
    db.commit()
    assert json.loads(choose(evidence)['metadata'])['quality']['other_faces_in_crop'] == 1


def test_retained_fallback_reranks_using_its_narrower_bounds(tmp_path, monkeypatch):
    from tests.test_recognition_vtt_portraits import setup, FACE
    from tests.test_recognition_run import run
    from stash_ai.recognition.database import FaceDatabase
    from stash_ai.recognition.body_portraits import choose_kind
    from tests.helpers.recognition import Visibility
    from tests.test_recognition_portrait_precedence import forbidden

    config, client, services, _ = setup(tmp_path, monkeypatch, enabled=False, margin=.8)
    assert run(config, services, '1') == 0

    class NoSource(SpriteInput):
        def thumbnail(self, index):
            raise OSError('source unavailable')

    with FaceDatabase(config.database) as state:
        db = state.connection
        person = db.execute('SELECT id,scope,performer FROM people').fetchone()
        scan = db.execute('SELECT id FROM scans').fetchone()[0]
        ids = [row[0] for row in db.execute('SELECT id FROM observations ORDER BY cue')]
        # Live margin includes this face. The retained face crop around FACE does not.
        bystander(db, ids[0], (FACE.box[0] - 50, FACE.box[1], 12, 12))
        target = dict(person=person['id'], performer=person['performer'], scans=[dict(scan=scan, scene='1')])

        def pick(source):
            return json.loads(choose_kind(state, client, config, person['scope'], target, {}, forbidden,
                                          forbidden, source, visibility=Visibility(), expression=object())['metadata'])

        metadata = pick(NoSource)
        assert metadata['observation'] == ids[0]
        assert metadata['source_type'] == 'recognition_crop' and metadata['quality']['face_isolation'] == 1
        metadata = pick(SpriteInput)
        assert metadata['source_type'] == 'vtt' and metadata['observation'] == ids[1]


def test_video_uses_detections_on_decoded_frame(tmp_path, monkeypatch):
    from tests.test_recognition_metadata import setup, Decoder, run
    from tests.helpers.recognition import Backend, FACE
    from stash_ai.recognition.database import FaceDatabase
    from stash_ai.recognition.models import checked_detection

    config, client, services = setup(tmp_path, monkeypatch)

    class FrameDecoder(Decoder):
        def frame(self, seconds):
            image, timing = super().frame(seconds)
            image.info['crowded'] = seconds == 0
            return image, timing

    class Faces(Backend):
        def detect(self, image):
            if image.info.get('crowded'):
                return [FACE, checked_detection([12, 15, 8, 8, *FACE.row[4:]])]
            return [FACE]

    services.backend = lambda *args: Faces()
    services.decoder = FrameDecoder
    assert run(config, services, '1') == 0
    with FaceDatabase(config.database) as state:
        candidates = [json.loads(row[0]) for row in state.connection.execute('SELECT metadata FROM portraits')]
        by_time = {row['requested_seconds']: row['quality']['other_faces_in_crop'] for row in candidates}
        assert by_time.pop(0.) == 1 and set(by_time.values()) == {0}
        winner = json.loads(state.connection.execute("SELECT metadata FROM portraits WHERE status='published'").fetchone()[0])
        assert winner['requested_seconds'] > 0


def test_pose_weight_trades_off_with_body_overlap_and_updates_published_choice(evidence):
    from tests.helpers.recognition import Visibility
    from tests.test_recognition_portrait_precedence import forbidden
    from stash_ai.recognition.portraits import fill_portrait

    state, config, client, target, ids = evidence
    first = add_body(evidence)
    db = state.connection
    config.data['portraits']['kind'] = 'person'
    second = str(uuid.uuid4())
    body = dict(db.execute('SELECT * FROM body_observations WHERE id=?', (first,)).fetchone())
    body.update(id=second, cue=1, seconds=1., face=ids[1])
    q = json.loads(body['quality'])
    q['quality']['overlap'] = .2
    body['quality'] = encoded(q)
    db.execute('INSERT INTO body_observations VALUES (' + ','.join('?' for _ in body) + ')', tuple(body.values()))
    db.execute('INSERT INTO body_members SELECT ?,person,role,status,policy,proof FROM body_members WHERE observation=?',
               (second, first))
    db.commit()

    def refresh():
        fill_portrait(state, client, None, config, 'scope', target, {}, forbidden, forbidden,
                      visibility=Visibility(), expression=object())
        payload = json.loads(db.execute("SELECT payload FROM publications WHERE kind='image'").fetchone()[0])
        return json.loads(db.execute('SELECT metadata FROM portraits WHERE id=?', (payload['portrait'],)).fetchone()[0])

    # The second pose needs distinct pixels to exercise publication of an actual replacement.
    from io import BytesIO
    from PIL import Image
    with Image.new('RGB', (120, 240), 'white') as image:
        stream = BytesIO()
        image.save(stream, 'PNG')
    db.execute('UPDATE body_observations SET crop=? WHERE id=?', (stream.getvalue(), second))
    db.commit()
    assert refresh()['observation'] == first
    bystander(db, ids[0], (20, 20, 30, 30))
    assert refresh()['observation'] == second
    config.data['portraits']['weights']['face_isolation'] = .1
    assert refresh()['observation'] == first
