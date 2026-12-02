import json

import numpy as np
import pytest

from stash_ai.recognition import inspection_face_visibility as inspector
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.inspection_crops import VttPreviews
from stash_ai.recognition.visibility import CONTRACT_ID, FaceVisibility
from tests.helpers.recognition import FACE
from tests.test_recognition_identity_inspector import vtt_fixture


def ellipse_fixture(tmp_path):
    from dataclasses import replace
    config, *rest = vtt_fixture(tmp_path)
    data = dict(config.data, detection=dict(config.data['detection'],visibility_region='ellipse'))
    return replace(config, data=data), *rest


@pytest.mark.parametrize('roll,visible,unmarked', [
    (0, (60, 80), (100, 80)), (45, (65, 65), (95, 95)),
    (90, (80, 60), (80, 100)), (180, (100, 80), (60, 80)),
])
def test_replay_uses_selected_geometry_and_the_recognition_mask_on_verified_pixels(
        tmp_path, monkeypatch, roll, visible, unmarked):
    import torch
    from stash_ai.recognition.models import checked_detection

    config, reader, client, _, face, backend, _ = ellipse_fixture(tmp_path)
    angle = np.deg2rad(roll)
    c, s = np.cos(angle), np.sin(angle)
    points = (np.array(FACE.landmarks) - 80) @ [[c, s], [-s, c]] + 80
    geometry = checked_detection([*FACE.box, *points.ravel(), FACE.score])
    with FaceDatabase(config.database) as db:
        db.connection.execute('UPDATE observations SET geometry=?,rejected=?,'
                              "quality=json_set(quality,'$.visible_face_fraction',0.23,'$.visibility.contract',?) "
                              'WHERE id=?', (json.dumps(geometry.row), 'face_occluded', CONTRACT_ID, face))
        db.connection.commit()
    before = config.database.read_bytes()

    model = object.__new__(FaceVisibility)
    model.logit_threshold = 0.0
    model.device = 'cpu'
    model.minimum_source_fraction = config.data['detection']['min_face_source_fraction']
    def split(inputs):
        values = torch.ones_like(inputs[:, :1])
        values[..., 128:] = 0  # Threshold is strictly positive.
        return values
    model.model = split
    monkeypatch.setattr(inspector, 'FaceVisibility', lambda *_: model)
    def assets(config, *, keys):
        assert keys == ['faceocc']
        return {'faceocc': None}
    monkeypatch.setattr(inspector, 'ensure_assets', assets)
    previews = VttPreviews(config, client_factory=lambda: client)
    try:
        replay = inspector.replay(previews, face, reader.scan['scope'])
        original = replay.image
        overlay, caption = replay.render(0.0)
        assert model.model is None  # The inspector released its model.
        model.model = split
        expected = model.measure(original, geometry)['visibility']
        assert f"({expected['visible_pixels']:,} visible / {expected['face_pixels']:,} ellipse pixels)" in caption
        assert 'Recorded 0.230 at logit 0' in caption and 'Replay 0.500' in caption and 'Source coverage 100.0%' in caption
        assert original.size == overlay.size == (160, 160)
        assert overlay.getpixel(visible) != original.getpixel(visible)
        assert overlay.getpixel(unmarked) == original.getpixel(unmarked)
        assert overlay.getpixel((5, 5)) == original.getpixel((5, 5))
        # The outline follows the measured face, including oblique rolls;
        # its top is no longer fixed at the old vertical box ellipse.
        assert overlay.getpixel(tuple(int(v) for v in replay.outline[0])) == (255, 215, 0)
        loose, status = replay.render(-0.2)
        assert 'Replay 1.000' in status and loose.getpixel(unmarked) != original.getpixel(unmarked)
        _, status = replay.render(1.)
        assert 'Replay 0.000' in status  # Equal logits stay outside.
        assert config.database.read_bytes() == before and backend.calls == 0
    finally:
        previews.close()


@pytest.mark.parametrize('damage', ['changed_source', 'clipped', 'eyes', 'missing_model'])
def test_replay_explains_unavailable_masks_without_guessing(tmp_path, monkeypatch, damage):
    config, reader, client, media, face, _, _ = ellipse_fixture(tmp_path)
    if damage == 'changed_source':
        key = client.url + 'vtt/1.vtt'
        media.data[key] = media.data[key].replace(b'00:00:00.000', b'00:00:00.100')
    else:
        geometry = list(FACE.row)
        if damage == 'clipped':
            for i in (0, 4, 6, 8, 10, 12):
                geometry[i] -= 80
        if damage == 'eyes':
            geometry[6:8] = geometry[4:6]
        with FaceDatabase(config.database) as db:
            db.connection.execute('UPDATE observations SET geometry=? WHERE id=?', (json.dumps(geometry), face))
            db.connection.commit()

    model = object.__new__(FaceVisibility)
    model.minimum_source_fraction = config.data['detection']['min_face_source_fraction']
    model.model = None
    monkeypatch.setattr(inspector, 'FaceVisibility', lambda *_: model)
    def assets(*args, **kwargs):
        if damage == 'clipped':
            return {'faceocc': None}
        if damage != 'missing_model':
            pytest.fail('invalid source or alignment must be checked before loading FaceOcc')
        raise FileNotFoundError
    monkeypatch.setattr(inspector, 'ensure_assets', assets)
    previews = VttPreviews(config, client_factory=lambda: client)
    try:
        replay = inspector.replay(previews, face, reader.scan['scope'])
        original = replay.image
        overlay, caption = replay.render(0.0)
        if damage == 'changed_source':
            assert original is overlay is None and 'VTT source changed' in caption
        else:
            assert original.size == overlay.size and 'Recorded fraction unavailable' in caption
            expected = {'clipped': 'Insufficient face region coverage', 'eyes': 'distinct eye', 'missing_model': 'weights missing'}
            assert expected[damage] in caption and 'Replay 0.' not in caption
            if damage == 'clipped':
                import re
                fraction = float(re.search(r'Source coverage ([\d.]+)%',caption).group(1))
                assert 45 < fraction < 55
    finally:
        previews.close()


@pytest.mark.parametrize('candidate', ['positive', 'corroborated', 'mismatched'])
def test_mesh_replay_does_not_depend_on_ellipse_or_draw_it_on_failure(tmp_path, monkeypatch, candidate):
    from types import SimpleNamespace
    from stash_ai.recognition.face_contour import mesh_region
    from stash_ai.recognition.visibility import VisibilityGeometryError
    from tests.test_recognition_face_contour import sample
    config, reader, client, _, face, _, _ = vtt_fixture(tmp_path)
    _, points = sample()
    if candidate == 'mismatched':
        points[1, 0] += 24  # The nose belongs to a different position.
    def old_ellipse(*args, **kwargs):
        raise VisibilityGeometryError('Old ellipse is inaccurate.')
    monkeypatch.setattr(inspector, 'fit_face_region', old_ellipse)
    monkeypatch.setattr(inspector, 'ensure_assets', lambda *a, **kw: {})
    model = SimpleNamespace(region_requested='mesh', minimum_source_fraction=.85,
        mesh=SimpleNamespace(region=lambda item: mesh_region(points,5. if candidate == 'positive' else -1.,item)),
        inspect_logits=lambda _: np.ones((256,256),np.float32), close=lambda:None)
    monkeypatch.setattr(inspector, 'FaceVisibility', lambda *_:model)
    previews = VttPreviews(config,client_factory=lambda:client)
    try:
        replay = inspector.replay(previews,face,reader.scan['scope'])
        overlay, caption = replay.render(0.)
        with overlay:
            if candidate != 'mismatched':
                assert 'Region: mesh' in caption and 'contour pixels' in caption
                if candidate == 'corroborated':
                    assert 'Detector confirmed mesh at presence logit -1.00' in caption
                    assert 'isolated crop' in caption
                assert 'ellipse comparison unavailable' in caption
                assert replay.region is None  # Only the explicitly selected comparison is unavailable.
                assert overlay.tobytes() != replay.image.tobytes()
            else:
                assert 'Mesh unavailable; no ellipse measurement substituted' in caption
                assert replay.logits is None and replay.contour is None
                assert 'Rejected mesh (orange), detector anchors (cyan)' in caption
                assert 'presence logit -1.00' in caption
                assert 'five-anchor error' in caption and 'box IoU' in caption
                assert 'Replay 0.' not in caption
                assert overlay.tobytes() != replay.image.tobytes()
        replay.image.close()
    finally:
        previews.close()


@pytest.mark.parametrize('agrees', [True, False])
def test_replay_labels_confirming_contour_and_explains_failed_agreement(tmp_path, monkeypatch, agrees):
    from types import SimpleNamespace
    from stash_ai.recognition.face_contour import expected_anchors, surface_region
    from tests.test_recognition_profile_mesh import reported_mesh
    config, reader, client, _, address, _, _ = vtt_fixture(tmp_path)
    mode = 'mesh_3ddfa_fallback'
    from dataclasses import replace
    config = replace(config, data={**config.data, 'detection': {**config.data['detection'], 'visibility_region':mode}})
    _, mesh, points = reported_mesh(mode, .137, .237, .84, -.38)
    def compare(item, *, candidate):
        anchors = expected_anchors(item)
        span = np.linalg.norm(anchors[:2].mean(axis=0) - anchors[3:].mean(axis=0))
        anchors[:, 0] += (.06 if agrees else .30) * span
        return surface_region(points[200:240, :2], anchors, 0, item, '3ddfa_v2',
                              display_points=anchors, candidate=candidate, standalone=False)
    mesh.profile_model = SimpleNamespace(region=compare)
    model = SimpleNamespace(region_requested=mode, minimum_source_fraction=.85, mesh=mesh,
                            inspect_logits=lambda _: np.ones((256,256),np.float32), close=lambda:None)
    monkeypatch.setattr(inspector, 'ensure_assets', lambda *args, **kwargs: {})
    monkeypatch.setattr(inspector, 'FaceVisibility', lambda *_:model)
    previews = VttPreviews(config,client_factory=lambda:client)
    try:
        replay = inspector.replay(previews,address,reader.scan['scope'])
        overlay, caption = replay.render(0., show_points=True)
        with overlay:
            assert 'contour IoU 1.000' in caption and '3DDFA vs detector' in caption
            if agrees:
                assert 'Confirming 3ddfa_v2 (magenta)' in caption
                assert 'Rejected mesh' not in caption
                assert 'mediapipe_3ddfa_contour_agreement' in caption
            else:
                assert replay.contour is None and replay.logits is None
                assert 'Rejected mesh (orange)' in caption and 'Rejected 3ddfa_v2 (magenta)' in caption
        replay.image.close()
    finally:
        previews.close()
