"""Profile visibility recovery must stay attached to one detected face."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from stash_ai.recognition.face_contour import Mesh, mesh_region
from stash_ai.recognition.models import checked_detection, with_mesh_context
from stash_ai.recognition.visibility import prepare_measurement, VisibilityGeometryError


@pytest.mark.parametrize('case', ['close', 'swapped', 'eye_only_swap', 'nose', 'all_offset', 'wrong_box',
                                 'crowded', 'clipped', 'source'])
def test_negative_presence_requires_independent_five_point_and_box_confirmation(case):
    from stash_ai.recognition.face_contour import resolve
    from tests.test_recognition_face_contour import sample
    item, points = sample()
    item.face = replace(item.face, mesh_isolated=case != 'crowded')
    if case in ('swapped', 'eye_only_swap'):
        points[[33,133,362,263]] = points[[362,263,33,133]]
        if case == 'swapped':
            points[[61,291]] = points[[291,61]]
    elif case == 'nose':
        points[1, 0] += 14  # Four exact anchors cannot excuse the wrong nose.
    elif case == 'all_offset':
        points[:, 0] += 7  # All five inside the worst-point limit, mean above its limit.
    elif case == 'wrong_box':
        item.face = checked_detection([0,0,180,180,*item.face.row[4:]], mesh_isolated=True)
    elif case == 'clipped':
        points[205, 0] = 0
    elif case == 'source':
        item.source_size = (45,45)

    mesh = SimpleNamespace(region=lambda sample: mesh_region(points, -8., sample))
    owner = SimpleNamespace(mesh=mesh, region_requested='mesh', minimum_source_fraction=.85)
    if case in ('close', 'swapped'):
        region = resolve(owner, item)
        assert region.record()['mesh_presence_fit']['logit'] == -8.
        assert region.association == 'five_anchor_presence_recovery'
        assert region.total == mesh_region(points, 1., item).total
    else:
        with pytest.raises(VisibilityGeometryError) as caught:
            resolve(owner, item)
        if case == 'source':
            assert 'coverage' in str(caught.value)
        elif case == 'clipped':
            assert 'crop' in str(caught.value)
        else:
            assert caught.value.diagnostics['mesh_presence_fit']['isolated'] == (case != 'crowded')


@pytest.mark.parametrize('mirror', [False, True])
def test_one_visible_side_requires_a_matching_nose_box_and_exclusive_crop(mirror):
    anchors = np.array([[135,98], [144,99], [169,125], [132,151], [141,151]], dtype=float)
    points = np.zeros((478, 3))
    angle = np.linspace(0, 2*np.pi, 468, endpoint=False)
    points[:468, :2] = np.column_stack((128+59*np.cos(angle), 127+80*np.sin(angle)))
    for i, ids in enumerate(((33,133), (362,263), (1,), (61,), (291,))):
        points[list(ids), :2] = anchors[i]
    points[[33,133], 2] = -20
    # Both far-side detector anchors are wrong, while the near-side pair is exact.
    anchors[[1,4], 1] += 33
    if mirror:
        points[:, 0] = 256-points[:, 0]
        anchors[:, 0] = 256-anchors[:, 0]
    face = checked_detection([68, 46, 120, 162, *(anchors-.5).ravel(), .99], mesh_isolated=True)
    item = SimpleNamespace(affine=(1,0,0,0,1,0), source_size=(256,256), face=face)
    assert mesh_region(points, 4., item).association == 'visible_profile_side'
    for wrong in [replace(face, mesh_isolated=False),
                  checked_detection([0,0,250,250,*face.row[4:]], mesh_isolated=True)]:
        item.face = wrong
        with pytest.raises(VisibilityGeometryError, match='disagrees'):
            mesh_region(points, 4., item)
    item.face = face
    points[1, 1] += 40
    with pytest.raises(VisibilityGeometryError, match='disagrees'):
        mesh_region(points, 4., item)


def test_coincident_eyes_require_nose_support_and_profiles_require_known_ownership():
    face = checked_detection([40,40,90,120, 88,78,88,78,114,97,88,131,92,131,.99])
    with Image.new('RGB',(480,480)) as im:
        isolated, = with_mesh_context([face])
        assert prepare_measurement(im, isolated, 0, region_mode='mesh_3ddfa_fallback').profile_input is not None
        peer = checked_detection([112,65,56,89,*face.row[4:]])
        for ambiguous in with_mesh_context([face, peer]):
            assert not ambiguous.mesh_isolated
            assert not hasattr(prepare_measurement(im, ambiguous, 0, region_mode='mesh_3ddfa_fallback'), 'profile_input')
        assert not hasattr(prepare_measurement(im, face, 0, region_mode='mesh_3ddfa_fallback'), 'profile_input')
        invalid = list(face.row)
        invalid[9] = 20  # Nose above the coincident eyes.
        with pytest.raises(VisibilityGeometryError, match='supported profile axis'):
            prepare_measurement(im, checked_detection(invalid), 0, region_mode='mesh')


def test_failed_fallback_preserves_both_reasons():
    class Session:
        def run(self, *args):
            return np.full((1,1,1,1434), 128.), np.full((1,1,1,1), -5.)
    def reject(item):
        raise VisibilityGeometryError('3DDFA did not confirm a large-yaw profile.')
    owner = object.__new__(Mesh)
    owner.session = Session()
    owner.profile_model = SimpleNamespace(region=reject)
    face = checked_detection([40,40,90,120, 88,78,92,78,114,97,88,131,92,131,.99], mesh_isolated=True)
    with Image.new('RGB',(240,240)) as im:
        item = prepare_measurement(im, face, 0, region_mode='mesh_3ddfa_fallback')
    with pytest.raises(VisibilityGeometryError, match='3DDFA') as caught:
        owner.region(item)
    assert caught.value.diagnostics['mesh_primary_error'] == 'Mesh did not confirm face presence.'
    assert caught.value.diagnostics['mesh_presence_logit'] == -5.


def test_profile_mode_selects_both_pinned_assets_and_invalidates_cached_mesh(tmp_path):
    from stash_ai.recognition.config import load
    from stash_ai.recognition.models import asset_selection, PROFILE_ASSETS
    from stash_ai.recognition.scanning import scan_identity
    from stash_ai.recognition.visibility import cached, CONTRACT_ID
    path = tmp_path / 'profile.yml'
    path.write_text('version: 2\nface:\n  quality:\n    visibility_region: mesh_3ddfa_fallback\n    min_visible_face_fraction: 0.1\n')
    cfg = load(path)
    for selected in asset_selection(cfg):
        assert set(PROFILE_ASSETS) <= set(selected)
    plain = replace(cfg, data={**cfg.data, 'detection': {**cfg.data['detection'], 'visibility_region':'mesh'}})
    assert set(PROFILE_ASSETS).isdisjoint(asset_selection(plain)[0])
    assert scan_identity(cfg, 'ns') != scan_identity(plain, 'ns')
    quality = dict(visible_face_fraction=.8, visibility=dict(contract=CONTRACT_ID, region_requested='mesh'))
    assert not cached(quality, region='mesh_3ddfa_fallback')
