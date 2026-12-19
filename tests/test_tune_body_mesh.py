"""Actual CPU rendering and A/B panel navigation, independent of weights and CUDA."""
from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import detection_phases as phases, rf_contact_mesh as mesh
from stash_ai.recognition.detection_body_mesh import pack, MAX_TRIANGLES
from tests.test_recognition_detection_tuner import root
from tests.test_rf_mesh_prompts import pipeline
from tests.test_rf_negative_mask import FACES, WIDE
from stash_ai.recognition.prompt_recovery import face_inputs


def surface(image):
    points = np.array([[8, 8], [48, 8], [48, 48], [8, 48]], np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    frames = [points, points+[64, 0]]
    boxes = [(2, 2, 54, 54), (66, 2, 118, 54)]
    result = mesh.surfaces(image, boxes, frames, faces, 'ANNY')
    points[:] = 0
    return result


def test_mesh_overlay_shows_real_edges_and_does_not_replace_pose_slots():
    with Image.new('RGB', (120, 60)) as im, phases.capture(im) as h:
        h.save('Pose', (phases.Person('P0', (0, 0, *im.size)),))
        people = h.people
        out = surface(im)
        assert h.people is people
        assert h.phases[-1].title == 'Body mesh | ANNY'
        assert all(p.mesh and type(p.mesh[0]) is bytes for p in h.phases[-1].people)
        assert out[0][26, 26] and out[1][26, 90]
        for plane in out:
            plane.fill(False)
        with h.render(im, -1) as rendered:
            # Interior diagonal between the triangles, away from the contour and label.
            assert rendered.getpixel((34, 34))[2] > rendered.getpixel((34, 25))[2]+50
            assert rendered.getpixel((98, 34))[0] > rendered.getpixel((98, 25))[0]+50
            assert rendered.getpixel((62, 33)) == (0, 0, 0)
        assert not im.getbbox()


def test_projection_and_snapshot_align_on_large_sources():
    body = dict(pred_vertices=[[-1, -1, 0], [1, -1, 0], [0, 1, 0]],
                pred_cam_t=[0, 0, 2], focal_length=200)
    faces = [[0, 1, 2]]
    with Image.new('RGB', (1200, 500)) as im, phases.capture(im) as h:
        xy = mesh._coordinates(body, faces, im.size)
        planes = mesh.surfaces(im, [(405, 20, 795, 400)], [xy], faces, 'SAM 3D Body')
        assert planes[0].shape[1] == 512
        np.testing.assert_array_equal(planes[0], mesh.project(body, faces, im.size))
        with h.render(im, -1) as rendered:
            assert rendered.getpixel((600, 150))[2] > 100
            assert rendered.getpixel((80, 150)) == (0, 0, 0)


def test_no_hidden_capture_and_memory_limits(monkeypatch):
    from stash_ai.recognition import detection_body_mesh
    def forbidden(*args):
        raise AssertionError('unexpected preview allocation')
    monkeypatch.setattr(detection_body_mesh, 'pack', forbidden)
    with Image.new('RGB', (120, 60)) as im:
        surface(im)
        with phases.capture(im, samples_only=True) as h:
            surface(im)
            assert len(h.phases) == 1
        with phases.capture(im) as h:
            h.omitted = 1
            surface(im)
            assert h.omitted == 2


def test_dense_geometry_is_bounded():
    points = np.random.default_rng(42).uniform(0, 4096, (30000, 2))
    triangles = np.arange(len(points)).reshape(-1, 3)
    data, _, _ = pack(points, triangles, np.ones((512, 512), bool), (4096, 4096))
    assert 0 < len(data) <= MAX_TRIANGLES*6*4


def test_mesh_control_targets_each_visible_history_and_clears_on_navigation(root):
    from stash_ai.recognition.tune_phases import PhaseNavigation
    seen = []
    viewer = SimpleNamespace(show=lambda name, im, caption, **kwargs: seen.append((name, caption, im)))
    nav = PhaseNavigation(root, viewer)
    nav.pack()
    with Image.new('RGB', (120, 60)) as im:
        with phases.capture(im) as history:
            surface(im)
        result = phases.DetectionResult(im, dict(faces=[], people=[]), history)
        nav.compare(True)
        nav.set_result('A', result, im)
        nav.set_result('B', (im, result[1]), im)
        root.update()
        a, b = nav.bars.values()
        assert a.mesh.instate(['!disabled']) and b.mesh.instate(['disabled'])
        a.mesh.invoke()
        assert seen[-1][0] == 'A' and 'Body mesh' in seen[-1][1]
        assert seen[-1][2].getpixel((34, 34))[2] > 100
        a.final.invoke()
        assert 'Final result' in seen[-1][1]
        nav.set_result('B', result, im)
        assert a.names == ('A', 'B') and not b.winfo_ismapped()
        a.mesh.invoke()
        assert [row[0] for row in seen[-2:]] == ['A', 'B']
        assert all('Body mesh' in row[1] for row in seen[-2:])
        nav.clear('A')
        assert a.mesh.instate(['disabled']) and b.mesh.instate(['!disabled'])
        nav.destroy()


def test_candidate_phase_includes_positive_and_negative_prompts():
    w, _ = pipeline()
    with Image.new('RGB', (160, 100)) as im, face_inputs([(im, FACES)]), phases.capture(im) as history:
        row, = w.predict(im, [WIDE])[3]
        p, = [p for p in history.phases if 'Mesh candidate' in p.title]
        assert p.people[0].positive and p.people[0].negative and p.people[0].mask
        assert 'applied' in p.title and row['rf_negative']['source'] == 'mesh'
