"""Sparse face-edge diagnostics through the encoder and inspector entry points."""
import base64
import json
from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from benchmarks.benchmark_split_sharpness import samples
from stash_ai.recognition.face_edge_retry import measure
from stash_ai.recognition.model_input_quality import faces
from stash_ai.recognition.sharpness_details import describe, summary
from stash_ai.recognition.sharpness_gates import floors


def head(name, index):
    return next((gray.astype(np.float32), mask) for key, _, gray, mask in samples({name})
                if key == f'{name}-{index}-face')


def encoder_input(gray):
    y, x = np.indices(gray.shape, dtype=np.float32)
    return gray, np.ones_like(gray, bool), x, y


def test_recovered_obscured_face_has_exact_edge_map_and_uses_legacy_floor():
    gray, mask = head('spiral-entry', 1)
    mask[62:] = False
    record, = faces([encoder_input(gray)], mask[None])
    assert record['sharpness_split_reason'] == 'insufficient_edge_support'
    retry = record['face_edge_retry']
    assert retry['reason'] == 'estimated'
    assert retry['focus_sharpness'] is not None and retry['motion_sharpness'] is not None
    assert floors(record, {'sharpness_mode': 'split', 'min_sharpness': 8.}) == [('min_sharpness', 'sharpness', 8.)]
    with Image.open(BytesIO(base64.b64decode(retry['preview_png']))) as image:
        pixels = np.asarray(image)
        assert image.size == (112, 112) and pixels[~mask].max() == 0
        assert [(pixels == index).sum() for index in range(2, 6)] == retry['edge_counts']
    gray[~mask] = np.random.default_rng(42).integers(0, 256, (~mask).sum())
    assert measure(gray, mask) == retry
    text = '\n'.join(describe(summary(json.loads(json.dumps(record, allow_nan=False)))))
    assert 'Directional mask retry at 112×112 (eligible for split_with_retry) · estimated' in text


def test_mixed_batch_retries_only_insufficient_faces_on_cpu_and_torch():
    import torch

    first, first_mask = head('floor-trio', 0)
    second, second_mask = head('attitude', 1)
    inputs = [encoder_input(gray) for gray in (first, second)]
    masks = np.stack((first_mask, second_mask))
    cpu = faces(inputs, masks)
    device = faces(inputs, torch.from_numpy(masks), xp=torch)
    assert cpu[1]['sharpness_split_reason'] == 'estimated'
    assert cpu[1]['face_edge_retry'] is device[1]['face_edge_retry'] is None
    retry = cpu[0]['face_edge_retry']
    assert retry == device[0]['face_edge_retry']
    partial = retry['three_directions']
    assert partial['angles'] == [90, 45, 135] and partial['tiles'] >= 2
    assert partial['motion_range'][0] < 60 < partial['motion_range'][1]
    assert retry['motion_sharpness'] is None and cpu[0]['motion_sharpness'] is None


@pytest.mark.parametrize('gray', [np.full((112,112), 100.), np.indices((112,112))[1]//8%2*200,
                                 np.random.default_rng(3).normal(100, 4, (112,112))])
def test_ambiguous_faces_keep_both_retry_scores_unavailable(gray):
    gray = gray.astype(np.float32)
    mask = np.ones_like(gray, bool)
    mask[30:66, 40:70] = False
    quality = measure(gray, mask)
    assert quality['focus_sharpness'] is quality['motion_sharpness'] is None
    assert 'three_directions' not in quality


def test_exact_support_excludes_mask_holes_padding_and_nonfinite_pixels():
    gray, mask = head('attitude', 1)
    mask[:24] = False
    mask[26:68, 41:45] = False
    gray[~mask] = np.nan
    gray[78, 64] = np.inf
    expected = measure(gray, mask)
    finite_mask = mask & np.isfinite(gray)
    gray[~finite_mask] = 200
    assert measure(gray, finite_mask) == expected


def test_inspector_displays_recorded_edge_map_without_inference():
    import os
    from types import SimpleNamespace
    tk = pytest.importorskip('tkinter')
    from stash_ai.recognition.inspection_diagnostic_window import DiagnosticWindow
    try:
        root = tk.Tk()
    except tk.TclError:
        if os.environ.get('STASH_AI_DESKTOP_TEST'):
            raise
        pytest.skip('No graphical display')
    try:
        gray, mask = head('floor-trio', 0)
        encoded = measure(gray, mask)['preview_png']
        window = SimpleNamespace(window=root)
        panel = tk.Text(root)
        panel.insert('1.0', 'Sharpness gates by stage')
        DiagnosticWindow.show_edge_preview(window, panel, encoded)
        assert panel.get('1.0', '1.end') == 'Sharpness gates by stage'
        assert window.edge_image.width() == 224
        assert len(panel.image_names()) == 1
        assert all(f'{angle}°' in panel.get('1.0', 'end') for angle in (0, 90, 45, 135))
        DiagnosticWindow.show_edge_preview(window, panel, 'damaged')
        assert 'Edge map unavailable' in panel.get('1.0', 'end')
    finally:
        root.destroy()


def test_thin_mask_boundary_cannot_become_a_counted_edge():
    mask = np.zeros((112, 112), bool)
    mask[40:49, 12:100] = True
    pixels = np.where(mask, 224., 0.).astype(np.float32)
    record, = faces([encoder_input(pixels)], mask[None])
    assert record['sharpness_split_reason'] == 'no_foreground_interior'
    retry = record['face_edge_retry']
    assert retry['edge_counts'] == [0, 0, 0, 0]
    assert retry['reason'] == 'insufficient_edge_support'
    assert retry['motion_sharpness'] is None
