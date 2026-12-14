"""Learned face/body blur admission, retained probabilities and offline inspection."""
from copy import deepcopy
from dataclasses import replace
import json
import sqlite3
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import kim_blur, kim_policy, kim_preview
from stash_ai.recognition.admission_report import kim_checks, sharpness_checks
from stash_ai.recognition.sharpness_details import comparison, kim_lines
from tests.helpers.recognition import Backend, FACE, MediaClient, Visibility


def record(**values):
    return dict(method=kim_policy.METHOD, status='measured', sharp=.5, motion=.375, defocus=.125, blur=.5) | values


class FixedEstimator:
    def __init__(self):
        self.calls = []

    def measure(self, rgb, mask, region):
        self.calls.append((rgb.copy(), None if mask is None else mask.copy(), region))
        return dict(record(), region=region, preview={'size': [1, 1], 'data': 'fake'})


class MaskedVisibility(Visibility):
    """FaceOcc support with only the measurements supplied by this test."""
    def __init__(self, **measurements):
        super().__init__()
        self.measurements = measurements

    def measure(self, image, face):
        from stash_ai.recognition.sharpness_preview import pack_mask
        preview = dict(matrix=[[1, 0, -16], [0, 1, -16]], support=pack_mask(np.ones((112, 112), bool)))
        return dict(super().measure(image, face), sharpness_method='faceocc_mask',
                    sharpness_preview=preview, **self.measurements)


@pytest.mark.parametrize('key,channel', kim_policy.CAPS.items())
def test_upper_bounds_match_inspect_for_exact_missing_and_stale_scores(key, channel):
    r = record()
    for maximum, sample, status in (
            (0., None, 'disabled'), (0., r, 'disabled'), (r[channel], r, 'pass'),
            (r[channel] - 1e-10, r, 'fail'), (.9, dict(r, method='older'), 'fail'),
            (.9, {}, 'fail'), (.9, record(**{channel: float('nan')}), 'fail')):
        settings = {key: maximum}
        assert bool(kim_policy.failure(sample, settings)) == (status == 'fail')
        row, = kim_checks({'kim_blur': sample}, settings, 'detection.')
        assert row['status'] == status and row['operator'] == '<='
        assert comparison(row)
    assert 'No Kim measurement' in kim_lines({})[0]


def test_checkpoint_policy_and_yaml_migration(tmp_path):
    from stash_ai.recognition import body_observations, person_signal
    from stash_ai.recognition.config import load, plain
    from stash_ai.recognition.scanning import scan_identity
    yaml = tmp_path / 'recognition.yml'
    yaml.write_text('version: 2\n')
    config = load(yaml)
    data = plain(config.data)
    for group in (data['detection'], data['sapiensid']['collection']):
        assert all(group[key] == default for key, default in kim_policy.DEFAULTS.items())
    historical = deepcopy(data)
    disabled = deepcopy(data)
    for group in (historical['detection'], historical['sapiensid']['collection']):
        for key in kim_policy.DEFAULTS:
            group.pop(key)
    for group in (disabled['detection'], disabled['sapiensid']['collection']):
        group['measure_kim_blur'] = False
    current, old, off = (replace(config, data=v) for v in (data, historical, disabled))
    assert scan_identity(old, 'ns') == scan_identity(off, 'ns') != scan_identity(current, 'ns')
    assert body_observations.contract(old) == body_observations.contract(off)
    assert body_observations.contract(old) == body_observations.contract(current, legacy_kim=True)
    assert person_signal.contract(old) == person_signal.contract(off) != person_signal.contract(current)
    compatible = body_observations.compatible_contracts(current)
    assert body_observations.contract(old) in compatible[1:]
    for version in (dict(previous_kim_admission=True), dict(kim_admission='required-kim-v1')):
        previous = body_observations.contract(current, **version)
        assert previous != body_observations.contract(current)
        assert previous in compatible[1:]
        assert person_signal.contract(current, **version) != person_signal.contract(current)
    original = person_signal.contract(current)
    data['sapiensid']['collection']['min_sharpness'] += 1
    assert person_signal.contract(current) != original
    before = body_observations.contract(current)
    data['sapiensid']['collection']['max_kim_motion'] = .3
    assert body_observations.contract(current) != before
    for invalid in ('1.01', '-0.1', '.nan', 'true'):
        yaml.write_text(f'version: 2\nbody:\n  collection:\n    max_kim_defocus: {invalid}\n')
        with pytest.raises(ValueError, match='max_kim_defocus'):
            load(yaml)
    yaml.write_text('version: 2\nface:\n  quality:\n    measure_kim_blur: false\n    max_kim_motion: 0.4\n')
    with pytest.raises(ValueError, match='measure_kim_blur'):
        load(yaml)


@pytest.mark.parametrize('sample', [None, {}, record(status='empty_region'), record(method='stale'),
                                    record(motion=None), record(defocus=float('nan')), record(blur=True),
                                    record(sharp=1.1)])
def test_kim_requires_complete_measurement_even_without_caps(sample):
    settings = kim_policy.DEFAULTS
    assert kim_policy.failure(sample, settings) == 'kim_blur_unavailable'
    assert kim_policy.failure(sample, dict(settings, measure_kim_blur=False)) is None
    required, *caps = kim_checks({'kim_blur': sample}, settings, 'detection.')
    assert required['status'] == 'fail' and 'unavailable' in comparison(required)
    assert all(row['status'] == 'disabled' for row in caps)


@pytest.mark.parametrize('mode,extra,reason', [
    ('legacy', {}, None),
    ('legacy', dict(sharpness=0, sharpness_pixels=0), None),
    ('legacy', dict(sharpness=0, sharpness_method='unavailable'), None),
    ('legacy', dict(sharpness=0, sharpness_pixels=150), 'sharpness'),
    ('legacy', dict(sharpness=10), None),
    ('split', dict(sharpness=9), 'sharpness'),
    ('split', dict(sharpness_confidence=0), None),
    ('split', dict(sharpness_confidence=.8, focus_sharpness=15, motion_sharpness=9), 'motion_sharpness'),
    ('split_with_retry', dict(sharpness=0, sharpness_pixels=0), None),
    ('detail', dict(sharpness=0), None),
    ('detail', dict(texture_sharpness=0, texture_sharpness_regions=1), None),
    ('detail', dict(texture_sharpness=9, texture_sharpness_regions=2), 'texture_sharpness'),
    ('detail', dict(regional_sharpness=9, regional_sharpness_regions=2), 'regional_sharpness'),
    ('detail', dict(face_profile=True, regional_sharpness=9, regional_sharpness_regions=2), None),
    ('detail', dict(directional_sharpness=0, directional_sharpness_tiles=2, directional_sharpness_angle=0), None),
    ('detail', dict(directional_sharpness=0., directional_sharpness_tiles=2, directional_sharpness_angle=90,
                    texture_sharpness=0., texture_sharpness_regions=2), 'texture_sharpness'),
    ('detail', dict(directional_sharpness=.0001, directional_sharpness_tiles=2, directional_sharpness_angle=0),
     'directional_sharpness'),
])
def test_kim_only_skips_unavailable_scores_in_scan_inspect_and_matching(mode, extra, reason):
    from stash_ai.recognition import sharpness_gates as gates
    from stash_ai.recognition.pose_policy import compact_quality
    quality = dict(kim_blur=record(), **extra)
    settings = dict(sharpness_mode=mode, min_sharpness=10, min_focus_sharpness=10, min_motion_sharpness=10,
                    min_texture_sharpness=10, min_regional_sharpness=10, min_directional_sharpness=10)
    scan = dict(settings, measure_kim_blur=True)
    assert gates.failure(quality, scan) == reason
    raw = json.dumps(quality)
    with sqlite3.connect(':memory:') as db:
        for sample in (raw, compact_quality(raw)):
            q = json.loads(sample)
            assert gates.failure(q, settings) == reason
            for policy in (settings, scan):
                passed, = db.execute('SELECT '+gates.sql('o', policy)+' FROM (SELECT ? AS quality) o',
                                     (sample,)).fetchone()
                assert bool(passed) is (reason is None)
                rows = sharpness_checks(q, policy, 'detection.')
                assert [r['sharpness_metric'] for r in rows if r['status'] == 'fail'] == ([reason] if reason else [])
                assert all('requires a score' not in comparison(r) for r in rows)


@pytest.mark.parametrize('enabled,available,reason', [
    (True, True, None), (True, False, 'face_kim_blur_unavailable'), (False, True, 'face_detail_evidence_missing'),
])
def test_face_scan_requires_kim_instead_of_missing_texture(tmp_path, enabled, available, reason):
    from stash_ai.recognition.database import FaceDatabase
    from stash_ai.recognition.media import SpriteInput
    from stash_ai.recognition.scanning import scan_scene
    from tests.test_recognition_detection_quality import settings

    cfg = settings(tmp_path, measure_kim_blur=enabled, sharpness_mode='detail', min_texture_sharpness=5.)
    backend, media = Backend(), MediaClient(count=1)
    backend.kim_blur = FixedEstimator() if available else None
    with FaceDatabase(cfg.database) as state, SpriteInput(media, media.scene, cfg) as source:
        scan_scene(state, 'scope', media.scene, cfg, 'ns', source, lambda: backend, visibility=MaskedVisibility())
        row, = state.connection.execute('SELECT rejected, embedding, quality FROM observations')
        assert row['rejected'] == reason and bool(row['embedding']) == (reason is None)
        quality = json.loads(row['quality'])
        assert quality['texture_sharpness'] is None
        assert ('kim_blur' in quality) == enabled


@pytest.mark.parametrize('mode', ['legacy', 'split', 'detail'])
def test_body_anchor_requires_kim_and_still_checks_measured_floors(mode):
    from stash_ai.recognition.config import defaults
    from stash_ai.recognition.person_anchor import anchor_gate
    body = defaults()['sapiensid']
    identity = dict(body['identities'], anchor_sharpness_mode=mode, anchor_min_sharpness=10,
                    anchor_min_directional_sharpness=10)
    collection = dict(body['collection'], sharpness_mode=mode, min_sharpness=5, min_directional_sharpness=5)
    quality = dict(width=220, height=220, keypoints=17, sharpness=0, sharpness_pixels=0)

    def gate():
        return anchor_gate(dict(quality=quality), identity, collection=collection)

    assert gate()['reason'] == 'person_kim_blur_unavailable'
    quality['kim_blur'] = record()
    assert gate()['eligible'] and gate()['sharpness'] is None
    if mode == 'detail':
        quality.update(directional_sharpness=0., directional_sharpness_angle=45, directional_sharpness_tiles=3)
        assert gate()['eligible']
    quality.update(sharpness_pixels=100, sharpness=7, directional_sharpness=7,
                   directional_sharpness_tiles=3, directional_sharpness_angle=0)
    metric = 'directional_sharpness' if mode == 'detail' else 'sharpness'
    assert gate()['reason'] == 'body_anchor_' + metric
    quality[metric] = 4
    assert gate()['reason'] == 'person_' + metric


def test_non_finite_model_output_rejects_the_sample():
    torch = pytest.importorskip('torch')
    runtime = kim_blur.Estimator(None)
    runtime.device = torch.device('cpu')
    runtime.model = lambda rgb: torch.full_like(rgb, float('nan'))
    result = runtime.measure(np.zeros((8, 8, 3), np.uint8), None, 'person_crop')
    assert kim_policy.failure(result, kim_policy.DEFAULTS) == 'kim_blur_unavailable'
    assert 'invalid class probabilities' in kim_lines(dict(kim_blur=result))[0]


def test_rebuild_cache_depends_on_kim_validity_and_legacy_support(tmp_path):
    from benchmarks.benchmark_recognition_replay import fixture
    from stash_ai.recognition.database import FaceDatabase
    from stash_ai.recognition.rebuild_cache import input_context
    from tests.test_recognition_clustering import setup
    cfg = setup(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        selected = fixture(state, 1, dimensions=4)
        def digest():
            return input_context(db, selected, 'scope', 'ns', cfg)
        original = digest()
        db.execute("UPDATE observations SET quality=json_set(quality, '$.kim_blur', json(?))", (json.dumps(record()),))
        complete = digest()
        assert complete != original
        db.execute("UPDATE observations SET quality=json_remove(quality, '$.kim_blur.defocus')")
        assert digest() != complete
        db.execute("UPDATE observations SET quality=json_set(quality, '$.kim_blur.defocus', 0.125)")
        assert digest() == complete
        db.execute("UPDATE observations SET quality=json_set(quality, '$.legacy_tile_supported', json('false'))")
        assert digest() != complete
        db.execute("UPDATE observations SET quality=json_remove(quality, '$.legacy_tile_supported')")
        assert digest() == complete
        db.execute("UPDATE observations SET quality=json_set(quality, '$.sharpness_pixels', 0)")
        assert digest() != complete


def test_soft_scores_resize_mask_and_padding():
    torch = pytest.importorskip('torch')
    class Colors(torch.nn.Module):
        def forward(self, rgb):
            assert all(i % 16 == 0 for i in rgb.shape[2:])
            return rgb / 255.
    runtime = kim_blur.Estimator(None)
    runtime.device, runtime.model = torch.device('cpu'), Colors()
    rgb = np.zeros((63, 512, 3), np.uint8)
    rgb[:, :256, :] = [153, 102, 0]
    rgb[:, 256:, :] = [0, 0, 255]
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    mask[:, :256] = True
    result = runtime.measure(rgb, mask, 'sam_mask')
    assert result['size'] == [256, 32] and result['blur'] == pytest.approx(.4)
    assert result['motion'] == pytest.approx(.4) and result['defocus'] == 0.
    with kim_preview.render(result['preview']) as preview:
        assert preview.getpixel((0, 0)) == kim_preview.COLORS[0]
        assert preview.getpixel((preview.width - 1, 0)) == kim_preview.COLORS[3]
    assert runtime.measure(rgb[:7, :9], None, 'person_crop')['size'] == [9, 7]
    assert runtime.measure(rgb, ~np.ones_like(mask), 'sam_mask')['status'] == 'empty_region'
    json.dumps(result, allow_nan=False)
    with pytest.raises(ValueError):
        kim_preview.render(dict(size=[65, 1], data=''))


@pytest.mark.parametrize('blur,motion,defocus,reason', [
    (0., 0., 0., None),
    (.5, .375, .125, None),
    (0., .374, 0., 'face_kim_motion'),
    (.49, .375, .125, 'face_kim_blur'),
    (.49, .374, .125, 'face_kim_motion'),
    (.49, .375, .124, 'face_kim_defocus'),
    (.49, .374, .124, 'face_kim_motion'),
])
def test_face_scan_measures_at_zero_and_applies_positive_cap_before_embedding(tmp_path, blur, motion, defocus, reason):
    from stash_ai.recognition.database import FaceDatabase
    from stash_ai.recognition.media import SpriteInput
    from stash_ai.recognition.scanning import scan_scene
    from tests.test_recognition_scanning import config
    from stash_ai.recognition.config import plain
    cfg = config(tmp_path)
    cfg = replace(cfg, data=plain(cfg.data))
    cfg.data['detection'].update(measure_kim_blur=True, max_kim_blur=blur, max_kim_motion=motion, max_kim_defocus=defocus)
    backend, media = Backend(), MediaClient(count=1)
    backend.kim_blur = FixedEstimator()
    with FaceDatabase(cfg.database) as state, SpriteInput(media, media.scene, cfg) as source:
        scan_scene(state, 'scope', media.scene, cfg, 'ns', source, lambda: backend)
        row = state.connection.execute('SELECT rejected, embedding, quality FROM observations').fetchone()
        assert row['rejected'] == reason and bool(row['embedding']) == (reason is None)
        assert json.loads(row['quality'])['kim_blur']['motion'] == .375
    (rgb, mask, region), = backend.kim_blur.calls
    assert rgb.shape[:2] == mask.shape and mask.any() and not mask.all() and region == 'face_ellipse'


def test_faceocc_projects_only_measured_support_onto_natural_source_rgb():
    from stash_ai.recognition.sharpness_preview import pack_mask
    from stash_ai.recognition.models import checked_detection
    detector = checked_detection([100, 100, 80, 80, *FACE.row[4:]])
    kept = np.zeros((112, 112), bool)
    kept[20:40, 30:50] = True
    recipe = dict(matrix=[[1., 0., -88.], [0., 1., -90.]], support=pack_mask(kept))
    model = FixedEstimator()
    with Image.new('RGB', (250, 250), (25, 50, 180)) as image:
        kim_blur.face(model, image, detector, recipe, masked=True)
        assert kim_blur.face(model, image, detector, None, masked=True)['status'] == 'mask_unavailable'
    (rgb, mask, region), = model.calls
    assert region == 'faceocc_mask' and rgb[0, 0].tolist() == [25, 50, 180]
    # Source box with context starts at (84, 84); aligned (30, 20) is source (118, 110).
    assert np.argwhere(mask).min(axis=0).tolist() == [26, 34]
    assert mask.sum() == 400


@pytest.mark.parametrize('caps,reason', [
    ({}, None),
    (dict(sharpness_mode='detail', min_directional_sharpness=10), None),
    (dict(sharpness_mode='legacy', min_sharpness=10), 'person_sharpness'),
    (dict(sharpness_mode='split', min_sharpness=10), None),
    (dict(max_kim_blur=.49), 'person_kim_blur'),
    (dict(max_kim_blur=.49, max_kim_motion=.374), 'person_kim_motion'),
    (dict(max_kim_blur=.49, max_kim_defocus=.124), 'person_kim_defocus'),
])
def test_body_collection_and_hybrid_apply_same_cap_and_keep_scores(tmp_path, caps, reason, monkeypatch):
    from stash_ai.recognition import body_collection
    from stash_ai.recognition.sapiensid_backend import SapiensIDFaces
    from stash_ai.recognition.body_observations import save_records
    from stash_ai.recognition.database import FaceDatabase
    from stash_ai.recognition.media import SpriteInput
    from stash_ai.recognition.scanning import scan_scene
    from tests.test_recognition_body_collection import settings
    from tests.test_recognition_body_mask_overlap import person
    cfg, media = settings(tmp_path), MediaClient(count=1)
    if 'sharpness_mode' in caps:
        from stash_ai.recognition import model_input_quality
        measure = model_input_quality.body
        monkeypatch.setattr(model_input_quality, 'body', lambda *args: dict(
            measure(*args), directional_sharpness=None, sharpness=0., sharpness_confidence=0.,
            sharpness_pixels=0 if caps['sharpness_mode'] == 'split' else 200))
    cfg.data['sapiensid']['collection'].update(measure_kim_blur=True, min_keypoints=0, min_person_pixels=1, **caps)
    cfg.data['sapiensid']['storage']['retain_body_masks'] = False
    pixels = np.indices((30, 40))[1] < 15
    p = person([10, 20, 50, 50], pixels)
    from stash_ai.recognition.encoder_resize import BodyResize
    model = SimpleNamespace(config=cfg, frame_people=[p], face_matches=[], kim_blur=FixedEstimator(),
                            _owner=lambda: None, _person=lambda *_: p, person_geometry=lambda *_: None, resize=BodyResize.from_data(cfg.data))
    batch = []
    pipeline = SimpleNamespace(collect_items=lambda _, image, items: batch.extend(r for r, _ in items))
    with FaceDatabase(cfg.database) as state, SpriteInput(media, media.scene, cfg) as source:
        scan, _ = scan_scene(state, 'scope', media.scene, cfg, 'ns', source, Backend)
        with source.thumbnail(0) as image:
            body_collection.collect(pipeline, state.connection, model, cfg, scan, 0, 0., image, [], [])
            linked = SapiensIDFaces.observation_quality(model, image, FACE)
        with state.connection as db:
            save_records(db, cfg, batch)
        row = db.execute('SELECT rejected,quality FROM body_observations').fetchone()
        assert row['rejected'] == linked['identity_rejection'] == reason
        for measured in (json.loads(row['quality'])['quality'], linked['quality']):
            assert measured['kim_blur']['blur'] == .5 and 'preview' not in measured['kim_blur']
    assert len(model.kim_blur.calls) == 2
    for rgb, mask, region in model.kim_blur.calls:
        assert rgb.shape[:2] == (30, 40) and np.array_equal(mask, pixels) and region == 'sam_mask'


def test_missing_required_mask_and_intentional_box_mode(tmp_path):
    from tests.test_recognition_body_collection import settings
    from stash_ai.recognition.body_collection import kim_quality
    cfg = settings(tmp_path)
    policy = cfg.data['sapiensid']['collection']
    policy['measure_kim_blur'] = True
    model = SimpleNamespace(kim_blur=FixedEstimator())
    p = dict(bounds=[0, 0, 10, 10])
    with Image.new('RGB', (10, 10)) as image:
        q, reason = kim_quality(model, image, p, cfg, {})
        assert reason == 'person_kim_blur_unavailable' and q['kim_blur']['status'] == 'mask_unavailable'
        policy['max_kim_defocus'] = .5
        assert kim_quality(model, image, p, cfg, {})[1] == 'person_kim_blur_unavailable'
        cfg.data['sapiensid']['pose']['refinement']['enabled'] = False
        q, reason = kim_quality(model, image, p, cfg, {})
        assert reason is None and q['kim_blur']['region'] == 'person_crop'
    assert len(model.kim_blur.calls) == 1


def test_inspect_tab_uses_retained_probabilities_and_preview(monkeypatch):
    from PIL import ImageTk
    from stash_ai.recognition import inspection_diagnostic_window as window
    labels, titles = [], []
    class Widget:
        def __init__(self, _master, **kwargs):
            labels.append(kwargs)
        def pack(self, **kwargs):
            pass
    monkeypatch.setattr(window.ttk, 'Frame', Widget)
    monkeypatch.setattr(window.ttk, 'Label', Widget)
    monkeypatch.setattr(ImageTk, 'PhotoImage', lambda image, master: image)
    tab = SimpleNamespace(tabs=SimpleNamespace(add=lambda frame, text: titles.append(text)), window=object())
    weights = np.array([[[0., 0.]], [[1., 0.]], [[0., 1.]]], dtype=np.float32)
    q = {'kim_blur': record(region='faceocc_mask', preview=kim_preview.pack(weights, np.ones((1, 2), np.float32)))}
    rows = kim_checks(q, dict(max_kim_motion=.3, max_kim_defocus=0.), 'face.quality.', current={'max_kim_motion': .4})
    window.DiagnosticWindow.show_kim_blur(tab, dict(sharpness=q, groups=[dict(checks=rows, configuration_source='retained_configuration_hash_verified')]))
    assert titles == ['Kim blur'] and tab.kim_photo.size == (8, 4)
    assert 'face.quality.max_kim_motion' in labels[1]['text'] and '[fail]' in labels[1]['text']
    assert 'Current YAML' in labels[1]['text'] and '[pass]' in labels[1]['text']
    assert '0.375000' in labels[1]['text'] and '(maximum off)' in labels[1]['text']
    assert tab.kim_photo.getpixel((0, 0)) == kim_preview.COLORS[1]
    assert tab.kim_photo.getpixel((7, 0)) == kim_preview.COLORS[2]
    window.DiagnosticWindow.show_kim_blur(tab, {})
    assert 'No Kim measurement' in labels[-1]['text']


def test_scan_records_faceocc_for_earlier_rejection_without_changing_reason(tmp_path):
    from stash_ai.recognition.config import plain
    from stash_ai.recognition.database import FaceDatabase
    from stash_ai.recognition.media import SpriteInput
    from stash_ai.recognition.scanning import scan_scene
    from tests.test_recognition_scanning import config
    cfg = config(tmp_path)
    cfg = replace(cfg, data=plain(cfg.data))
    cfg.data['detection'].update(measure_kim_blur=True, min_visible_face_fraction=.01, min_face_pixels=140, max_kim_motion=.3)
    backend, media = Backend(), MediaClient(count=1)
    backend.kim_blur = FixedEstimator()
    with FaceDatabase(cfg.database) as state, SpriteInput(media, media.scene, cfg) as source:
        scan_scene(state, 'scope', media.scene, cfg, 'ns', source, lambda: backend, visibility=MaskedVisibility())
        rejected, quality = state.connection.execute('SELECT rejected,quality FROM observations').fetchone()
        assert rejected == 'face_too_small' and json.loads(quality)['kim_blur']['region'] == 'faceocc_mask'
    assert len(backend.kim_blur.calls) == 1


def test_inspect_groups_retained_combined_rejections_before_filtering(tmp_path):
    from stash_ai.recognition.body_observations import contract
    from stash_ai.recognition.config import plain
    from stash_ai.recognition.database import FaceDatabase
    from stash_ai.recognition.inspection_search import SearchReader
    from stash_ai.recognition.models import namespace
    from stash_ai.recognition.scanning import scan_identity
    from stash_ai.recognition.scene_inspection import SceneReader, UnassignedReader
    from stash_ai.recognition.unassigned_inspection import ScopeUnassignedReader
    from tests.test_recognition_identity_inspector import scene_fixture

    config, _ = scene_fixture(tmp_path)
    config = replace(config, data=plain(config.data))
    config.data['detection'].update(max_kim_blur=.3, max_kim_motion=.35, max_kim_defocus=.1)
    config.data['sapiensid']['collection'].update(max_kim_blur=.49, max_kim_motion=.375, max_kim_defocus=.1)
    with FaceDatabase(config.database) as state, state.connection as db:
        db.execute('UPDATE scans SET policy_sha=?', (scan_identity(config, namespace(config)),))
        db.execute('UPDATE body_observations SET contract=?', (contract(config),))
        db.execute("UPDATE observations SET rejected='face_kim_blur',quality=? WHERE id='rejected-face'",
                   (json.dumps(dict(kim_blur=record())),))
        aggregate = record(sharp=.65, motion=.25, defocus=.1, blur=.35)
        db.execute("UPDATE observations SET rejected='face_kim_blur',quality=? WHERE id='unmatched-face'",
                   (json.dumps(dict(kim_blur=aggregate)),))
        db.execute("UPDATE body_observations SET rejected='person_kim_blur',quality=? WHERE id='rejected-body'",
                   (json.dumps(dict(quality=dict(kim_blur=record()))),))
    before = config.database.read_bytes()
    scene = SceneReader(config, '2')
    catalogue = scene.catalogue()
    reader = UnassignedReader(config, catalogue['scan'])
    scope = ScopeUnassignedReader(config)
    for groups in (catalogue['unassigned_groups'], scope.groups()[1]):
        counts = {g['state']: g['count'] for g in groups}
        assert counts['face_kim_motion'] == counts['person_kim_defocus'] == 1
        assert counts['face_kim_blur'] == 1 and 'person_kim_blur' not in counts

    for address, reason, expected in [
        ('rejected-face', 'face_kim_motion', {'max_kim_blur', 'max_kim_motion', 'max_kim_defocus'}),
        ('rejected-body', 'person_kim_defocus', {'max_kim_blur', 'max_kim_defocus'}),
        ('unmatched-face', 'face_kim_blur', {'max_kim_blur'}),
    ]:
        scope_page, more = scope.page(state=reason)
        assert not more and len(scope_page) == 1
        row = scope_page[0]
        scene_page, _ = reader.page(state=reason)
        search_page, _ = SearchReader(scene, dict(state=reason)).page()
        for page in (scope_page, scene_page, search_page):
            assert [item['id'] for item in page] == [address]
            assert page[0]['state'] == page[0]['rejected'] == reason
        detail = scope.owner(row).detail(row['kind'], address, pixels=False)
        assert detail['rejection'] == reason
        failed = {check['parameter'].split('.')[-1] for group in detail['admission']['groups']
                  for check in group['checks'] if check.get('sharpness_source') == 'kim' and check['status'] == 'fail'}
        assert failed == expected
    assert config.database.read_bytes() == before


@pytest.mark.parametrize('mode,measured,maximum,expected', [
    ('detail', {}, 0, None),
    ('legacy', {}, 0, None),
    ('split', {}, 0, None),
    ('split_with_retry', {}, 0, None),
    ('detail', dict(regional_sharpness=99, regional_sharpness_regions=2), 0, 'face_regional_sharpness'),
    ('detail', dict(texture_sharpness=99, texture_sharpness_regions=2), 0, 'face_texture_sharpness'),
    ('detail', dict(directional_sharpness=99, directional_sharpness_tiles=2, directional_sharpness_angle=0),
     0, 'face_directional_sharpness'),
    ('detail', dict(directional_sharpness=100, directional_sharpness_tiles=2, directional_sharpness_angle=0),
     0, None),
    ('detail', dict(directional_sharpness=0., directional_sharpness_tiles=2, directional_sharpness_angle=0),
     0, None),
    ('detail', dict(directional_sharpness=0, directional_sharpness_tiles=2, directional_sharpness_angle=0),
     .3, 'face_kim_motion'),
])
def test_masked_face_with_kim_never_inherits_missing_scores_from_ellipse(tmp_path, mode, measured, maximum, expected):
    from stash_ai.recognition.alignment_audit import audit_scene
    from stash_ai.recognition.database import FaceDatabase
    from stash_ai.recognition.media import SpriteInput
    from stash_ai.recognition.scanning import scan_scene
    from tests.test_recognition_alignment_audit import _AuditFrames
    from tests.test_recognition_detection_quality import settings

    cfg = settings(tmp_path, measure_kim_blur=True, max_kim_motion=maximum,
                   sharpness_mode=mode, min_sharpness=100, min_directional_sharpness=100,
                   min_regional_sharpness=100, min_texture_sharpness=100,
                   min_focus_sharpness=100, min_motion_sharpness=100)
    backend, media = Backend(), MediaClient(count=1)
    backend.kim_blur = FixedEstimator()
    with FaceDatabase(cfg.database) as state, SpriteInput(media, media.scene, cfg) as source:
        scan_scene(state, 'scope', media.scene, cfg, 'ns', source, lambda: backend, visibility=MaskedVisibility(**measured))
        reason, vector, raw = state.connection.execute('SELECT rejected, embedding, quality FROM observations').fetchone()
    assert reason == expected and bool(vector) == (expected is None)
    quality = json.loads(raw)
    assert kim_policy.measured(quality['kim_blur'])
    assert quality.get('directional_sharpness') == measured.get('directional_sharpness')
    assert quality.get('sharpness') is None
    assert quality.get('face_edge_retry') is None

    detector = Backend()
    detector.kim_blur = FixedEstimator()
    audit = audit_scene(_AuditFrames(1), detector, cfg, '1', tmp_path, visibility=MaskedVisibility(**measured))
    assert audit['detection_rejections'] == {expected or 'passed_detection_gates': 1}


def test_cross_policy_references_require_kim_and_skip_only_missing_conventional_scores(tmp_path):
    from stash_ai.recognition.database import FaceDatabase
    from stash_ai.recognition.reference_compatibility import fallback_sql
    from tests.test_recognition_clustering import setup, scan
    from tests.test_recognition_rebuild import changed

    cfg = setup(tmp_path)
    tuned = changed(cfg, detection=dict(sharpness_mode='detail', min_directional_sharpness=8,
                                       measure_kim_blur=True, max_kim_motion=.4))
    with FaceDatabase(cfg.database) as state:
        scan(state, cfg, '1')
        db = state.connection
        row = db.execute('SELECT quality,geometry,rect FROM observations LIMIT 1').fetchone()
        quality = json.loads(row['quality'])
        predicate = fallback_sql(db, tuned, 'ns')
        def passes(q):
            return db.execute('SELECT '+predicate+' FROM (SELECT ? quality, ? geometry, ? rect) o',
                              (json.dumps(q), row['geometry'], row['rect'])).fetchone()[0]
        quality.update(kim_blur=record(), directional_sharpness=None)
        assert passes(dict(quality, kim_blur=None)) == 0
        assert passes(dict(quality, kim_blur=record(motion=.41))) == 0
        quality.pop('sharpness')
        assert passes(quality) == 1
        quality.update(directional_sharpness=7, directional_sharpness_angle=90, directional_sharpness_tiles=2)
        assert passes(quality) == 0
        assert passes(dict(quality, directional_sharpness=0)) == 1
        assert passes(dict(quality, directional_sharpness=8)) == 1


@pytest.mark.parametrize('size', [112, 384])
def test_kim_skips_legacy_zero_without_a_usable_tile_but_checks_flat_tiles(size):
    from stash_ai.recognition.blur_quality import measure
    from stash_ai.recognition.pose_policy import compact_quality
    from stash_ai.recognition.sharpness_gates import failure, sql

    pixels = np.full((size, size), 128, np.float32)
    settings = dict(measure_kim_blur=True, min_sharpness=1.)
    for side, expected in ((15, None), (17, None), (18, 'sharpness')):
        # Each island loses seven pixels on each side. The legacy estimator
        # needs 16 centers in one tile, even if several tiles have 9 each.
        mask = np.zeros_like(pixels, bool)
        for start in (0, 64):
            mask[start:start+side, start:start+side] = True
        quality = dict(measure(pixels, mask), kim_blur=record())
        assert quality['sharpness_pixels'] == 2 * (side - 14)**2
        assert failure(quality, dict(settings, measure_kim_blur=False)) == 'sharpness'
        assert failure(quality, settings) == expected
        with sqlite3.connect(':memory:') as db:
            raw = json.dumps(quality)
            for encoded in (raw, compact_quality(raw)):
                assert failure(json.loads(encoded), dict(min_sharpness=1.)) == expected
                passed, = db.execute('SELECT '+sql('o', dict(min_sharpness=1.))+
                                     ' FROM (SELECT ? quality) o', (encoded,)).fetchone()
                assert bool(passed) is (expected is None)
        check, = sharpness_checks(quality, settings, 'test.')
        assert check['status'] == ('fail' if expected else 'disabled')


@pytest.mark.parametrize('mode,side,reason', [
    ('detail', 17, None),
    ('legacy', 17, None),
    ('split', 17, None),
    ('legacy', 18, 'person_sharpness'),
])
def test_sparse_body_mask_keeps_kim_and_skips_unsupported_floors(tmp_path, mode, side, reason):
    from stash_ai.recognition import body_collection
    from stash_ai.recognition.encoder_resize import BodyResize
    from stash_ai.recognition.person_anchor import anchor_gate
    from stash_ai.recognition.sapiensid_backend import SapiensIDFaces
    from tests.test_recognition_body_collection import settings
    from tests.test_recognition_body_mask_overlap import person

    cfg = settings(tmp_path)
    body = cfg.data['sapiensid']
    body['collection'].update(measure_kim_blur=True, sharpness_mode=mode, min_sharpness=10,
                              min_directional_sharpness=10, min_keypoints=0)
    body['identities'].update(anchor_sharpness_mode=mode, anchor_min_sharpness=10,
                              anchor_min_directional_sharpness=10, anchor_min_keypoints=0)
    support = np.zeros((384, 384), bool)
    support[:side, :side] = True
    p = person([0, 0, 384, 384], support)
    model = SimpleNamespace(config=cfg, frame_people=[p], face_matches=[], kim_blur=FixedEstimator(),
                            _owner=lambda: None, _person=lambda *_: p, person_geometry=lambda *_: ('input',),
                            resize=BodyResize.from_data(cfg.data))
    items = []
    pipeline = SimpleNamespace(collect_items=lambda db, image, batch: items.extend(batch))
    with Image.new('RGB', (384, 384), (128, 128, 128)) as image:
        body_collection.collect(pipeline, None, model, cfg, '00000000-0000-0000-0000-000000000001',
                                0, 0., image, [], [])
        linked = SapiensIDFaces.observation_quality(model, image, FACE)
        off = dict(body['collection'], measure_kim_blur=False)
        _, without_kim = body_collection.quality(image, p, [p], off, model.resize)
        assert without_kim == ('person_detail_evidence_missing' if mode == 'detail' else 'person_sharpness')
    observation, encoder_input = items[0]
    assert bool(encoder_input) == (reason is None)
    for metadata in (linked, observation[1]):
        quality = metadata['quality']
        assert kim_policy.measured(quality['kim_blur']) and quality['directional_sharpness'] is None
        assert metadata['identity_rejection'] == reason
        gate = anchor_gate(metadata, body['identities'], collection=body['collection'])
        assert gate['eligible'] == (reason is None)
