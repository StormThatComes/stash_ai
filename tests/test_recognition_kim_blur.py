"""Learned face/body blur admission, retained probabilities and offline inspection."""
from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import kim_blur, kim_policy, kim_preview
from stash_ai.recognition.admission_report import kim_checks
from stash_ai.recognition.sharpness_details import comparison, kim_lines
from tests.helpers.recognition import Backend, FACE, MediaClient


def record(**values):
    return dict(method=kim_policy.METHOD, status='measured',
                **({'sharp': .5, 'motion': .375, 'defocus': .125, 'blur': .5} | values))


class FixedEstimator:
    def __init__(self):
        self.calls = []

    def measure(self, rgb, mask, region):
        self.calls.append((rgb.copy(), None if mask is None else mask.copy(), region))
        return dict(record(), region=region, preview={'size': [1, 1], 'data': 'fake'})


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
    assert body_observations.contract(old) in body_observations.compatible_contracts(current)[1:]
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
    cfg.data['detection'].update(max_kim_blur=blur, max_kim_motion=motion, max_kim_defocus=defocus)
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
    (dict(max_kim_blur=.49), 'person_kim_blur'),
    (dict(max_kim_blur=.49, max_kim_motion=.374), 'person_kim_motion'),
    (dict(max_kim_blur=.49, max_kim_defocus=.124), 'person_kim_defocus'),
])
def test_body_collection_and_hybrid_apply_same_cap_and_keep_scores(tmp_path, caps, reason):
    from stash_ai.recognition import body_collection
    from stash_ai.recognition.sapiensid_backend import SapiensIDFaces
    from stash_ai.recognition.body_observations import save_records
    from stash_ai.recognition.database import FaceDatabase
    from stash_ai.recognition.media import SpriteInput
    from stash_ai.recognition.scanning import scan_scene
    from tests.test_recognition_body_collection import settings
    from tests.test_recognition_body_mask_overlap import person
    cfg, media = settings(tmp_path), MediaClient(count=1)
    cfg.data['sapiensid']['collection'].update(min_keypoints=0, min_person_pixels=1, **caps)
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
    model = SimpleNamespace(kim_blur=FixedEstimator())
    p = dict(bounds=[0, 0, 10, 10])
    with Image.new('RGB', (10, 10)) as image:
        q, reason = kim_quality(model, image, p, cfg, {})
        assert reason is None and q['kim_blur']['status'] == 'mask_unavailable'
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
    from stash_ai.recognition.sharpness_preview import pack_mask
    from tests.helpers.recognition import Visibility
    from tests.test_recognition_scanning import config
    cfg = config(tmp_path)
    cfg = replace(cfg, data=plain(cfg.data))
    cfg.data['detection'].update(min_visible_face_fraction=.01, min_face_pixels=140, max_kim_motion=.3)
    class MaskedVisibility(Visibility):
        def measure(self, image, face):
            details = super().measure(image, face)
            recipe = dict(matrix=[[1, 0, -16], [0, 1, -16]], support=pack_mask(np.ones((112, 112), bool)))
            return dict(details, sharpness_method='faceocc_mask', sharpness_preview=recipe)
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
