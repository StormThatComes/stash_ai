import base64
from copy import deepcopy
import json
import sqlite3

import cv2
import numpy as np
from PIL import Image
import pytest

from benchmarks.benchmark_body_edge_width import controls
from stash_ai.recognition import body_collection, body_edge_width, sharpness_gates as gates
from stash_ai.recognition.admission_report import sharpness_checks
from stash_ai.recognition.config import defaults, load
from stash_ai.recognition.person_anchor import anchor_gate
from stash_ai.recognition.sharpness_details import comparison, edge_lines
from stash_ai.recognition.sharpness_preview import reconstruct


def interior(image, mask):
    evidence, _ = body_edge_width.measure(image.astype(np.float32), mask, np.ones_like(mask), mask)
    return evidence['interior']


@pytest.mark.parametrize('name', ['shade', 'small_logo', 'textured_background', 'noise', 'one_direction'])
def test_uninformative_foreground_does_not_vote_for_blur(name):
    mask, inputs = controls()
    inputs['noise'] = np.random.default_rng(42).normal(127, 3, mask.shape)
    inputs['one_direction'] = 80.*((np.indices(mask.shape)[1]//23) % 2)
    result = interior(inputs[name], mask)
    assert result['width_px'] is None and result['reason'] == 'insufficient_edge_support'
    if name == 'one_direction':
        assert [d['angle'] for d in result['directions']] == [0]


@pytest.mark.parametrize('kernel', ['gaussian', 'horizontal', 'vertical'])
def test_sharp_seams_survive_shading_and_widen_with_blur(kernel):
    mask, inputs = controls()
    sharp = inputs['seams_shaded'].astype(np.float32)
    original = interior(sharp, mask)
    if kernel == 'gaussian':
        soft = cv2.GaussianBlur(sharp, (0,0), 2)
    else:
        soft = cv2.blur(sharp, (5,1) if kernel == 'horizontal' else (1,5))
    blurred = interior(soft, mask)
    assert abs(original['width_px']-interior(inputs['seams_flat'], mask)['width_px']) < .25
    assert blurred['width_px'] > original['width_px']+1.5
    assert all(d['tiles'] >= 3 and d['centers'] >= 2*d['tiles'] for d in blurred['directions'])
    if kernel != 'gaussian':
        assert max(blurred['directions'], key=lambda d: d['width_px'])['angle'] == (0 if kernel == 'horizontal' else 90)


def synthetic_person(mask):
    packed = base64.b64encode(np.packbits(mask).tobytes()).decode('ascii')
    bounds = [0, 0, mask.shape[1], mask.shape[0]]
    return dict(bounds=bounds, keypoints=[[100,100]]*17,
                pose_refinement=dict(status='masked', bounds=bounds, overlap_mask=packed, encoder_mask=packed))


def test_outline_requires_a_photometric_edge_and_never_acts_as_interior():
    mask, _ = controls()
    settings = defaults()['sapiensid']
    settings['collection'].update(min_person_pixels=1, min_keypoints=1, sharpness_mode='edge_width',
                                  max_edge_width_px=.1, min_sharpness=99)
    settings['identities'].update(anchor_sharpness_mode='edge_width', anchor_max_edge_width_px=.1)
    person = synthetic_person(mask)
    for physical_edge in (False, True):
        pixels = np.where(mask, 160, 50 if physical_edge else 160).astype(np.uint8)
        with Image.fromarray(pixels).convert('RGB') as image:
            q, rejected = body_collection.quality(image, person, [person], settings['collection'])
            preview = reconstruct(image, 'body', json.loads(json.dumps(q['sharpness_preview'])), body_mask=mask)
        width = q['body_edge_width']
        assert width['interior']['width_px'] is None and rejected is None
        assert (width['outline']['width_px'] is not None) == physical_edge
        assert anchor_gate(dict(quality=q, person=person), settings['identities'])['eligible']
        overlay = np.asarray(preview[-1][1])
        assert bool(np.any(overlay[:,:,0] != overlay[:,:,1])) is physical_edge
        assert 'diagnostic only' in preview[-1][0]
        if physical_edge:
            with Image.new('RGB', (384,384), (160,160,160)) as changed:
                with pytest.raises(ValueError, match='source luminance differs'):
                    reconstruct(changed, 'body', q['sharpness_preview'], body_mask=mask)
        for _, layer in preview:
            layer.close()


def test_mask_hole_boundary_is_excluded_from_interior_and_outer_contour():
    y, x = np.indices((384,384))
    outer = ((x-192)/160)**2 + ((y-192)/170)**2 < 1
    hole = ((x-190)/75)**2 + ((y-190)/96)**2 < 1
    support = outer & ~hole
    gray = np.where(hole, 30, 180).astype(np.float32)
    evidence, marks = body_edge_width.measure(gray, support, np.ones_like(support), support)
    assert all(evidence[key]['width_px'] is None for key in ('interior', 'outline'))
    assert not any(m.any() for m in marks)


def test_collection_anchor_sql_and_inspect_compare_only_supported_interior():
    mask, images = controls()
    person = synthetic_person(mask)
    settings = defaults()['sapiensid']
    collection = settings['collection']
    collection.update(sharpness_mode='edge_width', max_edge_width_px=4., min_sharpness=99.)
    identity = settings['identities']
    identity.update(anchor_sharpness_mode='edge_width', anchor_max_edge_width_px=4., anchor_min_sharpness=99.)
    soft = cv2.GaussianBlur(images['seams_shaded'], (0,0), 2)
    with Image.fromarray(soft.astype(np.uint8)) as image:
        q, reason = body_collection.quality(image, person, [person], collection)
    assert reason == 'person_edge_width_px'
    assert anchor_gate(dict(quality=q, person=person), identity)['reason'] == 'body_anchor_edge_width_px'
    width = gates.interior_width(q)
    assert width > 4.
    assert any('0°' in line for line in edge_lines(q))
    assert q['body_edge_width']['interior']['centers'] > 0
    q.pop('sharpness')  # This mode is independent of historical scalar measurements.
    assert gates.requires_pixels(collection) is False
    with sqlite3.connect(':memory:') as db:
        for cap in (0., width, width-1e-8, width+1):
            collection['max_edge_width_px'] = identity['anchor_max_edge_width_px'] = cap
            for sample in (q, {}, dict(q, body_edge_width={'method':'unknown'})):
                expected = sample is q and 0 < cap < width
                assert (gates.failure(sample, collection) is not None) is expected
                accepted, = db.execute('SELECT '+gates.sql('o', collection)+' FROM (SELECT ? AS quality) o',
                                       (json.dumps(sample),)).fetchone()
                assert bool(accepted) is not expected
                if sample is q:
                    assert anchor_gate(dict(quality=sample, person=person), identity)['eligible'] is not expected
                row, = sharpness_checks(sample, collection, 'sapiensid.collection.')
                assert row['operator'] == '<=' and (row['status'] == 'fail') is expected
                assert ('comparison skipped' in comparison(row)) is (cap > 0 and sample is not q)
        for directions in (['bad', 90], [dict(angle=0, width_px=width, tiles=3)]*2, []):
            bad = deepcopy(q)
            bad['body_edge_width']['interior']['directions'] = directions
            assert gates.interior_width(bad) is None
            assert db.execute('SELECT '+gates.sql('o', dict(collection,max_edge_width_px=1.))
                              +' FROM (SELECT ? AS quality) o', (json.dumps(bad),)).fetchone() == (1,)


def test_edge_width_paths_defaults_and_previous_contract(tmp_path):
    from types import SimpleNamespace
    from stash_ai.recognition.body_observations import contract, compatible_contracts
    from stash_ai.recognition.person_signal import contract as person_contract
    path = tmp_path/'settings.yml'
    path.write_text('version: 2\n')
    cfg = load(path)
    assert cfg.data['sapiensid']['collection']['max_edge_width_px'] == 0.
    assert cfg.data['sapiensid']['identities']['anchor_max_edge_width_px'] == 0.
    path.write_text('version: 2\nbody:\n  collection:\n    sharpness_mode: edge_width\n    max_edge_width_px: 4.25\n'
                    'matching:\n  body:\n    anchors:\n      sharpness_mode: edge_width\n      max_edge_width_px: 3.75\n')
    config = load(path)
    assert config.data['sapiensid']['collection']['max_edge_width_px'] == 4.25
    assert config.data['sapiensid']['identities']['anchor_max_edge_width_px'] == 3.75
    with pytest.raises(ValueError, match='sharpness_mode'):
        gates.validate(dict(sharpness_mode='edge_width'), 'face', face=True)
    with pytest.raises(ValueError, match='max_edge_width_px'):
        gates.validate(dict(sharpness_mode='edge_width', max_edge_width_px=-2.), 'body')
    current = SimpleNamespace(data=defaults())
    previous = deepcopy(current)
    previous.data['sapiensid']['collection'].pop('max_edge_width_px')
    assert contract(previous) == contract(current, legacy_edge_width=True) != contract(current)
    assert contract(previous) in compatible_contracts(current)[1:]
    assert person_contract(previous) == person_contract(current, legacy_edge_width=True) != person_contract(current)



def test_pre_regional_body_inspection_offers_to_collect_current_measurement():
    from stash_ai.recognition.sharpness_details import describe
    lines = describe({}, kind='person')
    assert 'Body edge widths unavailable. Rescan to measure them.' in lines
    assert not any('regional' in line.lower() for line in lines)
    archived = dict(regional_detail=dict(layout='silhouette'), regional_sharpness_regions=2, regional_sharpness=14.)
    assert 'Historical body Regional measurement' in describe(archived, kind='person')



def test_inspect_loads_verified_vtt_body_edges_with_retained_sam_mask(tmp_path):
    import hashlib
    from types import SimpleNamespace
    from stash_ai.recognition.database import FaceDatabase, encoded
    from stash_ai.recognition.inspection_crops import VttPreviews
    from stash_ai.recognition.model_input_quality import body
    from stash_ai.recognition.retained_body_masks import compress_mask
    from stash_ai.recognition.sharpness_preview import load as load_preview
    from tests.test_recognition_identity_inspector import vtt_fixture
    config, reader, client, _, _, _, _ = vtt_fixture(tmp_path)
    row = dict(kind='body', id='rejected-body')
    scope = reader.detail('body', row['id'])['scope']
    previews = VttPreviews(config, client_factory=lambda: client)
    try:
        crop, _ = previews.image('body', row['id'], scope, (None, 'Person crop'))
        with crop:
            mask = np.zeros((crop.height, crop.width), bool)
            mask[5:-5, 5:-5] = True
            q = body(crop, mask, mask)
            q.update(sharpness_method='sam_mask', width=crop.width, height=crop.height, keypoints=10,
                     source_pixel_digest=hashlib.sha256(str(crop.size).encode('ascii')+crop.tobytes()).hexdigest())
        with FaceDatabase(config.database) as state:
            db = state.connection
            db.execute("UPDATE body_observations SET quality=json_set(quality, '$.quality', json(?)) WHERE id=?",
                       (encoded(q), row['id']))
            packed = base64.b64encode(np.packbits(mask).tobytes()).decode('ascii')
            db.execute('INSERT INTO body_quality_masks VALUES (?,?)', (row['id'], compress_mask(packed)))
            db.commit()
        measured = reader.detail('body', row['id'])['admission']['sharpness']
        layers, caption = load_preview(previews, row, scope, measured)
        assert 'pixels verified' in caption
        assert [title.split(' ·')[0] for title, _ in layers][-2:] == ['Interior', 'Outline (diagnostic only)']
        for _, layer in layers:
            layer.close()
        hidden = body_collection.inspection_quality(measured,
            SimpleNamespace(data={'sapiensid': {'storage': {'retain_body_masks': False}}}))
        assert hidden['sharpness_preview'] is None and hidden['body_edge_width'] == q['body_edge_width']
    finally:
        previews.close()
