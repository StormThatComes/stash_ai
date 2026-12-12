import csv
from io import StringIO
import json
import sqlite3

import pytest

from benchmarks.calibrate_sharpness import calibrate, read_labels
from stash_ai.recognition.config import defaults
from stash_ai.recognition.sharpness_policy import INPUT_SPACE


def dataset(db):
    db.execute('CREATE TABLE scans(id, scope, scene)')
    db.execute('CREATE TABLE observations(id, scan, quality)')
    db.execute('CREATE TABLE body_observations(id, scan, quality)')
    labels = StringIO()
    writer = csv.writer(labels)
    writer.writerow(['kind', 'observation', 'label', 'partition'])
    for scene, partition in enumerate(('train', 'holdout')):
        db.execute('INSERT INTO scans VALUES (?,?,?)', (scene, 'scope', scene))
        for kind, table, size in [('face', 'observations', 112), ('body', 'body_observations', 384)]:
            for label, score in [('sharp_profile' if kind == 'face' else 'sharp', 20),
                                 ('motion', 5 if kind == 'face' else 9)]:
                oid = f'{kind}-{scene}-{label}'
                q = dict(sharpness=score, sharpness_pixels=300, sharpness_space=INPUT_SPACE, sharpness_input_size=[size, size],
                         sharpness_method='faceocc_mask' if kind == 'face' else 'sam_mask',
                         face_profile=label == 'sharp_profile')
                db.execute(f'INSERT INTO {table} VALUES (?,?,?)', (oid, scene, json.dumps(q if kind=='face' else {'quality':q})))
                writer.writerow((kind, oid, label, partition))
    return labels.getvalue()


def test_calibrates_from_actual_db_shapes_and_reports_holdout_profiles():
    with sqlite3.connect(':memory:') as db:
        labels = dataset(db)
        groups = read_labels(db, StringIO(labels))
    config = defaults()
    report = calibrate(groups, config, 0)
    assert report['face']['legacy']['fitted'] == {'min_sharpness': 6}
    assert report['body']['legacy']['fitted'] == {'min_sharpness': 10}
    face = report['face']['split_with_retry']
    assert face['fitted'] == {'min_sharpness': 6}
    assert face['holdout']['labels']['sharp_profile']['rejected'] == 0
    assert face['holdout']['labels']['motion']['rejected'] == 1
    assert face['holdout']['measurements'] == {'overall': 2}
    with sqlite3.connect(':memory:') as db:
        labels = dataset(db).replace('face-1-motion,motion,holdout', 'face-1-motion,motion,train')
        with pytest.raises(ValueError, match='both partitions'):
            read_labels(db, StringIO(labels))


def test_split_thresholds_fit_joint_rejections_and_never_see_holdout():
    def row(label, focus, motion):
        return label, dict(sharpness=20, focus_sharpness=focus, motion_sharpness=motion, sharpness_confidence=1.)
    train = [row('sharp', 20, 20), row('motion', 30, 5), row('defocus', 4, 25)]
    holdout = [row('sharp', 2, 2), row('motion', 88, 88)]
    report = calibrate({'face': {'train':train, 'holdout':holdout}}, defaults(), 0)
    split = report['face']['split']
    assert split['fitted'] == {'min_focus_sharpness': 5, 'min_motion_sharpness': 6}
    assert split['holdout']['labels']['sharp']['rejected'] == 1
    assert split['holdout']['labels']['motion']['rejected'] == 0


def test_joint_face_texture_calibration_compares_on_held_out_scenes_and_budgets_missing_scores():
    def row(label, texture):
        return label, dict(sharpness=90, directional_sharpness=20, directional_sharpness_angle=0,
                           directional_sharpness_tiles=3, regional_sharpness=20, regional_sharpness_regions=4,
                           texture_sharpness=texture, texture_sharpness_regions=3 if texture is not None else 0)
    train = [row('sharp', 12), row('sharp_profile', 18), row('motion', 7), row('defocus', None)]
    holdout = [row('sharp', 8), row('sharp', None), row('motion', 6), row('motion', 9)]
    config = defaults()
    config['detection'].update(sharpness_mode='detail', min_texture_sharpness=13)
    def results(rows):
        return calibrate({'face': dict(train=rows, holdout=holdout)}, config, 0)['face']
    report = results(train)
    assert report['configured']['settings']['min_texture_sharpness'] == 13
    assert report['detail']['holdout']['labels']['motion']['rejected'] == 0
    candidate = report['detail_texture']
    assert candidate['fitted'] == dict(min_directional_sharpness=0, min_regional_sharpness=0, min_texture_sharpness=8)
    assert candidate['holdout']['labels']['sharp']['rejected'] == candidate['holdout']['labels']['motion']['rejected'] == 1
    assert candidate['holdout']['texture_support'] == {'unavailable': 1, 'measured': 3}
    with_missing = results([*train, row('sharp', None)])['detail_texture']
    fitted = with_missing['fitted']
    assert fitted['min_texture_sharpness'] == 8
    assert max(fitted['min_regional_sharpness'], fitted['min_directional_sharpness']) == 1
    assert with_missing['holdout']['labels']['sharp']['rejected'] == 0
    assert with_missing['holdout']['measurements'] == {'detail': 4}



def test_body_edge_width_calibration_uses_an_upper_limit_and_counts_abstentions():
    from benchmarks.calibrate_sharpness import fit_width, score
    from stash_ai.recognition.sharpness_gates import BODY_EDGE_METHOD
    def quality(width):
        region = dict(width_px=width, tiles=4, reason='measured',
                      directions=[dict(angle=a, width_px=width, tiles=4) for a in (0,90)])
        return dict(body_edge_width=dict(method=BODY_EDGE_METHOD, interior=region), sharpness_pixels=400)
    rows = [('sharp', quality(3.127)), ('defocus', quality(6.228)), ('motion', {'sharpness_pixels':0})]
    assert fit_width(rows, 0) == {'max_edge_width_px': 6.22}
    assert fit_width(rows[-1:], 0) == {}
    settings = dict(sharpness_mode='edge_width', max_edge_width_px=6.22, min_sharpness=100)
    result = score(rows, settings, 'body')
    assert result['labels']['defocus']['rejected'] == 1
    assert result['labels']['motion']['rejected'] == result['labels']['sharp']['rejected'] == 0
    assert result['measurements'] == {'edge_width':2, 'edge_width_unavailable':1}


@pytest.mark.parametrize('kind', ['face', 'body'])
def test_detail_calibration_uses_supported_metrics_and_budgets_for_missing_evidence(kind):
    from benchmarks.calibrate_sharpness import fit_detail, score
    def quality(d, r):
        return dict(sharpness=99, detail_sharpness=99, directional_sharpness=d, directional_sharpness_tiles=2,
                    directional_sharpness_angle=90, regional_sharpness=r, regional_sharpness_regions=2, sharpness_pixels=0)
    rows = [('sharp', quality(20, 20)), ('motion', quality(4, 90)), ('defocus', quality(90, 8))]
    missing = ('sharp', quality(None, None))
    fitted = fit_detail(rows, kind, 0)
    if kind == 'face':
        assert fitted == {'min_directional_sharpness':5, 'min_regional_sharpness':9}
    else:
        assert fitted == {'min_directional_sharpness':5}
    disabled = dict(min_directional_sharpness=0)
    if kind == 'face':
        disabled['min_regional_sharpness'] = 0
    assert fit_detail([*rows, missing], kind, 0) == disabled
    from tests.helpers.recognition import SyntheticKim
    kim = SyntheticKim().measure(None, None, 'test')
    with_kim = ('sharp', dict(missing[1], kim_blur=kim, sharpness=0))
    assert fit_detail([*rows, with_kim], kind, 0) == fitted
    for policy in (dict(sharpness_mode='legacy', min_sharpness=10), dict(sharpness_mode='detail', **fitted)):
        assert score([with_kim], policy, kind)['labels']['sharp']['rejected'] == 0
    off = score([missing], dict(sharpness_mode='detail', **disabled), kind)
    assert off['labels']['sharp']['rejected'] == 0
    assert off['measurements'] == {'detail_disabled':1}
    if kind == 'face':
        profile = ('sharp_profile', dict(missing[1], face_profile=True))
        assert fit_detail([*rows, profile], kind, 0) == dict(min_directional_sharpness=0, min_regional_sharpness=9)
        assert score([profile], dict(sharpness_mode='detail', min_regional_sharpness=9), kind)['labels']['sharp_profile']['rejected'] == 0
    settings = dict(sharpness_mode='detail', min_sharpness=100, **fitted)
    if kind == 'body':
        settings['max_edge_width_px'] = 0
    result = score([*rows, missing], settings, kind)
    assert result['labels']['sharp']['rejected'] == result['labels']['motion']['rejected'] == 1
    assert result['labels']['defocus']['rejected'] == int(kind == 'face')
    assert result['measurements'] == {'detail':3, 'detail_unavailable':1}
