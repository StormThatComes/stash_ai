import json
from dataclasses import replace
from types import SimpleNamespace
import pytest

from stash_ai.recognition.config import defaults, load
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.face_recovery import small_query, retry, enforce
from stash_ai.recognition.pose_policy import compact_quality, is_anchor
from stash_ai.recognition.quality import rejection
from stash_ai.recognition.visibility import VisibilityGeometryError
from stash_ai.recognition.scanning import scan_identity
from tests.helpers.recognition import FACE, textured_image
from tests.test_recognition_merge_report import seeded


def test_settings_are_opt_in_and_scan_specific(tmp_path):
    path = tmp_path/'settings.yml'
    path.write_text('version: 2\n')
    original = load(path)
    path.write_text('version: 2\nface:\n  quality: {min_face_pixels: 30, small_query_min_pixels: 25, mesh_crop_retry: true, measure_kim_blur: true}\n')
    cfg = load(path)
    assert scan_identity(cfg,'ns')!=scan_identity(original,'ns')
    path.write_text('version: 2\nface:\n  quality: {min_face_pixels: 30, small_query_min_pixels: 30}\n')
    with pytest.raises(ValueError):
        load(path)


@pytest.mark.parametrize('pixels,inside,ok',[(25,True,True),(24,True,False),(29,False,False),(30,True,False)])
def test_small_faces_never_seed(pixels,inside,ok):
    data = defaults()
    q = dict(pixels=pixels, alignment_valid=True,complete=True,landmarks_inside=inside, pose_deviation=0.,sharpness=100)
    policy = dict(data['detection'],small_query_min_pixels=25,min_face_pixels=30)
    assert small_query(q,policy,rejection)==ok
    if ok:
        assert not is_anchor(q,data['clustering'])
        assert not is_anchor(compact_quality(json.dumps(q)),data['clustering'])


def test_one_bounded_retry_preserves_original_geometry():
    cfg=SimpleNamespace(data=defaults())
    cfg.data['detection']['mesh_crop_retry']=True
    q=dict(alignment_valid=True,complete=True,mesh_isolated=True,pixels=128)
    entry=dict(quality=q,reason=None,face=replace(FACE,mesh_isolated=True))
    error=VisibilityGeometryError('Mesh did not confirm face presence.')
    with textured_image() as image:
        result=retry(image,entry,error,cfg,None,lambda items:[dict(visibility={})])
        assert result['visibility']['mesh_crop_scale']==1.3 and q['mesh_retry_result']=='measured'
        q['mesh_isolated']=False
        assert retry(image,entry,error,cfg,None,None) is error


def test_single_anchor_is_not_independent_support(tmp_path):
    cfg, people=seeded(tmp_path,[[1.,0.],[0.,1.]])
    with FaceDatabase(cfg.database) as state:
        db=state.connection
        policy=db.execute('SELECT policy FROM candidates LIMIT 1').fetchone()[0]
        ids=[r[0] for r in db.execute('SELECT observation FROM members WHERE person=?',(people[0],))]
        db.executemany("UPDATE observations SET quality=json_set(quality,'$.small_face_query',1,'$.query_only',1) "
                       "WHERE id=?",[(i,) for i in ids[:2]])
        enforce(db,policy)
        assert db.execute('SELECT COUNT(*) FROM members WHERE person=?',(people[0],)).fetchone()[0]==1
        assert db.execute('SELECT COUNT(*) FROM members WHERE person=?',(people[1],)).fetchone()[0]==3


def test_retry_cannot_expand_into_peer():
    cfg=SimpleNamespace(data=defaults())
    cfg.data['detection']['mesh_crop_retry']=True
    q=dict(alignment_valid=True,complete=True,mesh_isolated=True,pixels=128)
    entry=dict(quality=q,reason=None,face=replace(FACE,mesh_isolated=True))
    error=VisibilityGeometryError('Mesh contour extends outside the model crop.')
    with textured_image() as image:
        assert retry(image, entry, error, cfg, None, None) is error
        assert q['mesh_retry_result']=='wide_crop_not_isolated'


def test_small_query_still_needs_kim_and_visibility(monkeypatch):
    from stash_ai.recognition.scan_pipeline import process
    from stash_ai.recognition.quality import crop_bytes
    from stash_ai.recognition import kim_blur, kim_policy, visibility
    import numpy as np
    cfg=SimpleNamespace(data=defaults())
    cfg.data['detection'].update(min_face_pixels=130,small_query_min_pixels=120,min_sharpness=0)
    backend=SimpleNamespace(dimensions=2,embed=lambda *args:np.array([1.,0.]))
    def assess(*args):
        return dict(pixels=128,alignment_valid=True,complete=True,landmarks_inside=True,pose_deviation=0.)
    visible=dict(visible_face_fraction=.9,visibility=dict(contract=visibility.CONTRACT_ID))
    measure=SimpleNamespace(measure=lambda *args:visible)
    record={}
    monkeypatch.setattr(kim_blur,'grouped',lambda *args:[record])
    def run():
        with textured_image() as image:
            item,=process(image,[FACE],backend,measure,cfg,None,assess=assess,rejection=rejection,
                          crop_bytes=crop_bytes,geometry_contract=lambda *_:'test')
            return item
    assert run()[3]=='face_kim_blur_unavailable'
    record.update(method=kim_policy.METHOD,status='measured',sharp=.8,motion=.1,defocus=.1,blur=.2)
    result=run()
    assert result[3] is None and result[4] and result[2]['small_face_query']
    visible['visible_face_fraction']=.1
    assert run()[3]=='face_occluded'


def test_small_auxiliary_cannot_seed_or_extend_confirmed_views():
    import numpy as np
    from stash_ai.recognition.view_prototypes import confirmed_views
    grouping = dict(defaults()['clustering'], view_min_support=2)
    rows = [dict(person='p', id=str(i), scan='s', seconds=i, geometry='[]',
                 quality=json.dumps(dict(view_shot=i)), dimensions=2,
                 embedding=np.asarray([1., 0.], dtype='<f4').tobytes()) for i in range(3)]

    def views():
        return confirmed_views(None, 'policy', grouping, remaining_bytes=2**20, rows=rows,
                               complete=True, include_local=True)

    assert views() and set(views()[0].support) == {'0', '1', '2'}
    rows[0]['quality'] = json.dumps(dict(small_face_query=True, query_only=True, view_shot=0))
    assert views() and set(views()[0].support) == {'1', '2'}
    rows[1]['quality'] = json.dumps(dict(small_face_query=True, query_only=True, view_shot=1))
    assert not views()


@pytest.mark.parametrize('query_minimum,expected,status', [(35, 35, 'advice'), (28, 28, 'ok'), (None, 25, 'ok')])
def test_small_query_reports_effective_attachment_floor(tmp_path, query_minimum, expected, status):
    from tests.test_recognition_config_check import profile, rows
    cfg = load(profile(tmp_path, {
        'face.quality.small_query_min_pixels': 25,
        'matching.face.samples.minimum.min_face_pixels': query_minimum,
    }))
    checks = rows(cfg)
    assert checks['face-query-min_face_pixels']['measures']['effective_floor'] == expected
    assert checks['face-small-query-band']['status'] == status
    assert checks['face-small-query-band']['measures']['anchor_floor'] == 40
