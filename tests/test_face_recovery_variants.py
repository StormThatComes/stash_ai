from dataclasses import replace
from types import SimpleNamespace
import pytest
from benchmarks.face_recovery_variants import generate
from stash_ai.recognition.config import load, defaults
from stash_ai.recognition.face_recovery import retry
from stash_ai.recognition.visibility import VisibilityGeometryError
from stash_ai.recognition.pose_policy import is_anchor
from tests.helpers.recognition import FACE, textured_image


def test_mesh_recovery_is_a_query_only_in_the_trial():
    cfg=SimpleNamespace(data=defaults())
    cfg.data['detection'].update(mesh_crop_retry=True, mesh_retry_query_only=True)
    q=dict(alignment_valid=True,complete=True,mesh_isolated=True,pixels=128)
    entry=dict(quality=q,reason=None,face=replace(FACE,mesh_isolated=True))
    error=VisibilityGeometryError('Mesh did not confirm face presence.')
    with textured_image() as image:
        retry(image,entry,error,cfg,None,lambda items:[dict(visibility={})])
        assert q['mesh_retry_query'] and q['query_only'] and not is_anchor(q,cfg.data['clustering'])
        q.update(complete=False,mesh_isolated=False)
        retry(image,entry,error,cfg,None,None)
        assert q['mesh_retry_skip']=='incomplete'


def test_trial_storage_and_policy(tmp_path):
    path=tmp_path/'p.yml'
    path.write_text('version: 2\nface:\n  quality: {measure_kim_blur: true}\n')
    configs = [load(p) for p in generate(path)]
    assert len({c.database for c in configs}) == 3
    assert [c.data['detection']['small_query_min_pixels'] for c in configs] == [None,None,28]
    assert [c.data['detection']['mesh_retry_query_only'] for c in configs] == [False,True,False]
    with pytest.raises(FileExistsError):
        list(generate(path))


def test_inspect_distinguishes_skipped_crop_and_non_training_query(tmp_path):
    from stash_ai.recognition.admission_report import face
    cfg = load(root=tmp_path)
    policies = SimpleNamespace(resolve=lambda *args: (cfg,'current'))
    data = face(dict(mesh_retry_skip='wide_crop_not_isolated'), [], cfg, policies, 'test')
    assert any('wide crop not isolated' in str(row.get('note')) for row in data['groups'][0]['checks'])
    data = face(dict(mesh_retry_query=True), [], cfg, policies, 'test')
    check = next(c for g in data['groups'] for c in g['checks'] if c['parameter']=='detection.mesh_retry_query_only')
    assert check['status']=='fail'
