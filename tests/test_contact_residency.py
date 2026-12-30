from types import SimpleNamespace as NS

import pytest

from stash_ai.recognition import contact_profile, profiling, resident_models, rf_contact_mesh
from stash_ai.recognition.contact_residency import borrow, close, modules


@pytest.fixture
def rig(tmp_path, monkeypatch):
    moves, loaded = [], []
    class Module:
        def __init__(self, label):
            self.label = label
        def parameters(self):
            return [NS(numel=lambda:12,element_size=lambda:4)]
        def buffers(self):
            return []
        def to(self,device):
            moves.append((self.label,device))

    class Mesh:
        def __init__(self,config,device,*,estimate_fov):
            loaded.append(estimate_fov)
            camera = NS(model=Module('camera'),note='old',calibrated=True) if estimate_fov else None
            self.estimator = NS(model=Module('mesh'),fov_estimator=camera)
        def resident_modules(self):
            return [self.estimator.model] + ([self.estimator.fov_estimator.model] if self.estimator.fov_estimator else [])

    monkeypatch.setattr(rf_contact_mesh,'Mesh',Mesh)
    config = NS(model_dir=tmp_path,data=dict(execution=dict(gpu_model_policy='sequential',cpu_residency_bytes=192)))
    def workflow():
        return NS(config=config,device='cuda:1',contact_mesh=None)
    return workflow, moves, loaded


def test_restore_both_weights_and_clear_frame_state(rig):
    workflow, moves, loaded = rig
    with profiling.pipeline_scope(True), resident_models.scope(workflow().config) as pool:
        first = workflow()
        with borrow(first,True) as mesh:
            assert first.contact_mesh is mesh
        close(first)
        close(first)
        assert not first.contact_mesh and pool.used == 96
        second = workflow()
        with borrow(second,True) as other, contact_profile.forward('sam3d','cpu'):
            assert other is mesh and not other.estimator.fov_estimator.calibrated
            assert not other.estimator.fov_estimator.note
        assert moves == [('mesh','cpu'),('camera','cpu'),('mesh','cuda:1'),('camera','cuda:1')]
        close(second)
        result = contact_profile.summary(profiling.pipeline_snapshot())['models']['sam3d']
        assert result['model_loads'] == result['restores'] == 1
        assert result['load_seconds'] >= 0 and loaded == [True]
    assert pool.used == 0 and not pool.parked


def test_different_camera_and_failed_inference_cannot_reuse(rig):
    workflow, _, loaded = rig
    with resident_models.scope(workflow().config):
        for fov,fail in [(False,False),(True,True),(True,False)]:
            w = workflow()
            if fail:
                with pytest.raises(ValueError), borrow(w,fov):
                    raise ValueError('bad frame')
            else:
                with borrow(w,fov):
                    pass
            close(w)
        assert loaded == [False,True,True]


@pytest.mark.parametrize('budget',[0,64])
def test_residency_limits_include_camera(rig,budget):
    workflow, moves, loaded = rig
    cfg = workflow().config
    cfg.data['execution']['cpu_residency_bytes'] = budget
    with resident_models.scope(cfg):
        for _ in range(2):
            w = workflow()
            with borrow(w,True):
                pass
            close(w)
        assert loaded == [True,True] and not moves


def test_unregistered_device_tensors_are_not_retained():
    torch = pytest.importorskip('torch')
    model = torch.nn.Sequential(torch.nn.Linear(2,2))
    camera = torch.nn.Linear(2,2)
    estimator = NS(model=model,fov_estimator=NS(model=camera))
    assert modules(estimator) == [model,camera]
    model[0].temporary = dict(batch=[torch.empty(1,device='meta')])
    assert not modules(estimator)
