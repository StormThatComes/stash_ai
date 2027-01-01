"""One lazy SAM 3D lease per workflow, with run-scoped CPU residency."""
from contextlib import contextmanager

from .profiling import pipeline_count, pipeline_timing


def _device_state(value, depth=0):
    """Plain tensor attributes do not follow Module.to(), including aliases."""
    import torch
    if isinstance(value, torch.Tensor):
        return value.device.type != 'cpu'
    if isinstance(value,(list,tuple,dict)):
        if depth >= 6:
            return True
        items = value.values() if isinstance(value,dict) else value
        return any(_device_state(v, depth+1) for v in items)
    return False


def release_batch(estimator):
    """Discard only the pinned estimator's per-forward person mask on return."""
    model = getattr(estimator, 'model', None)
    if not callable(getattr(model, '_initialize_batch', None)):
        return
    # Both process_one_image and shared() call _initialize_batch before the
    # next forward. Its mask is a plain attribute, so Module.to cannot park it.
    # Do not touch registered buffers, parameters or aliases to the same tensor.
    mask = vars(model).get('_person_valid')
    if mask is None:
        return
    import torch
    if isinstance(mask, torch.Tensor) and mask.dtype == torch.bool and not mask.requires_grad:
        model._person_valid = None
        pipeline_count('contact_sam3d_batch_masks_released')


def modules(estimator):
    camera = getattr(estimator,'fov_estimator',None)
    owners = [estimator] if camera is None else [estimator,camera]
    roots = [getattr(owner,'model',None) for owner in owners]
    if any(not callable(getattr(m,'modules',None)) for m in roots):
        return []
    for owner in owners:
        if any(_device_state(v) for k,v in vars(owner).items() if k not in ('model','fov_estimator')):
            pipeline_count('contact_sam3d_unsafe_residency')
            pipeline_count('contact_sam3d_unsafe_estimator')
            return []
    for root in roots:
        for module in root.modules():
            if any(_device_state(v) for k,v in vars(module).items()
                   if k not in ('_parameters','_buffers','_modules')):
                pipeline_count('contact_sam3d_unsafe_residency')
                pipeline_count('contact_sam3d_unsafe_module')
                return []
    return roots


@contextmanager
def borrow(workflow, fov):
    from . import rf_contact_mesh, resident_models, sam_3d_body_assets as assets, sam_3d_body_fov as camera

    def load():
        with pipeline_timing('contact_sam3d_load'):
            return rf_contact_mesh.Mesh(workflow.config,workflow.device,estimate_fov=fov)

    stage = getattr(workflow,'_contact_stage',None)
    pool = resident_models.current()
    if workflow.contact_mesh is None and stage is None and pool is not None and pool.limit:
        key = ('contact_sam3d', str(workflow.config.model_dir), str(workflow.device),
               assets.REVISION, tuple(sorted(assets.SOURCES.items())),
               bool(fov), camera.SOURCE if fov else None, camera.WEIGHTS if fov else None)
        stage = workflow._contact_stage = resident_models.Stage(key,load,workflow.device)
    if stage is None:
        if workflow.contact_mesh is None:
            workflow.contact_mesh = load()
        yield workflow.contact_mesh
        return
    restoring = stage.model is None and stage.key in stage.pool.parked
    with stage.borrow() as model:
        # Ranking and shared-backbone prompts need the actual estimator.
        workflow.contact_mesh = model
        if restoring:
            pipeline_count('contact_sam3d_restores')
        yield model


def close(workflow):
    from .resident_models import release
    stage = getattr(workflow,'_contact_stage',None)
    model, workflow.contact_mesh = workflow.contact_mesh, None
    if stage is None:
        release(model)
        return
    workflow._contact_stage = None
    if model is not None and not stage.failed:
        camera = getattr(getattr(model,'estimator',None),'fov_estimator',None)
        if camera is not None:
            camera.note = ''
            camera.calibrated = False
    stage.close()
