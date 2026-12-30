"""Cache CPU contact evidence before model acquisition, never the final mask owner."""
from . import inference_cache
from .profiling import pipeline_timing


def cacheable(image):
    if inference_cache.current() is None:
        return False
    from .detection_phases import active
    from .pose_deduplication_audit import active as auditing
    return active(image) is None and not auditing(image) and not hasattr(image, '_tuner_mask_replay')


def one(name, contract, inputs, compute):
    return inference_cache.many('contact_' + name, contract, [inputs], lambda _: [compute()])[0]


def fit(state, boxes, masks, poses, confidence, report, *, allowance, reserve, suspect, fov, ranked):
    from . import rf_contact_mesh as mesh, rf_mesh_review as review
    from . import sam_3d_body_assets as assets, sam_3d_body_fov as camera
    from .config import plain

    workflow = state.workflow
    image = state.image
    # Rebuild current neighbour and RGB references even on a hit. They may
    # consume a retry slot, and a previous cue's ranking is not transferable.
    context = review.references(state, boxes, poses, confidence, report, reserve) if ranked else None
    used = allowance.used.copy()
    inferred = False

    def compute():
        nonlocal inferred
        inferred = True
        if workflow.contact_mesh is None:
            with pipeline_timing('contact_sam3d_load'):
                workflow.contact_mesh = mesh.Mesh(workflow.config, workflow.device, estimate_fov=fov)
        model = workflow.contact_mesh
        details = {}
        if ranked:
            result = review.review(state, boxes, poses, masks, details, context, reserve=reserve, suspect=suspect)
        else:
            options = {} if masks is None else dict(masks=masks)
            result = mesh.exclusive(model.predict(image, boxes, **options), len(boxes))
        estimator = getattr(model, 'estimator', None)
        calibrated = bool(fov and getattr(getattr(estimator, 'fov_estimator', None), 'calibrated', False))
        jobs = {k: v - used.get(k, 0) for k, v in allowance.used.items() if v > used.get(k, 0)}
        return result, details, getattr(state, 'mesh_alternatives', None), calibrated, jobs

    if cacheable(image):
        settings = plain(state.settings)
        # Trigger selection runs before this cache. Neither switch changes a requested fit.
        settings.pop('rf_contact_mesh_preview', None)
        settings.pop('rf_contact_mesh_trigger', None)
        contract = ('fit-v1', assets.REVISION, assets.SOURCES, camera.SOURCE, camera.WEIGHTS,
                    str(workflow.device), settings)
        # Integer-keyed reference maps contain arrays. Hash them as ordered
        # input tuples so dtype, shape, precision and missing entries all matter.
        references = None
        if ranked:
            refs, temporal, checked = context
            references = (sorted(refs.items()), [(i, sorted(row.items())) for i, row in sorted(temporal.items())], checked)
        inputs = (image, boxes, masks, poses, confidence, references, getattr(state, 'part_labels', None),
                  bool(suspect), allowance.remaining, reserve, bool(ranked), bool(fov))
        value = one('sam3d', contract, inputs, compute)
    else:
        value = compute()
    planes, details, alternatives, calibrated, jobs = value
    if not inferred:
        # Match the cold run's adaptive comparison and correction charges.
        for key, amount in jobs.items():
            if key not in ('rf_mesh_compare', 'rf_mesh_prompt') or not allowance.admit(key, amount):
                raise ValueError('Unexpected cached contact retry budget.')
        if alternatives is not None:
            state.mesh_alternatives = alternatives
    report.update(details)
    if fov:
        report['fov_used'] = state.mesh_fov_used = calibrated
    return planes
