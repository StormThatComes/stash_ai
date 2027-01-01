"""Separate model forwards, retry units and direct final mask choices."""
from contextlib import contextmanager
import time

from . import profiling

BUDGET = {
    'rtmo': ('rf_contact_rtmo', 'rf_contact_rtmo_crop', 'rf_mesh_rgb'),
    'parts': ('rf_contact_parts',),
    'sam3d': ('rf_contact_mesh', 'rf_mesh_compare', 'rf_mesh_prompt'),
    'fov': ('rf_contact_mesh_fov',),
}


@contextmanager
def forward(model, device):
    if profiling._pipeline.get() is None and profiling.file_profile.get() is None:
        yield
        return
    name = 'contact_' + model
    with profiling.pipeline_timing(name), profiling.pipeline_cuda_timing(name, device):
        start = time.thread_time_ns()
        try:
            yield
        finally:
            profiling.pipeline_count(name + '_thread_ns', time.thread_time_ns() - start)


def summary(profile):
    """Project only fixed names. Costs belong to the full retained run."""
    if not profile:
        return None
    counts = profile.get('counts') or {}
    cuda = profile.get('cuda') or {}
    result = {}
    for model, jobs in BUDGET.items():
        name = 'contact_' + model
        calls = [(profile.get(k) or {}).get(name, {}) for k in ('stages', 'worker_stages')]
        loads = [(profile.get(k) or {}).get(name+'_load', {}) for k in ('stages', 'worker_stages')]
        gpu = (cuda.get('stages') or {}).get(name, {})
        units = {job: counts.get('refinement_retry_jobs_' + job, 0) for job in jobs}
        if model == 'sam3d':
            units['rf_contact_mesh'] -= counts.get('contact_anny_units', 0)
        hits = counts.get('inference_' + name + '_hits', 0)
        if not any(calls) and not any(loads) and not any(units.values()) and not hits:
            continue
        result[model] = dict(calls=sum(c.get('calls', 0) for c in calls),
            errors=sum(c.get('errors', 0) for c in calls),
            model_loads=sum(c.get('calls', 0) for c in loads),
            load_seconds=sum(c.get('seconds', 0.) for c in loads),
            restores=counts.get(name + '_restores', 0),
            unsafe_residency=counts.get(name + '_unsafe_residency', 0),
            host_seconds=sum(c.get('seconds', 0.) for c in calls),
            thread_cpu_seconds=counts.get(name + '_thread_ns', 0) / 1e9,
            retry_units=sum(units.values()), jobs=units, cache_hits=hits,
            cache_misses=counts.get('inference_' + name + '_misses', 0),
            cuda_samples=gpu.get('samples', 0), cuda_sample_seconds=gpu.get('seconds'),
            cuda_mean_seconds=gpu.get('mean_sample_seconds'),
            allocated_sample_max=gpu.get('allocated_bytes_max'),
            reserved_sample_max=gpu.get('reserved_bytes_max'),
            device_used_sample_max=gpu.get('device_used_bytes_max'),
            process_allocation_peak=gpu.get('process_allocation_peak_bytes'))
        if model == 'sam3d':
            result[model].update({k: counts.get(name + '_' + k, 0) for k in (
                'batch_masks_released', 'unsafe_estimator', 'unsafe_module')})
    if not any('contact_' + m + '_thread_ns' in counts or 'inference_contact_' + m + '_hits' in counts for m in BUDGET):
        return None  # Older runs may have budget counters only.
    return dict(models=result, sample_every=cuda.get('sample_every'),
                pending=cuda.get('pending_samples'), dropped=cuda.get('dropped_samples'))


def changed(ref):
    """Count a direct correction only after final mask ownership is known."""
    selected = ref.get('rf_negative') or {}
    if (not ref.get('mask_valid') or ref.get('mask_conflict') or ref.get('rf_sam')
            or ref.get('reason') == 'shared_mask_pixels' or not selected.get('digest')
            or selected.get('result') != 'applied' or selected.get('query') is None
            or selected['query'] != ref.get('mask_instance') or not selected.get('removed_pixels')):
        return {}
    source = selected.get('source')
    if source in ('rtmo_chain', 'rtmo_island'):
        return {'changed_rtmo': True}
    if source == 'parts':
        return {'changed_parts': True}
    if source == 'mesh':
        generation = ref.get('rf_mesh_generation') or {}
        if generation.get('mesh_backend') == 'sam3d':
            result = {'changed_sam3d': True}
            if generation.get('fov_used'):
                result['changed_fov'] = True
            return result
    return {}
