"""One disjoint local mask for the only unresolved, face-supported box."""
import numpy as np

from . import rf_instances as instances
from .profiling import pipeline_count, pipeline_timing
from .refinement_budget import budget


def _count(reason):
    pipeline_count('rf_retry_targeted_contact_' + reason)


def _possible(state, box):
    # match() needs enough pixels in the box even at the smallest allowed
    # island size. Any already claimed foreground is forbidden on this route.
    l, t, r, b = box
    free = np.ones((b-t, r-l), dtype=bool)
    for peer in state.matches.values():
        free[peer.mask[t:b, l:r]] = False
    minimum = max(1, state.settings['min_island_pixels'])
    return np.count_nonzero(free) / minimum >= state.settings['rf_min_coverage']


def retry(state, evidence):
    from .rf_workflow import isolated_mask_policy, extract, faces_for
    _count('considered')
    policy = isolated_mask_policy(getattr(state.workflow, 'config', None))
    missing = state.active - state.matches.keys()
    if not policy:
        return _count('skip_policy')
    if len(missing) != 1 or len(state.matches) != len(state.bounds)-1:
        return _count('skip_unresolved_count')
    i = next(iter(missing))
    l, t, r, b = state.bounds[i]
    if min(r-l, b-t) < policy[1]:
        return _count('skip_size')
    if not (0 <= l < r <= state.size[0] and 0 <= t < b <= state.size[1]):
        return _count('skip_bounds')
    faces = faces_for(state.image)
    centers = [(int(x+w/2), int(y+h/2)) for x, y, w, h in (f.box for f in faces)]
    own = [(x, y) for x, y in centers if l <= x < r and t <= y < b and
           not any(p.mask[y, x] for p in state.matches.values())]
    if len(own) != 1:
        return _count('skip_multiple_faces' if own else 'skip_no_free_face')
    roi = instances.roi_for([state.bounds[i]], state.size, state.settings['rf_roi_padding'])
    if roi == [0, 0, *state.size] or roi == state.roi:
        return _count('skip_repeated_roi')
    trace = state.trace[i]['local_retry'] = dict(kind='targeted_contact', result='budget')
    _count('eligible')

    def finish(result):
        trace['result'] = result
        _count(result)

    # Keep the existing deterministic shared allowance for subsequent retries.
    if not _possible(state, state.bounds[i]):
        return finish('insufficient_free_area')
    if not budget(state.image, state.settings).admit('rf_local'):
        return _count('skip_budget')
    x, y = own[0]
    if hasattr(state, 'tried_rois'):
        state.tried_rois.add(tuple(roi))
    _count('jobs')
    with pipeline_timing('rf_retry_targeted_contact'):
        with pipeline_timing('rf_targeted_extract'):
            pool = extract(state.workflow, state.image, roi)
        if not any(proposal.mask[y, x] for proposal in pool):
            return finish('no_face_support')
        # Preserve the full set of rivals and margins whenever any proposal can win.
        with pipeline_timing('rf_targeted_match'):
            matches, margins = instances.match(state.bounds, pool, state.settings, faces, evidence)
    target = matches.get(i)
    if target is None or not target.mask[y, x]:
        return finish('no_face_support')
    if any(np.any(p.mask & target.mask) for p in state.matches.values()):
        return finish('shared_foreground')
    state.matches[i], state.margins[i], state.local_rois[i] = target, margins[i], roi
    finish('matched')
