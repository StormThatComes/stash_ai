"""One distinct, pose-backed RF crop after a missing instance and failed local retry."""
from hashlib import sha256

import numpy as np

from . import rf_instances
from .mask_cleanup import inside
from .profiling import pipeline_count, pipeline_timing
from .refinement_budget import budget


def digest(mask):
    return sha256(np.packbits(mask, axis=None)).hexdigest()


def retry(state, index, positive, negative, record, previous_roi, trial):
    from .rf_workflow import extract, faces_for
    trace = state.trace[index]
    if (trace.get('first_rejection') != 'no_person_instances' or index in state.matches
            or trial.get('kind') != 'kim_supported' or 'face_crop' in trial
            or trial.get('result') not in ('no_match', 'shared_foreground')):
        return

    def stop(reason):
        trial['face_crop'] = reason
        pipeline_count('rf_kim_face_crop_' + reason)

    if trial.get('peer_result') in ('contested','negative','negative_prompt_veto','budget'):
        return stop('peer_veto')
    face = getattr(state, 'kim_faces', {}).get(index)
    own = set(record.get('support_indices', ()))
    if (face is None or 'first_pass_pixels' not in record or not own.intersection((5,6))
            or len(own.intersection((5,6,11,12))) < 2):
        return stop('insufficient_support')
    if any(i != index and i not in state.matches for i in range(len(state.bounds))):
        return stop('unresolved_peer')
    l, t, r, b = state.bounds[index]
    x, y, w, h = face.box
    center = [int(x+w/2), int(y+h/2)]
    if not (w > 0 and h > 0 and l <= center[0] < r and t <= center[1] < b):
        return stop('invalid_face')
    anchors = np.asarray(record['first_pass_pixels'])[sorted(own)]
    required = np.vstack((positive, anchors, center))
    if (not np.isfinite(required).all() or (required < [l,t]).any() or (required >= [r,b]).any()
            or any(inside(p.mask, required).any() for p in state.matches.values())):
        return stop('contested')
    # A smaller field of view must preserve every own prompt, the assigned
    # face and measured support. Never enlarge the original detection.
    padding = max(4, round(max(w,h)*.75))
    lo = np.floor(np.minimum(required.min(axis=0), [x,y])).astype(int) - padding
    hi = np.ceil(np.maximum(required.max(axis=0)+1, [x+w,y+h])).astype(int) + padding
    roi = [int(v) for v in (max(l,lo[0]), max(t,lo[1]), min(r,hi[0]), min(b,hi[1]))]
    if not own.intersection((0,1,2)) or not {5,6} <= own:
        return stop('insufficient_head_shoulders')
    if tuple(roi) in getattr(state,'tried_rois',()):
        return stop('repeated_roi')
    if roi in (list(state.bounds[index]), previous_roi, getattr(state,'roi',None),
               getattr(state,'local_rois',{}).get(index)):
        return stop('repeated_roi')
    # No proposal confined to this ROI could pass the unchanged box IoU gate.
    if (roi[2]-roi[0])*(roi[3]-roi[1])*state.settings['max_box_area_ratio'] < (r-l)*(b-t):
        return stop('insufficient_area')
    faces = faces_for(state.image)
    def in_crop(other):
        a,b,c,d = other.box
        return a < roi[2] and b < roi[3] and a+c > roi[0] and b+d > roi[1]
    if sum(f is face for f in faces) != 1 or any(f is not face and in_crop(f) for f in faces):
        return stop('ambiguous_face')
    if not budget(state.image, state.settings).admit('rf_local', record=record):
        return stop('budget')
    if hasattr(state,'tried_rois'):
        state.tried_rois.add(tuple(roi))
    pipeline_count('rf_kim_face_crop_jobs')
    with pipeline_timing('rf_kim_face_crop'):
        pool = extract(state.workflow, state.image, roi)
        matches, _ = rf_instances.match(state.bounds, pool, state.settings, faces, {index:required})
    proposal = matches.get(index)
    if proposal is None or not inside(proposal.mask, required).all():
        return stop('no_match')
    if (inside(proposal.mask, negative).any()
            or any(np.any(proposal.mask & p.mask) for p in state.matches.values())):
        return stop('overlap')
    trial.update(face_crop='candidate', prior_kind=trial['kind'], prior_result=trial['result'],
                 kind='kim_face_crop', result='pending')
    state.kim_required = required
    return proposal, roi, trial
