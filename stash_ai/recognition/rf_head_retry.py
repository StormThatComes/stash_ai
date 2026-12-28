"""Recheck a missing COCO head on the final RF foreground after contact work."""
from contextlib import ExitStack, closing
import math

import numpy as np
from PIL import Image

from .contact_face_evidence import _face_landmarks
from .contact_mask_path import ContactRegion, PAIRED_HEAD_ERROR, anatomical_paths
from .contact_upper_body import _anatomy, _single_shoulder
from .rf_head_support import brackets, confirmed, consistent_hip, decoded, owner, repeated_ears, visible
from .face_pose_points import head_match
from .limb_selection import View
from .mask_cleanup import inside
from .profiling import pipeline_count
from .prompt_recovery import faces_for
from .refinement_budget import budget

TORSO = (5, 6, 11, 12)


def _candidates(row, faces, floors):
    """A competing face vetoes its own mask, not a disjoint person."""
    if len(row) < 4 or not row[3]:
        return
    candidates = []
    # Share each decoded array across all faces in this prediction.
    masks = {}
    for face in faces:
        choice = _candidate(row, face, floors, masks)
        if choice is None:
            continue
        i, _, mask, *_ = choice
        left, top = row[3][i]['bounds'][:2]
        for peer in faces:
            if peer is face:
                continue
            x, y, w, h = peer.box
            if inside(mask, np.asarray([(x+w/2, y+h/2), *peer.landmarks]) - [left, top]).any():
                break
        else:
            candidates.append(choice)
    # When only one job is left, use detector confidence with a spatial tie
    # break. The order of faces or boxes in the batch has no bearing on it.
    yield from sorted(candidates, key=lambda x: (-x[1].score, tuple(x[1].box)))


def _overflow(record):
    skipped = record.get('rf_mask_first_bypass') or {}
    return (skipped.get('reason') == 'instance_limit'
            and 0 < skipped['boxes'] <= skipped['capacity'] and 'rf_pose' not in record)


def _candidate(row, face, floors, masks=None):
    marks = _face_landmarks(face)
    if marks is None or not .85 <= getattr(face, 'score', 0) <= 1.:
        return
    x, y, w, h = face.box
    center = (x+w/2, y+h/2)
    if np.linalg.norm(marks[1]-marks[0]) < max(2., .15*min(w, h)):
        return
    if masks is None:
        masks = {}
    i, rivals = owner(row[3], face, masks)
    if i is None:
        return
    record = row[3][i]
    trace = record.get('rf_pose') or {}
    if (record.get('status') != 'masked' or not record.get('mask_valid') or not record.get('overlap_mask')
            or not (trace.get('variants') or _overflow(record)) or trace.get('pose_ownership') or trace.get('copied_core')
            or trace.get('merged_signal') or trace.get('contact_signals')
            or record.get('point_exclusions', {}).get('near_peer', 0) & 7
            or record.get('rf_limb_check', {}).get('result') == 'unresolved'
            or any(record.get(k) for k in ('pose_ownership_blocked', 'mask_conflict', 'foreign_prompt_hits',
                'joint_ownership_withheld', 'withheld_rival_joints', 'mask_ownership_withheld',
                'temporal_prompts', 'face_prompt', 'rf_local_score', 'rf_recovered_score'))):
        return
    box = record['bounds']
    l,t,r,b = box
    if not (l <= x and t <= y and x+w <= r and y+h <= b):
        return
    base = View(row[:3], i)
    if visible(base, box, floors)[:3].any():
        return
    original = base.supported(box, floors, None, ())
    # Ears can identify a nearer, back-facing person even in one connected mask.
    if any(math.dist(base.points[k], center) > .85*max(w,h) for k in (3,4) if original[k]):
        return
    mask = decoded(record, i, masks)
    if (not inside(mask, np.vstack((center, marks)) - [l,t]).all()
            or mask[math.floor(y)-t:math.ceil(y+h)-t,math.floor(x)-l:math.ceil(x+w)-l].mean() < .80):
        return
    own = original & inside(mask, base.points - [l,t])
    if not own[list(TORSO)].any() or (own[5:].sum() < 3 and not own[5:7].all()):
        return
    if face.score < .9 and (rivals or not brackets(face, base, own) or own[5:].sum() < 3):
        return
    for j, peer in enumerate(row[3]):
        if i == j:
            continue
        other = View(row[:3], j)
        seen = other.supported(peer['bounds'], floors, None, ())
        if inside(mask, other.points[:5][seen[:5]] - [l,t]).any():
            return
    return i, face, mask, own, rivals, floors


def _validate(face, mask, box, base, own, trial, floors, rivals=(), *, context=None):
    """Require independent landmarks, a repeated torso and a short foreground path."""
    measured = trial.supported(box, floors, None, ())
    foreground = inside(mask, trial.points - box[:2])
    if (measured[:3] & ~foreground[:3]).any():
        return 'head_mismatch', []
    measured &= foreground
    shoulders = np.flatnonzero(measured[5:7]) + 5
    single = len(shoulders) == 1
    eyes_only = not measured[0]
    scale = min(face.box[2:])
    ears = (context is not None and not rivals
            and repeated_ears(face, base, trial, own, measured, scale))
    lower = face.score < .9
    if lower and not (ears and measured[:3].all()):
        return 'weak_pose', []
    if (not len(shoulders) or measured[:3].sum() < 2
            or single and not (measured[:3].all() and own[shoulders[0]])
            or eyes_only and (trial.scores[0] > floors['min_keypoint_score']
                              or not own[5:7].all() or (own[5:].sum() < 3 and not ears))
            or (rivals or own[5:].sum() < 3) and not eyes_only and not measured[:3].all()):
        return 'weak_pose', []
    close = np.linalg.norm(trial.points - base.points, axis=1) <= max(3., .35*scale)
    stable = np.flatnonzero(own & measured & close)
    # Require two spatially distinct body anchors. Missing shoulders need
    # additional support from the original lower body or arms.
    anchors = stable[stable >= 5]
    # A weak hip can lose confidence after rotation without moving.
    # Require two other limb measurements in addition to both shoulders.
    # Never promote the weak joint or let it outweigh a competing location.
    missing = [k for k in TORSO if own[k] and not measured[k]]
    if missing:
        if (context is None or len(missing) != 1 or missing[0] < 11
                or not {5, 6}.issubset(anchors) or (anchors <= 12).sum() < 4
                or not foreground[missing[0]] or visible(trial, box, floors)[missing[0]]):
            return 'torso_drift', []
    moved = [k for k in TORSO if own[k] and not close[k]]
    if moved:
        if (len(moved) != 1 or moved[0] < 11 or missing or lower or not ears
                or not measured[:3].all()
                or not consistent_hip(box, mask, base, trial, anchors, moved[0], scale)):
            return 'torso_drift', []
    extra = single or lower or (eyes_only and not ears) or not own[5:7].any()
    if (len(anchors) < (3 if extra else 2)
            or np.linalg.norm(np.ptp(base.points[anchors], axis=0)) < .35*scale):
        return 'torso_drift', []
    points = {k:trial.points[k] for k in np.flatnonzero(measured)}
    joints = np.flatnonzero(measured[:3]).tolist()
    matches, error, independent = head_match(face, points, PAIRED_HEAD_ERROR)
    if not independent or len(matches) != len(joints) or error > PAIRED_HEAD_ERROR:
        return 'head_mismatch', []
    head = trial.points[joints].mean(axis=0)
    for k in TORSO:
        if own[k]:
            points[k] = base.points[k]
    neck = []
    if single:
        marks = _face_landmarks(face)
        axis = (marks[:2].mean(axis=0), marks[3:].mean(axis=0))
        anatomy, reason = _single_shoulder(points, head, scale, axis)
        if reason != 'confirmed':
            return 'anatomy', []
        neck = [anatomy['face_base'], anatomy['neck_probe']]
    elif _anatomy(points, head, scale)[1] != 'confirmed':
        return 'anatomy', []
    x,y,w,h = face.box
    support = [points[k] for k in shoulders]
    targets = [(x+w/2, y+h/2), *face.landmarks, *trial.points[joints], *support]
    if lower or moved or (eyes_only and len(anchors) < 3):
        row, index, _, _ = context
        if row[3][index].get('point_exclusions', {}).get('near_peer', 0) & 24:
            return 'ownership_unconfirmed', []
        targets.extend([*base.points[3:5], *trial.points[3:5]])
    region = ContactRegion(face.box, anatomical_paths(head, support, targets, neck))
    if any(any(region.mask_hits(bounds, pixels)) for bounds, pixels in rivals):
        return 'peer_mask_contact', []
    part = region.component(box, mask, head)
    if part is None or not all(part.contains(p) for p in targets + neck):
        return 'disconnected', []
    if context is not None:
        row, index, faces, output = context
        bypass = _overflow(row[3][index])
        if bypass and len(joints) != 3:
            return 'weak_pose', []
        if (lower or moved or missing or bypass or rivals or single or eyes_only or own[5:].sum() < 3):
            if not confirmed(row, index, face, faces, trial, joints, own, output):
                return 'ownership_unconfirmed', []
    return 'measured', joints


def _apply(row, candidate, trial, floors, source, angle, faces):
    i, face, mask, own, rivals, output = candidate
    record = row[3][i]
    result, joints = _validate(face, mask, record['bounds'], View(row[:3], i), own, trial, floors,
                               rivals, context=(row, i, faces, output))
    trace = record['rf_mask_first_bypass'] if _overflow(record) else record['rf_pose']
    trace['head_retry'] = dict(result=result, source=source, angle=angle, joints=joints)
    if not joints:
        return False
    # Copy the measured head only. Never copy a face or a temporal prompt.
    trial.copy_into((row[0][i], row[1][i], {k:v[i] for k,v in row[2].items()}), joints)
    pipeline_count('rf_head_retry_' + source)
    return True


def recover_heads(workflow, window, rows):
    from .rf_rotation import rotated_many
    s = workflow.settings
    output = dict(workflow.refined.joint_quality)
    if workflow.config is not None:
        output['min_visibility'] = workflow.config.data['sapiensid']['pose']['pmpose_visibility_threshold']
    floors = {k:max(s[k], output[k]) for k in ('min_keypoint_score', 'min_presence', 'min_visibility')}
    floors['min_visibility'] = max(.5, floors['min_visibility'])
    pending = []
    for (image, _), row in zip(window, rows, strict=True):
        faces = faces_for(image)
        if not faces:
            continue
        for candidate in _candidates(row, faces, output):
            i, face, mask, *_ = candidate
            record = row[3][i]
            if _overflow(record):
                trace = record['rf_mask_first_bypass']
            else:
                trace = record['rf_pose']
                state = getattr(image, '_rf_state', None)
                if state is None:
                    continue
                index = next((k for k,t in enumerate(state.trace) if t is trace), None)
                if index is None:
                    continue
                if any(_apply(row, candidate, trial, floors, 'rotation', angle, faces)
                       for angle, trial in state.head_views.get(index, ())):
                    continue
            if not s.get('rf_contact_recovery'):
                continue
            if not budget(image, s).admit('rf_head_retry'):
                if retry := trace.get('head_retry'):
                    retry['crop_skipped'] = 'budget'
                else:
                    trace['head_retry'] = dict(result='budget')
                continue
            # Eye direction only chooses a roll. The estimator sees RGB pixels
            # from the final owned crop, without landmark or temporal prompts.
            dx, dy = np.subtract(face.landmarks[1], face.landmarks[0])
            angle = round(math.degrees(math.atan2(dy, dx)))
            pending.append((image, row, candidate, angle, faces))
    while pending:
        # Keep the number of unrotated RGB crops bounded as well. A single
        # crowded frame can now produce multiple jobs in the same window.
        requests, jobs, charge = [], [], 0
        with ExitStack() as stack:
            for image, row, candidate, angle, faces in pending:
                i, _, mask, *_ = candidate
                record = row[3][i]
                l,t,r,b = record['bounds']
                size = 4 * (r-l) * (b-t)
                if requests and charge + size > workflow.refined.queue_bytes:
                    break
                charge += size
                with image.crop((l,t,r,b)) as crop:
                    view = stack.enter_context(closing(crop.convert('RGB')))
                with Image.fromarray(~mask) as padding:
                    view.paste('white', mask=padding)
                requests.append((view, (0,0,r-l,b-t), angle))
                jobs.append((row, candidate, angle, [l,t], faces))
            results = rotated_many(workflow.refined.pose, requests, workflow.refined.queue_bytes)
            for (row, candidate, angle, offset, faces), result in zip(jobs, results, strict=True):
                valid = (result[0] >= 0).all(axis=2)
                result[0][valid] += offset
                _apply(row, candidate, View(result), floors, 'crop', angle, faces)
            del pending[:len(jobs)]
