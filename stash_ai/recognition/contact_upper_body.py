"""Rotation-independent face ownership for a partial or profile body.

The mask corroborates original anatomy; it never supplies a missing keypoint.
Only the head/shoulder region participates in competition, so contact at a knee
or hip does not make an otherwise exclusive head ambiguous.
"""
import math
import numpy as np
from . import contact_mask_path
from .face_pose_points import head_match, point_conflicts, pose_points
from .mask_usage import uses, contact_disabled_settings

from .contact_face_evidence import (LIMITS as FULL_LIMITS, EXCLUSIVE_HEAD, FACE_BASE_TORSO, SHOULDER_HIP_MASK, _coverage,
                                    _face_landmarks, _mask, _torso, competing_face, peer_evidence, peer_veto)

LIMITS = dict(ear_distance_min=.10, ear_distance_max=1.25, min_shoulder_pixels=6.,
              shoulder_face_ratio_min=.25, shoulder_face_ratio_max=4.,
              neck_distance_min=.10, neck_distance_max=1.5, head_lateral_max=.85,
              neck_normal_min=.10, mask_support=.90,
              corridor_radius=.06, corridor_step=.04, mask_gap=.08,
              single_shoulder_distance_min=.25, single_shoulder_distance_max=2.25,
              single_shoulder_projection_min=-.25, single_shoulder_projection_max=2.,
              single_shoulder_lateral_max=1.75, face_axis_min=.10)


def _excluded(person, accepted):
    details = person.get('pose_refinement', {})
    borrowed = {i:'temporal_prompt' for i, _ in details.get('temporal_prompts', ())}
    if details.get('face_prompt'):
        borrowed[details['face_prompt'][0]] = 'face_prompt'
    raw = person.get('keypoints', ())
    visibility = person.get('keypoint_visibility')
    conflicts = point_conflicts(person)
    result = []
    for i in range(7):
        if i in accepted:
            continue
        reason = ('missing_or_invalid' if i >= len(raw) or len(raw[i]) != 2
                  or not all(math.isfinite(v) and v >= 0 for v in raw[i]) else
                  borrowed[i] if i in borrowed else
                  conflicts[i] if i in conflicts else
                  'occluded' if visibility is not None and (i >= len(visibility) or not math.isfinite(visibility[i]) or visibility[i] < .5)
                  else 'outside_box')
        result.append(dict(point=i, reason=reason))
    return result


def _single_shoulder(points, head, scale, face_axis):
    if face_axis is None:
        return None, 'single_shoulder_landmarks_unavailable'
    index = next(i for i in (5, 6) if i in points)
    shoulder = points[index]
    # Use measured face orientation instead of screen-up or an invented shoulder
    # midpoint. This keeps the test invariant under camera/whole-body rotation.
    eye_center, face_base = face_axis
    axis = face_base - eye_center
    length = float(np.linalg.norm(axis))
    if length < max(2., scale*LIMITS['face_axis_min']):
        return None, 'single_shoulder_face_axis_unavailable'
    delta = shoulder-head
    projection = float(delta @ axis/length/scale)
    lateral = float(np.linalg.norm(delta-projection*scale*axis/length))/scale
    distance = float(np.linalg.norm(delta))/scale
    # Probe down the face axis, then across to the measured shoulder. A direct
    # diagonal can cut through background beside a narrow neck. This bend is
    # only a mask sampling location, never a synthesized pose keypoint.
    neck_probe = face_base+axis/length*max(0., float((shoulder-face_base) @ axis/length))
    result = dict(head=head, shoulder=shoulder, face_base=face_base, neck_probe=neck_probe,
                  scale=scale, shoulder_mode='single',
                  neck_distance=distance, head_lateral=lateral, head_projection=projection)
    if not (LIMITS['single_shoulder_distance_min'] <= distance <= LIMITS['single_shoulder_distance_max']
            and LIMITS['single_shoulder_projection_min'] <= projection <= LIMITS['single_shoulder_projection_max']
            and lateral <= LIMITS['single_shoulder_lateral_max']):
        return result, 'head_shoulder_mismatch'
    hips = [points[i] for i in (11, 12) if i in points]
    if hips:
        hip = points.get(index+6, np.mean(hips, axis=0))
        torso_axis = shoulder-hip
        torso_length = float(np.linalg.norm(torso_axis))
        if torso_length < FULL_LIMITS['min_torso_pixels']:
            return result, 'head_torso_mismatch'
        above = head-shoulder
        forward = float(above @ torso_axis/torso_length**2)
        offset = float(np.linalg.norm(above-forward*torso_axis))
        if not (FULL_LIMITS['head_projection_min'] <= forward <= FULL_LIMITS['head_projection_max']
                and offset <= FULL_LIMITS['head_lateral_ratio']*max(torso_length, scale)):
            return result, 'head_torso_mismatch'
    return result, 'confirmed'


def _anatomy(points, head, scale, *, landmarks=None):
    if head is None or not all(i in points for i in (5, 6)):
        return None, 'insufficient_shoulder_points'
    across = points[6]-points[5]
    width = float(np.linalg.norm(across))
    if width < LIMITS['min_shoulder_pixels'] or not (
            LIMITS['shoulder_face_ratio_min'] <= width/scale <= LIMITS['shoulder_face_ratio_max']):
        return None, 'invalid_shoulder_span'
    shoulder = (points[5]+points[6])/2
    delta = head-shoulder
    unit = max(width, scale)
    lateral = float(delta @ across/width)
    normal = float(np.linalg.norm(delta-lateral*across/width))/unit
    distance = float(np.linalg.norm(delta))/unit
    result = dict(head=head, shoulder=shoulder, width=width, scale=scale,
                  neck_distance=distance, head_lateral=abs(lateral)/unit, neck_normal=normal)
    connected = (LIMITS['neck_distance_min'] <= distance <= LIMITS['neck_distance_max']
                 and abs(lateral)/unit <= LIMITS['head_lateral_max']
                 and normal >= LIMITS['neck_normal_min'])
    if not connected:
        return result, 'head_shoulder_mismatch'
    # Visible hips may contradict the head/shoulder hypothesis; missing hips
    # are allowed, but a measured incompatible torso cannot be ignored.
    if any(i in points for i in (11, 12)):
        torso = _torso(points, head)
        if torso is None:
            return result, 'head_torso_mismatch'
        if not torso['connected']:
            # A tilted face can straddle the lateral limit. Keep the nose/eyes'
            # projection veto. Test the measured mouth midpoint on the same axis.
            if (landmarks is not None
                    and FULL_LIMITS['head_projection_min'] <= torso['head_projection'] <= FULL_LIMITS['head_projection_max']
                    and math.dist(landmarks[3], landmarks[4]) >= 1):
                base = _torso(points, np.mean(landmarks[3:5], axis=0))
                result['face_base_torso'] = dict(
                    hip_points=[i for i in (11, 12) if i in points],
                    head_lateral=base['head_lateral'], head_lateral_limit=base['head_lateral_limit'],
                    head_projection=base['head_projection'], connected=base['connected'])
            return result, 'head_torso_mismatch'
    return result, 'confirmed'


def _corridor(a, b, scale):
    delta = b-a
    length = float(np.linalg.norm(delta))
    perpendicular = np.array([-delta[1], delta[0]])/max(length, 1.)
    steps = max(2, math.ceil(length/max(1., scale*LIMITS['corridor_step'])))
    center = np.linspace(a, b, steps+1)
    # Three thin lines test a neck/shoulder corridor, not isolated prompt dots.
    radius = max(1., scale*LIMITS['corridor_radius'])
    return [center+offset*perpendicular for offset in (-radius, 0., radius)]


def _samples(points, head_points, anatomy):
    shoulders = [points[i] for i in (5, 6) if i in points]
    core = [points[i] for i in head_points]+shoulders
    head, shoulder, scale = anatomy['head'], anatomy['shoulder'], anatomy['scale']
    if anatomy.get('shoulder_mode') == 'single':
        face_base, neck = anatomy['face_base'], anatomy['neck_probe']
        links = [('head to mouth', head, face_base), ('mouth to neck', face_base, neck),
                 ('neck to shoulder', neck, shoulder)]
        core.extend((face_base, neck))
    else:
        links = [('head to shoulder midpoint', head, shoulder),
                 ('left shoulder to midpoint', points[5], shoulder),
                 ('right shoulder to midpoint', points[6], shoulder)]
    names = ('nose', 'left eye', 'right eye', 'left ear', 'right ear')
    links.extend((names[i]+' to head', points[i], head) for i in head_points)
    corridors, segments = [], []
    for name, start, end in links:
        lines = _corridor(start, end, scale)
        corridors.extend(lines)
        segments.extend([name]*len(lines))
    return core, corridors, segments


def _membership(person, mask, points):
    left, top, right, bottom = person['bounds']
    return [bool(mask[int(y-top), int(x-left)]) if left <= x < right and top <= y < bottom else False
            for x, y in points]


def _support(person, mask, core, corridors, scale, *, probes=None, segments=()):
    support = _coverage(person, mask, core)
    coverage = 1.
    gap = 0.
    worst_line = longest_gap = None
    for line_index, line in enumerate(corridors):
        membership = _membership(person, mask, line)
        hits = sum(membership)
        fraction = hits/len(membership)
        if worst_line is None or fraction < coverage:
            worst_line = line
            if probes is not None:
                probes.update(worst_segment=segments[line_index], hits=hits, samples=len(membership))
            coverage = fraction
        step = float(np.linalg.norm(line[1]-line[0]))
        run = 0
        for index, inside in enumerate(membership):
            run = 0 if inside else run+1
            length = run*step/scale
            if length > gap:
                gap = length
                if probes is not None:
                    probes['gap_segment'] = segments[line_index]
                    longest_gap = (line[index-run+1], line[index])
    if probes is not None:
        probes['worst_line'] = worst_line[[0, -1]].tolist()
        probes['longest_gap'] = [p.tolist() for p in longest_gap] if longest_gap else None
    return dict(anatomy_support=support, corridor_support=coverage, max_gap=gap,
                confirmed=support >= LIMITS['mask_support'] and coverage >= LIMITS['mask_support']
                and gap <= LIMITS['mask_gap'])


def _shoulder_hip_path(face, person, people, points, landmarks, region, mask, mask_cache):
    shoulders = [points[5], points[6]]
    inside = _membership(person, mask, shoulders)
    if sum(inside) != 1:
        return dict(reason='need_one_shoulder_inside_mask')
    index = 5 + inside.index(True)
    hip_index = index + 6
    result = dict(shoulder_point=index, hip_point=hip_index)
    if hip_index not in points:
        return dict(result, reason='same_side_hip_unavailable')

    head_points = [points[i] for i in (0, 1, 2)]
    torso_points = {i: points[i] for i in (5, 6, hip_index)}
    anatomy = _torso(torso_points, np.mean(head_points, axis=0))
    if anatomy is None or not anatomy['connected']:
        return dict(result, reason='same_side_hip_mismatch')

    # Verify the neck before extending the search into the torso. A detour
    # through the lower body cannot bridge a break between the face and neck.
    middle = np.mean(shoulders, axis=0)
    head_part = region.component(person['bounds'], mask, points[index])
    targets = [middle, *head_points, *landmarks]
    if head_part is None or not all(head_part.contains(p) for p in targets):
        return dict(result, reason='disconnected_face_neck_shoulder')

    hip = points[hip_index]
    torso = contact_mask_path.ContactRegion(face.box, [[middle, hip]])
    excluded = []
    for peer in people:
        if peer is person:
            continue
        if torso.intersects_box(peer['bounds']):
            other = _mask(peer, mask_cache)
            if other is not None:
                excluded.append((peer['bounds'], other[0]))
    part = torso.component(person['bounds'], mask, middle, excluded_masks=excluded)
    if part is None or not part.contains(hip):
        return dict(result, reason='disconnected_same_side_hip')
    return dict(result, reason='confirmed')


def _distinct_pairs(aligned):
    return all(math.dist(a[1], b[1]) >= 1 and math.dist(a[2], b[2]) >= 1
               for i, a in enumerate(aligned) for b in aligned[i+1:])


def _head_connection(person, mask, points, landmarks, scale):
    """Require the measured head and a distant limb or hip on the same foreground."""
    import cv2
    probes = [points[k] for k in (0, 1, 2)] + list(landmarks)
    if not all(_membership(person, mask, probes)):
        return False
    remote = [points[k] for k in (7, 8, 11, 12) if k in points and math.dist(points[k], points[0]) >= scale]
    if not remote:
        return False
    left, top = person['bounds'][:2]
    _, components = cv2.connectedComponents(np.asarray(mask, dtype=np.uint8), connectivity=8)
    def label(point):
        return components[int(point[1] - top), int(point[0] - left)]
    target = label(points[0])
    return bool(target and all(label(p) == target for p in probes) and any(label(p) == target for p in remote))


def measure(face, person, people, *, faces=(), mask_cache, head_error=FULL_LIMITS['head_error'],
            full_body_reason=None):
    points = pose_points(person)
    aligned, error, independent = head_match(face, points, head_error)
    indices = [i for i, _, _ in aligned]
    result = dict(confirmed=False, reason='insufficient_head_points', head_points=indices,
                  ear_points=[], shoulder_points=[i for i in (5, 6) if i in points],
                  excluded_points=_excluded(person, points), thresholds=dict(LIMITS), peers=[], checks={},
                  disabled_mask_settings=contact_disabled_settings(person))
    checks = result['checks']
    scale = float(min(face.box[2:]))
    # A corresponding original ear supplements one original eye. It has no
    # face-detector landmark and is checked anatomically, never copied.
    ears = []
    for eye, ear in ((1, 3), (2, 4)):
        if eye not in indices or ear not in points:
            continue
        distance = float(np.linalg.norm(points[ear]-points[eye]))/scale
        x, y, w, h = face.box
        center = np.array([x+w/2, y+h/2])
        valid = (LIMITS['ear_distance_min'] <= distance <= LIMITS['ear_distance_max']
                 and float(np.linalg.norm(points[ear]-center))/scale <= LIMITS['ear_distance_max'])
        result.setdefault('ears', []).append(dict(point=ear, distance=distance, eligible=valid))
        if valid:
            ears.append(ear)
    head_ok = independent or len(indices) == 1 and bool(ears)
    # Contradictory original nose/eye measurements veto either head route.
    checks['head'] = ('head_landmark_mismatch' if error is not None and error > head_error
                      else 'confirmed' if head_ok else 'insufficient_head_points')
    result.update(ear_points=ears, head_mode='nose_eyes' if independent else 'eye_ear', head_error=error)
    head_indices = indices + ([] if independent else ears)
    available = head_indices or [i for i in range(5) if i in points]
    head = np.mean([points[i] for i in available], axis=0) if available else None
    single = len(result['shoulder_points']) == 1
    landmarks = _face_landmarks(face)
    result['shoulder_mode'] = 'single' if single else 'paired'
    own_mask = _mask(person, mask_cache)
    if single and head is not None:
        face_axis = None
        if landmarks is not None:
            face_axis = (np.mean(landmarks[:2], axis=0), np.mean(landmarks[3:5], axis=0))
        elif own_mask is None:
            # Mouth corners are only needed for sampling a mask. The detector's
            # eyes and nose can still orient the shoulder without adding pose votes.
            head_marks = _face_landmarks(face, count=3)
            if head_marks is not None:
                face_axis = (np.mean(head_marks[:2], axis=0), head_marks[2])
        anatomy, checks['shoulders'] = _single_shoulder(points, head, scale, face_axis)
    else:
        anatomy, checks['shoulders'] = _anatomy(points, head, scale, landmarks=landmarks)
    if anatomy is not None:
        result.update({k:anatomy[k] for k in ('neck_distance', 'head_lateral', 'neck_normal', 'head_projection', 'face_base_torso')
                       if k in anatomy})
    result['mask_available'] = own_mask is not None
    checks['mask'] = ('mask_conflict' if person.get('pose_refinement', {}).get('mask_conflict') else
                      'masks_disabled' if not uses(person,'contact_confirmation') else
                      'masks_unavailable_or_invalid' if own_mask is None else 'geometry_unavailable')
    shoulders = [points[i] for i in result['shoulder_points']]
    paths = []
    if anatomy is not None and available:
        neck = [anatomy['face_base'], anatomy['neck_probe']] if single else []
        targets = landmarks if landmarks is not None else [target for _, _, target in aligned]
        head_points = [points[i] for i in available]
        paths = contact_mask_path.anatomical_paths(head, shoulders, head_points + list(targets), neck)
        if own_mask is not None:
            core, corridors, segments = _samples(points, available, anatomy)
            core.extend(target for _, _, target in aligned)
            probes = {}
            result['mask'] = _support(person, own_mask[0], core, corridors, scale, probes=probes, segments=segments)
            checks['mask'] = 'confirmed' if result['mask']['confirmed'] else 'mask_upper_body_gap'
            displayed = landmarks if landmarks is not None else []
            inside = _membership(person, own_mask[0], displayed)
            probes.update(landmarks=[list(p) for p in displayed], inside=inside)
            result['mask_probes'] = probes
            if single:
                support = sum(inside)/len(inside)
                result['face_landmark_mask_support'] = support
                checks['face_landmark_mask'] = 'confirmed' if support == 1. else 'face_landmarks_outside_mask'
    # Retain this evidence only for the final non-training attachment check.
    # Do not mark the original torso or shoulder geometry as confirmed.
    if (checks['shoulders'] == 'insufficient_shoulder_points' and not shoulders
            and own_mask is not None and checks['mask'] == 'geometry_unavailable'
            and indices == [0,1,2] and error is not None and error <= .08
            and landmarks is not None and len(landmarks) == 5 and _distinct_pairs(aligned)
            and any(other is face for other in faces)):
        result['head_mask_connected'] = _head_connection(person, own_mask[0], points, landmarks, scale)
    rival = competing_face(face, faces, points, error, head_error, profile=not independent)
    checks['faces'] = 'competing_face_claim' if rival is not None else 'confirmed'
    if rival is not None:
        result['competing_face'] = rival
    region = contact_mask_path.ContactRegion(face.box, paths)
    peers = result['peers'] = peer_evidence(region, person, people, mask_cache, face, error, head_error)
    if paths and shoulders and own_mask is not None and landmarks is not None and indices == [0,1,2]:
        head_local = [points[i] for i in indices]
        def connected(subject, mask, targets):
            return contact_mask_path.connected_path(subject,mask,region,scale,head_local,targets,landmarks)['reason']=='confirmed'
        if connected(person,own_mask[0],shoulders):
            result['local_path'] = 'exclusive'
            for peer in people:
                if peer is person:
                    continue
                other = pose_points(peer)
                targets = [other[k] for k in (5,6) if k in other]
                mask = _mask(peer,mask_cache)
                if mask is None or not targets:
                    result['local_path'] = 'unmeasured_peer'
                elif any(connected(peer,mask[0],[target]) for target in targets):
                    result['local_path'] = 'competing_path'
                    break
    if veto := peer_veto(peers):
        result['reason'] = veto
        return result
    if rival is not None:
        result['reason'] = 'competing_face_claim'
        return result

    failures = [value for value in checks.values() if value != 'confirmed']
    result.update(confirmed=not failures, reason=failures[0] if failures else
                  'same_frame_single_shoulder' if single else 'same_frame_upper_body')
    if failures in (['masks_unavailable_or_invalid'], ['masks_disabled']):
        # The complete cue inventory was checked for competing face and pose heads.
        # Missing foreground measurements carry no evidence of another owner.
        if not independent or not _distinct_pairs(aligned):
            reason = 'need_two_distinct_head_points'
        elif not any(other is face for other in faces):
            reason = 'cue_faces_unavailable'
        else:
            reason = 'confirmed'
            result.update(confirmed=True, reason=EXCLUSIVE_HEAD)
        if reason != 'confirmed':
            result['reason'] = reason
        result['exclusive_head'] = dict(reason=reason, head_error_limit=head_error)
        return result
    if not failures or own_mask is None or indices != [0, 1, 2] or not peers:
        return result
    face_base = (checks['shoulders'] == 'head_torso_mismatch' and checks['mask'] == 'confirmed'
                 and result.get('face_base_torso', {}).get('connected', False)
                 and all(result['mask_probes']['inside']))
    if checks['shoulders'] != 'confirmed' and not face_base:
        return result
    limit = min(head_error, contact_mask_path.HEAD_ERROR if single or face_base else contact_mask_path.PAIRED_HEAD_ERROR)
    if (error > limit or checks['head'] != 'confirmed'
            or checks['faces'] != 'confirmed' or landmarks is None
            or not _distinct_pairs(aligned)):
        return result
    path = contact_mask_path.connected_path(person, own_mask[0], region, scale, [points[i] for i in indices],
                                            shoulders, landmarks)
    result['connected_path'] = dict(path, head_error_limit=limit, scope='candidate_mask')
    if face_base:
        result['connected_path']['all_landmarks_required'] = True
    if path['reason'] == 'confirmed':
        reason = 'same_frame_single_shoulder_connected_mask' if single else 'same_frame_paired_shoulders_connected_mask'
        result.update(confirmed=True, reason=FACE_BASE_TORSO if face_base else reason)
    elif (full_body_reason == 'disconnected_head_shoulder' and not single and checks['shoulders'] == 'confirmed'
          and path['reason'] == 'disconnected_head_shoulder'
          and checks['mask'] == 'mask_upper_body_gap' and all(result['mask_probes']['inside'])):
        limit = min(head_error, contact_mask_path.HEAD_ERROR)
        if error > limit:
            recovery = dict(reason='head_landmark_mismatch')
        else:
            recovery = _shoulder_hip_path(face, person, people, points, landmarks, region,
                                          own_mask[0], mask_cache)
        result['shoulder_hip_path'] = dict(recovery, head_error_limit=limit)
        if recovery['reason'] == 'confirmed':
            result.update(confirmed=True, reason=SHOULDER_HIP_MASK)
    return result
