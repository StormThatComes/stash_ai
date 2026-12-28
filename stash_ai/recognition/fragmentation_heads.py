"""Image-free evidence for a missing same-cue association. Never assign a person."""
from collections import Counter
import json
import math
import zlib

from .pose_refinement_config import retained_head_retry
from .fragmentation_records import obs
from .inspection_runtime import check_cancelled


def _points(person):
    from .face_pose_points import pose_points
    try:
        if len(person.get('keypoints') or ()) == 17 and len(person.get('bounds') or ()) == 4:
            return pose_points(person)
    except (TypeError, ValueError, IndexError, KeyError, OverflowError):
        # A partial legacy record is different from a measured pose with no head.
        return None


def head_trace(person):
    """Distinguish absent measurements, prompt exclusions and the final association inputs."""
    details = person.get('pose_refinement') or {}
    trace = details.get('rf_pose') or {}
    result = {}
    variants = trace.get('variants') or []
    if variants and isinstance(variants, list) and all(isinstance(v, dict) for v in variants):
        supported = [v.get('head') for v in variants]
        if all(type(n) is int and 0 <= n <= 3 for n in supported):
            result.update(initial_head=supported[0], best_head=max(supported))
        result['rotation_trials'] = len(variants)-1
    reserved = trace.get('contact_reserved_jobs')
    if type(reserved) is int and reserved >= 0:
        result['reserved_jobs'] = reserved
    exclusions = details.get('point_exclusions')
    if isinstance(exclusions, dict) and len(details.get('first_pass_pixels') or ()) == 17:
        result['prompt_exclusions'] = {key: bits & 7 for key in
            ('crop','score','presence','visibility','flip','near_peer')
            if type(bits := exclusions.get(key)) is int and bits >= 0 and bits & 7}
    retry = retained_head_retry(details)
    if isinstance(retry, dict) and retry.get('result') in (
            'measured','budget','weak_pose','torso_drift','head_mismatch','anatomy','disconnected',
            'peer_mask_contact','ownership_unconfirmed'):
        result['retry'] = retry['result']
        if retry.get('source') in ('rotation','crop'):
            result['retry_source'] = retry['source']
        if retry.get('crop_skipped') == 'budget':
            result['crop_skipped'] = 'budget'
    if (points := _points(person)) is not None:
        result.update(usable_head=[k for k in range(3) if k in points],
                      usable_shoulders=sum(k in points for k in (5,6)))
    return result


def _overlap(payload, person, face):
    from .retained_body_masks import mask_pixels
    import numpy as np
    from scipy.ndimage import label

    record = person.get('pose_refinement') or {}
    box = person.get('bounds')
    if not record.get('mask_valid') or record.get('mask_conflict'):
        return dict(status='invalid_or_contested')
    if not box or len(box) != 4 or record.get('bounds') != box or not all(type(v) is int for v in box):
        return dict(status='invalid_crop')
    l,t,r,b = box
    if not payload:
        return dict(status='not_retained')
    try:
        mask = mask_pixels(payload, r-l, b-t)
    except (ValueError, zlib.error, TypeError, OverflowError):
        return dict(status='unreadable')
    area = int(mask.sum())
    if not area or record.get('mask_pixels', area) != area:
        return dict(status='area_mismatch')
    x,y,w,h = face.box
    x0,y0,x1,y1 = math.floor(x), math.floor(y), math.ceil(x+w), math.ceil(y+h)
    overlap = mask[max(0,y0-t):max(0,y1-t), max(0,x0-l):max(0,x1-l)]
    coverage = int(overlap.sum()) / ((x1-x0)*(y1-y0))
    left, top = math.floor(x+w/2)-l, math.floor(y+h/2)-t
    center = 0 <= left < r-l and 0 <= top < b-t and bool(mask[top,left])
    report = dict(status='measured', face_fraction=round(coverage, 6), center_inside=center)
    if not center:
        return report
    # Match the diagnostic mask replay's eight-neighbour connectivity. This
    # describes containment only, never the head/shoulder ownership proof.
    labels, _ = label(mask, structure=np.ones((3,3), dtype=bool))
    component = labels[top,left]

    def same(p):
        a,b = math.floor(p[0])-l, math.floor(p[1])-t
        return 0 <= a < labels.shape[1] and 0 <= b < labels.shape[0] and bool(labels[b,a] == component)

    if face.landmarks_available:
        report['landmarks_same'] = sum(map(same, face.landmarks))
    if (points := _points(person)) is not None:
        report.update(joints_same=sum(map(same, points.values())), joints_total=len(points),
                      shoulders_same=sum(same(points[k]) for k in (5,6) if k in points))
    return report


class HeadReview:
    """Bound the join to a single scan. Read pixels only for an unresolved one-to-one pair."""

    def __init__(self, db, scan, config):
        from .person_association import head_error_limit
        self.db = db
        self.limit = head_error_limit(config)
        self.has_masks = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='body_quality_masks'").fetchone()
        self.used = set()
        self.bodies = Counter()
        for cue, seconds, face, rejected in db.execute(
                'SELECT cue,seconds,face,rejected FROM body_observations WHERE scan=?', (scan,)):
            check_cancelled()
            if face is not None:
                self.used.add(face)
            if rejected is None:
                self.bodies[cue, seconds] += 1
        self.faces = {}
        for cue, seconds, fid, raw in db.execute(
                'SELECT cue,seconds,id,geometry FROM observations WHERE scan=? AND rejected IS NULL', (scan,)):
            check_cancelled()
            key = cue, seconds
            self.faces[key] = None if key in self.faces else (fid, raw)

    def review(self, row, person):
        from .models import checked_detection
        from .person_association import association_rejection
        result = head_trace(person)
        key = row['cue'], row['seconds']
        if row['rejected'] is not None or row['face'] is not None or not self.faces.get(key):
            return result
        if self.bodies[key] != 1:
            return result
        fid, raw = self.faces[key]
        if fid in self.used:
            result['candidate_status'] = 'already_linked'
            return result
        try:
            face = checked_detection(json.loads(raw))
        except (ValueError, TypeError, OverflowError):
            return result
        result.update(candidate_status='unlinked_pair', candidate_face=obs(fid))
        if 'usable_head' in result:
            # This uses today's pair geometry rules, before the global assignment.
            result['current_pair_check'] = association_rejection(face, person, self.limit) or 'eligible'
        saved = self.has_masks and self.db.execute(
            'SELECT mask FROM body_quality_masks WHERE observation=?', (row['id'],)).fetchone()
        result['foreground'] = _overlap(saved[0] if saved else None, person, face)
        return result
