"""Image-free evidence for a missing same-cue association. Never assign a person."""
from collections import Counter
import json

from .mask_connectivity import _points, overlap as _overlap
from .pose_refinement_config import retained_head_retry
from .fragmentation_records import obs
from .inspection_runtime import check_cancelled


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
