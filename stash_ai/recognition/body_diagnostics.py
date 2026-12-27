"""Read-only explanations of independent body observations. Never used for admission."""
from collections import Counter
import json
import math

from .pose_anchor_rules import GROUPS, POINTS


INSUFFICIENT = 'person_insufficient_evidence'
MASK = 'person_mask_unavailable'
KIM = 'person_kim_blur_unavailable'
SHARPNESS = 'person_sharpness_mask_unavailable'
POINTS_FAILURE = 'person_keypoints'
SIZE_FAILURE = 'person_pixels'
OVERLAP = 'person_overlap'
AMBIGUOUS = 'person_face_association_ambiguous'
SUPPORT = ('no_pose_evidence', 'insufficient_keypoints', 'insufficient_pixels')
ANATOMY = ('single_limb_only', 'insufficient_anatomical_coverage')
DETAIL_KEYS = (*SUPPORT, *ANATOMY, 'mask_unavailable')
RAW = (KIM, SHARPNESS, POINTS_FAILURE, SIZE_FAILURE, OVERLAP, AMBIGUOUS)
FILTERS = (*SUPPORT, *ANATOMY, 'kim_missing_mask', 'kim_unavailable', 'kim_only', 'kim_with_other_gates',
           *('raw/'+v for v in RAW), *('diagnosis/'+v for v in (MASK, INSUFFICIENT, OVERLAP, AMBIGUOUS)))
LIMBS = tuple(frozenset(GROUPS[key]) for key in ('left_leg', 'right_leg', 'left_arm', 'right_arm'))
HEAD, TORSO = frozenset(GROUPS['head']), frozenset(GROUPS['torso'])
KNOWN = frozenset((POINTS_FAILURE, SIZE_FAILURE, OVERLAP, AMBIGUOUS))
# With Kim off, a required mask without usable pixels can also trip a
# sharpness floor. This applies only to the explicit mask rejection.
MASK_DEPENDENT = frozenset(('person_sharpness', 'person_focus_sharpness', 'person_motion_sharpness'))


def recovery(failures, status):
    if not isinstance(failures, list) or not all(isinstance(v, str) for v in failures) or KIM not in failures:
        return 'not_recorded'
    other = set(failures) - {KIM}
    if not other:
        return 'mask_only' if status == 'mask_unavailable' else 'measurement_only'
    return 'pose_required' if other == {POINTS_FAILURE} else 'other_gates'


def classify(rejected, failures, count, kim_status):
    """Return one display state and ordered size/pose details from recorded checks.

    Do not infer unmet thresholds from today's YAML. A missing measurement alone
    does not establish a missing mask, let alone an inadequate pose.
    """
    codes = set(failures) if isinstance(failures, list) and all(isinstance(v, str) for v in failures) else set()
    details = []
    if POINTS_FAILURE in codes or rejected == POINTS_FAILURE:
        details.append('no_pose_evidence' if type(count) is int and count == 0 else 'insufficient_keypoints')
    if SIZE_FAILURE in codes or rejected == SIZE_FAILURE:
        details.append('insufficient_pixels')
    if rejected in (POINTS_FAILURE, SIZE_FAILURE):
        return INSUFFICIENT, details
    missing_mask = rejected == SHARPNESS or (rejected == KIM and kim_status == 'mask_unavailable')
    if not missing_mask or rejected not in codes:
        return rejected, details
    unknown = codes - KNOWN - {rejected}
    if unknown and (rejected != SHARPNESS or not unknown <= MASK_DEPENDENT):
        return rejected, details
    if details:
        return INSUFFICIENT, details
    if OVERLAP in codes:
        return OVERLAP, details
    if AMBIGUOUS in codes:
        return AMBIGUOUS, details
    return MASK, details


def anatomy(bounds, points):
    """Flag only measured, in-crop COCO17 regions. Never invent absent joints."""
    from .person_geometry import detected_crop_points

    def vector(v, length):
        return (isinstance(v, (list, tuple)) and len(v) == length and
                all(type(n) is int or (type(n) is float and math.isfinite(n)) for n in v))

    if (not vector(bounds, 4) or not isinstance(points, (list, tuple)) or len(points) != len(POINTS)
            or not all(vector(point, 2) for point in points)):
        return None
    cropped = detected_crop_points(dict(bounds=bounds, keypoints=points))
    present = {i for i, point in enumerate(cropped) if min(point) >= 0}
    if len(present) < 2:
        return None
    if any(present <= limb for limb in LIMBS):
        return 'single_limb_only'
    if present <= HEAD or not present.intersection(HEAD | TORSO):
        return 'insufficient_anatomical_coverage'
    return None


def diagnosis(rejected, quality, geometry, *, linked, collection=None):
    """Keep flags independent of the primary reason, even for accepted evidence."""
    kim = quality.get('kim_blur')
    status = kim.get('status') if isinstance(kim, dict) else None
    primary, flags = classify(rejected, quality.get('collection_failures'), quality.get('keypoints'), status)
    # Match kim_policy.rejection_sql for legacy aggregate failures, but only
    # when the actual collection policy has been verified.
    if primary == 'person_kim_blur' and collection and collection.get('max_kim_blur'):
        from .kim_policy import CAPS, COMPONENT_CAPS, score
        for key in COMPONENT_CAPS:
            maximum = collection.get(key)
            value = score(kim, CAPS[key])
            if maximum and value is not None and value > maximum:
                primary = 'person_kim_' + CAPS[key]
                break
    reason = flags[0] if primary == INSUFFICIENT and flags else None
    if not linked and isinstance(geometry, dict):
        flag = anatomy(geometry.get('bounds'), geometry.get('keypoints'))
        if flag:
            flags.append(flag)
    result = dict(primary=primary, subreason=reason, flags=flags)
    refinement = geometry.get('pose_refinement') if isinstance(geometry, dict) else None
    if isinstance(refinement, dict):
        if refinement.get('rf_torso_crop_blocker') == 'rival_limb':
            result['rf_torso_crop_blocker'] = 'rival_limb'
        if isinstance(crop := refinement.get('rf_torso_crop'), dict):
            result['rf_torso_crop'] = crop.get('prior')
        pose = refinement.get('rf_pose')
        if isinstance(pose, dict):
            if type(pose.get('composite_query')) is int:
                result['composite_query'] = pose['composite_query']
            for field in ('wrist_crop_angle', 'withheld_ankle', 'disputed_torso', 'opposing_prompts_removed', 'contact_split', 'remeasured_shoulder', 'remeasured_head_roll'):
                if pose.get(field):
                    result[field] = pose[field]
        if isinstance(pose, dict) and type(pose.get('unassigned_query')) is int:
            result['unassigned_query'] = pose['unassigned_query']
        limit = refinement.get('rf_mask_first_bypass')
        if isinstance(limit, dict) and limit.get('reason') in ('pixel_limit', 'instance_limit', 'both_limits'):
            result['rf_mask_first_bypass'] = limit
        # The budget totals are shared. Require the observation's own skip.
        budget = refinement.get('retry_budget')
        if refinement.get('retry_skip_reason') == 'shared_retry_budget' and isinstance(budget, dict):
            result['retry_budget'] = budget
    if quality.get('contact_review'):
        result['contact_review'] = quality['contact_review']
    if isinstance(status, str) and status != 'measured':
        result['kim_status'] = status
        failures = quality.get('collection_failures')
        result['recovery'] = recovery(failures, status)
        if isinstance(failures, list):
            result['blockers'] = list(dict.fromkeys(v for v in failures if isinstance(v,str)))
        mask = quality.get('rf_quality') or {}
        for stage in (mask, refinement):
            if isinstance(stage,dict) and stage.get('reason'):
                result['mask_reason'] = stage['reason']
                break
    return result


# Select small projections only. The full JSON can include large compressed previews.
QUALITY_SQL = ("CASE WHEN json_valid(o.quality) THEN json_extract(o.quality,"
               "'$.quality.collection_failures','$.quality.keypoints','$.quality.kim_blur.status') END")
POSE_SQL = ("CASE WHEN o.face IS NULL AND json_valid(o.geometry) THEN "
            "json_extract(o.geometry,'$.bounds','$.keypoints') END")


def _unpack(value, length):
    if value:
        try:
            parts = json.loads(value)
            if isinstance(parts, list) and len(parts) == length:
                return parts
        except (ValueError, TypeError, RecursionError):
            pass
    return [None] * length


def _field(raw, evidence, field):
    primary, flags = classify(raw, *_unpack(evidence, 3))
    if field.startswith('raw/'):
        return int(raw == field[4:])
    if field.startswith('diagnosis/'):
        return int(primary == field[10:])
    if field in ('kim_only','kim_with_other_gates'):
        failures, _, status = _unpack(evidence, 3)
        kind = recovery(failures, status)
        return int(kind in (('mask_only','measurement_only') if field == 'kim_only'
                            else ('pose_required','other_gates')))
    if field in ('kim_missing_mask','kim_unavailable'):
        status = _unpack(evidence, 3)[2]
        return int(status == 'mask_unavailable' if field == 'kim_missing_mask' else
                   raw == KIM or status not in (None,'measured'))
    if field == 'state':
        return primary
    if field == 'reason':
        return flags[0] if primary == INSUFFICIENT and flags else None
    return int(field in flags)


def register(db):
    db.create_function('body_diagnostic', 3, _field, deterministic=True)
    db.create_function('body_anatomy', 1, lambda pose: anatomy(*_unpack(pose, 2)), deterministic=True)


def display_sql(rejection, reason):
    """Avoid reading quality for unaffected rows, including regular memberships."""
    eligible = f"o.rejected IN ('{KIM}','{SHARPNESS}','{POINTS_FAILURE}','{SIZE_FAILURE}')"
    state = f"CASE WHEN {eligible} THEN body_diagnostic(o.rejected,{QUALITY_SQL},'state') ELSE {rejection} END"
    detail = f"CASE WHEN {eligible} THEN body_diagnostic(o.rejected,{QUALITY_SQL},'reason') END"
    return state, f'COALESCE({detail},{reason})'


def filter_sql(flag):
    """For a body_observations table aliased as o. Bind the flag as a parameter."""
    if flag in ANATOMY:
        return f'o.face IS NULL AND body_anatomy({POSE_SQL})=?'
    if flag in FILTERS:
        return f'body_diagnostic(o.rejected,{QUALITY_SQL},?)=1'
    raise ValueError('Unknown body evidence filter.')


def tally_rejections(rows, details):
    """Stream compact rows on a run cache miss. Detail counts can overlap."""
    counts = Counter()
    for raw, evidence, pose in rows:
        failures, points, status = _unpack(evidence, 3)
        primary, flags = classify(raw, failures, points, status)
        counts[primary] += 1
        details.update(flags)
        if raw == SHARPNESS or status == 'mask_unavailable':
            details['mask_unavailable'] += 1
        if pose and (flag := anatomy(*_unpack(pose, 2))):
            details[flag] += 1
    return dict(counts)
