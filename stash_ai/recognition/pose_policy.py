"""Pose admission rules for retained face measurements (not head angles).

When unset, the anchor restriction is disabled for compatibility.
"""
import json
from .run_cache import metadata
import math
from .config import DEFAULT_SMALL_ANCHOR_POSE

SMALL_FACE_PIXELS = 32


def small_pose_cap(grouping):
    """Only tighten an enabled pose gate. Old configs may omit the extra key."""
    maximum = grouping.get('max_anchor_pose_deviation')
    cap = grouping.get('small_anchor_max_pose_deviation', DEFAULT_SMALL_ANCHOR_POSE)
    return cap if maximum is not None and cap is not None and cap < maximum else None


def small_face(record):
    pixels = record.get('pixels')
    return type(pixels) in (int, float) and 0 <= pixels < SMALL_FACE_PIXELS


def anchor_pose_limit(record, grouping):
    if small_face(record):
        cap = small_pose_cap(grouping)
        if cap is not None:
            return cap
    return grouping.get('max_anchor_pose_deviation')


def compact_quality(raw):
    """Keep validated admission measurements and their visibility contract."""
    try:
        record=metadata(raw)
        selected={}
        for key in ('query_only','transition_verified','face_profile','small_face_query','mesh_retry_query'):
            if type(record.get(key)) is bool:selected[key]=record[key]
        from .kim_policy import measured
        if measured(record.get('kim_blur')) or record.get('_kim_measured') is True:
            selected['_kim_measured'] = True
            from .sharpness_gates import legacy_unavailable
            if legacy_unavailable(record):
                selected['sharpness_pixels'] = 0
        if record.get('_inspection_auxiliary_only'):
            selected['_inspection_auxiliary_only'] = True
        for key in ('texture_sharpness','texture_sharpness_regions','regional_sharpness','regional_sharpness_regions','detail_sharpness','directional_sharpness','directional_sharpness_angle','directional_sharpness_tiles','focus_sharpness','motion_sharpness','sharpness_confidence','pixels','sharpness','pose_deviation','roll_deviation',
                    'alignment_error','alignment_scale','alignment_coverage','alignment_face_coverage'):
            number=record.get(key)
            if type(number) in (int,float) and math.isfinite(number) and number>=0:
                selected[key]=number
        from .sharpness_recovery import FIELDS, usable
        if usable(record):
            selected['sharpness_split_reason'] = record['sharpness_split_reason']
            selected['face_edge_retry'] = {field: record['face_edge_retry'][field] for field in FIELDS}
        if type(record.get('view_shot')) is int and record['view_shot'] >= 0:
            selected['view_shot'] = record['view_shot']
        if isinstance(record.get('evidence_aspect'),(float,int)) and record['evidence_aspect']>0:
            selected['evidence_aspect']=record['evidence_aspect']
        for key in ('evidence_crop_sha256', 'evidence_pixel_sha256', 'evidence_thumbnail_id', 'evidence_independence_unit'):
            fingerprint = record.get(key)
            if isinstance(fingerprint,str) and len(fingerprint)==64 and all(c in '0123456789abcdef' for c in fingerprint):
                selected[key] = fingerprint
        thumbnail = record.get('evidence_thumbnail')
        if isinstance(thumbnail, str) and len(thumbnail) == 6144 and all(c in '0123456789abcdef' for c in thumbnail):
            selected['evidence_thumbnail'] = thumbnail
            selected['evidence_aspect'] = record.get('evidence_aspect')
        for key in ('alignment_valid', 'complete', 'landmark_box_valid', 'landmarks_inside'):
            if type(record.get(key)) is bool:
                selected[key] = record[key]
        from .visibility import cached
        if cached(record):
            selected.update(visible_face_fraction=record['visible_face_fraction'],
                            visibility={k: record['visibility'][k] for k in ('contract', 'logit_threshold', 'region_requested')
                                        if k in record['visibility']})
        return json.dumps(selected,separators=(',',':'))
    except (TypeError, ValueError, AttributeError):
        pass
    return '{}'


def visibility_allows(quality,minimum):
    if not minimum:
        return True
    from .visibility import cached
    try:
        quality=metadata(quality) if isinstance(quality,str) else quality
        return cached(quality) and quality['visible_face_fraction']>=minimum
    except (ValueError,TypeError,AttributeError):
        return False


def anchor_visibility(grouping):
    return max(grouping.get('min_anchor_visible_face_fraction') or 0,
               grouping.get('min_auxiliary_visible_face_fraction') or 0)


def restricted(grouping):
    from .sharpness_gates import active, policy
    # Explicit detail mode still selects the anchor/view policy when its quality cutoffs are off.
    if grouping.get('anchor_sharpness_mode') == 'detail':
        return True
    return (active(policy(grouping, 'anchor_', 'min_anchor_sharpness')) or grouping['max_anchor_pose_deviation'] is not None or anchor_visibility(grouping)>0 or
            any(grouping.get(k) is not None for k in ('min_anchor_face_pixels','min_anchor_sharpness')))


def measurement_required(config):
    return config.data['detection']['min_visible_face_fraction']>0 or anchor_visibility(config.data['clustering'])>0


def is_anchor(quality, grouping):
    record = metadata(quality) if isinstance(quality,str) else quality
    if record.get('query_only'):
        return False
    if grouping.get('_inspection_omit_anchors') and record.get('_inspection_auxiliary_only'):
        return False
    if not quality_allows(quality,grouping,anchor=True) or not visibility_allows(quality,anchor_visibility(grouping)):
        return False
    maximum = anchor_pose_limit(record, grouping)
    if maximum is None:
        return True
    try:
        pose = record.get('pose_deviation')
        return type(pose) in (int,float) and math.isfinite(pose) and 0<=pose<=maximum
    except (ValueError,TypeError,AttributeError):
        return False


def visibility_sql(alias,minimum):
    if not minimum:
        return '1=1'
    from .config import MAX_FLOAT32
    from .visibility import CONTRACT_ID, TUNED_CONTRACT_ID
    contract = f"json_extract({alias}.quality,'$.visibility.contract')"
    cutoff = f"json_extract({alias}.quality,'$.visibility.logit_threshold')"
    numeric = f"json_type({alias}.quality,'$.visibility.logit_threshold') IN ('integer','real')"
    return (f"COALESCE(json_type({alias}.quality,'$.visible_face_fraction') IN ('integer','real') "
            f"AND json_extract({alias}.quality,'$.visible_face_fraction') BETWEEN {minimum!r} AND 1 "
            f"AND (({contract}='{CONTRACT_ID}' AND (json_type({alias}.quality,'$.visibility.logit_threshold') IS NULL OR ({numeric} AND {cutoff}=0))) "
            f"OR ({contract}='{TUNED_CONTRACT_ID}' AND {numeric} AND {cutoff}<>0 "
            f"AND {cutoff} BETWEEN {-MAX_FLOAT32} AND {MAX_FLOAT32})),0)")


def anchor_sql(alias, grouping):
    maximum = grouping['max_anchor_pose_deviation']
    cap = small_pose_cap(grouping)
    bound = repr(maximum)
    if cap is not None:
        pixels = f"json_extract({alias}.quality,'$.pixels')"
        bound = (f"CASE WHEN json_type({alias}.quality,'$.pixels') IN ('integer','real') "
                 f"AND {pixels} >= 0 AND {pixels} < {SMALL_FACE_PIXELS} "
                 f"THEN {cap!r} ELSE {maximum!r} END")
    pose=('1=1' if maximum is None else
          f"COALESCE(json_type({alias}.quality,'$.pose_deviation') IN ('integer','real') AND "
          f"json_extract({alias}.quality,'$.pose_deviation') BETWEEN 0 AND {bound},0)")
    if grouping.get('_inspection_omit_anchors'):
        pose += f" AND COALESCE(json_extract({alias}.quality,'$._inspection_auxiliary_only'),0)=0"
    pose += f" AND COALESCE(json_extract({alias}.quality,'$.query_only'),0)=0"
    return '('+pose+') AND ('+visibility_sql(alias,anchor_visibility(grouping))+') AND ('+quality_sql(alias,grouping,anchor=True)+')'


def auxiliary_sql(alias, grouping):
    return '('+query_sql(alias,grouping)+') AND NOT ('+anchor_sql(alias,grouping)+')'


def _floors(grouping,anchor):
    return {field:max([grouping.get('min_auxiliary_'+suffix) or 0]+
                     ([grouping.get('min_anchor_'+suffix) or 0] if anchor else []))
            for field,suffix in (('pixels','face_pixels'),)}


def quality_allows(quality,grouping,*,anchor=False):
    try:
        quality=metadata(quality) if isinstance(quality,str) else quality
        if quality.get('alignment_valid') is False:
            return False
        from .sharpness_gates import failure, policy
        roles = ('auxiliary', 'anchor') if anchor else ('auxiliary',)
        if any(failure(quality, policy(grouping, r+'_', 'min_'+r+'_sharpness')) for r in roles):
            return False
        return all(not floor or (type(quality.get(field)) in (int,float) and
            math.isfinite(quality[field]) and quality[field]>=floor)
            for field,floor in _floors(grouping,anchor).items())
    except (ValueError,TypeError,AttributeError):
        return False


def quality_sql(alias,grouping,*,anchor=False):
    conditions=[f"COALESCE(json_extract({alias}.quality,'$.alignment_valid'),1)<>0"]
    for field,floor in _floors(grouping,anchor).items():
        if floor:
            conditions.append(f"COALESCE(json_type({alias}.quality,'$.{field}') IN ('integer','real') AND "
                              f"json_extract({alias}.quality,'$.{field}')>={floor!r},0)")
    from .sharpness_gates import sql, policy
    for role in (('auxiliary', 'anchor') if anchor else ('auxiliary',)):
        conditions.append(sql(alias, policy(grouping, role+'_', 'min_'+role+'_sharpness')))
    return ' AND '.join(conditions)


def query_allows(quality,grouping):
    return quality_allows(quality,grouping) and visibility_allows(quality,grouping.get('min_auxiliary_visible_face_fraction'))


def query_sql(alias,grouping):
    return '('+quality_sql(alias,grouping)+') AND ('+visibility_sql(alias,grouping.get('min_auxiliary_visible_face_fraction'))+')'
