"""One decision rule for scans, retained evidence, SQL replay and inspection."""
import math

from . import kim_policy, sharpness_recovery as recovery

BODY_EDGE_METHOD = 'body-edge-width-10-90-v1'

SPLIT_MODES = ('split', recovery.MODE)

DETAIL_MODES = ('detail', recovery.MODE)
FIELDS = ('sharpness_mode', 'min_focus_sharpness', 'min_motion_sharpness', 'min_directional_sharpness', 'min_regional_sharpness')


def defaults(prefix='', *, face=False):
    settings = {prefix+k: v for k, v in zip(FIELDS, ('legacy', 0., 0., 0., 0.), strict=True)}
    if face:
        settings[prefix+'min_texture_sharpness'] = 0.
    return settings


def policy(settings, prefix='', legacy='min_sharpness'):
    edge = {'max_edge_width_px': settings[prefix+'max_edge_width_px']} if prefix+'max_edge_width_px' in settings else {}
    return dict(min_sharpness=settings.get(legacy) or 0, **edge,
                **{key: settings.get(prefix+key, value) for key, value in
                   defaults(face=prefix+'min_texture_sharpness' in settings).items()})


def texture_enabled(settings, prefix=''):
    return settings.get(prefix+'sharpness_mode') == 'detail' and bool(settings.get(prefix+'min_texture_sharpness'))


def directional_enabled(settings, prefix=''):
    return settings.get(prefix+'sharpness_mode') in DETAIL_MODES and bool(settings.get(prefix+'min_directional_sharpness'))


def valid(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def allows_missing_sharpness(quality, settings):
    """Scan/collection check Kim separately. Matching inherits verified scan evidence."""
    if 'measure_kim_blur' in settings:
        return settings['measure_kim_blur']
    return quality.get('_kim_measured') is True or kim_policy.measured(quality.get('kim_blur'))


def legacy_unavailable(quality):
    # Scattered sample centers can leave every tile below the support minimum.
    return (quality.get('sharpness_pixels') == 0 or quality.get('sharpness_method') == 'unavailable'
            or quality.get('legacy_tile_supported') is False)


def legacy_score(quality, settings):
    if legacy_unavailable(quality) and allows_missing_sharpness(quality, settings):
        return None
    value = quality.get('sharpness')
    return value if valid(value) else None


def estimated(quality):
    return (valid(quality.get('sharpness_confidence')) and .6 <= quality['sharpness_confidence'] <= 1
            and all(valid(quality.get(k)) and quality[k] <= 100 for k in ('focus_sharpness', 'motion_sharpness')))


def gate_quality(quality, mode):
    if mode != recovery.MODE or estimated(quality) or not recovery.usable(quality):
        return quality
    retry = quality['face_edge_retry']
    return dict(quality, focus_sharpness=retry['focus_sharpness'], motion_sharpness=retry['motion_sharpness'],
                sharpness_confidence=1-retry['fit_residual'])


def directional_score(quality):
    score = quality.get('directional_sharpness')
    tiles = quality.get('directional_sharpness_tiles')
    angle = quality.get('directional_sharpness_angle')
    # Older scans stored zero for a direction with no measurable energy loss.
    if (valid(score) and 0 < score <= 100 and type(tiles) is int and tiles >= 2
            and type(angle) is int and angle in (0, 45, 90, 135)):
        return score
    return None


def regional_score(quality):
    score, count = quality.get('regional_sharpness'), quality.get('regional_sharpness_regions')
    if (quality.get('face_profile') is not True and valid(score) and score <= 100
            and type(count) is int and 2 <= count <= 4):
        return score
    return None


def texture_score(quality):
    score = quality.get('texture_sharpness')
    regions = quality.get('texture_sharpness_regions')
    limit = 3 if quality.get('face_profile') is True else 4
    if valid(score) and score <= 100 and type(regions) is int and 2 <= regions <= limit:
        return score
    return None


SUPPORTED_SCORES = {'directional_sharpness': directional_score, 'regional_sharpness': regional_score,
                    'texture_sharpness': texture_score}


def interior_width(quality):
    evidence = quality.get('body_edge_width')
    if not isinstance(evidence, dict) or evidence.get('method') != BODY_EDGE_METHOD:
        return None
    region = evidence.get('interior')
    if not isinstance(region, dict) or region.get('reason') != 'measured':
        return None
    width, directions = region.get('width_px'), region.get('directions')
    if (not valid(width) or not 0 < width <= 16 or not isinstance(directions, list) or not 2 <= len(directions) <= 4
            or type(region.get('tiles')) is not int or region['tiles'] < 3):
        return None
    angles = set()
    for item in directions:
        if not isinstance(item, dict):
            return None
        angle, median, tiles = item.get('angle'), item.get('width_px'), item.get('tiles')
        if (type(angle) is not int or angle not in (0, 45, 90, 135) or angle in angles
                or not valid(median) or not 0 < median <= width or type(tiles) is not int or not 3 <= tiles <= region['tiles']):
            return None
        angles.add(angle)
    return width if any(item['width_px'] == width for item in directions) else None


def supported_floors(settings, profile=False):
    mode = settings.get('sharpness_mode')
    if mode not in DETAIL_MODES:
        return []
    metrics = ['directional_sharpness']
    if 'max_edge_width_px' not in settings:
        if not profile:
            metrics.append('regional_sharpness')
        if mode == 'detail':
            metrics.append('texture_sharpness')
    return [('min_'+metric, metric, floor) for metric in metrics if (floor := settings.get('min_'+metric))]


def detail_metrics(settings, profile=False):
    """Only enabled floors applicable to this observation can require evidence."""
    return tuple(metric for _, metric, _ in supported_floors(settings, profile))


def detail_evidence(quality, settings):
    """Count supported active measurements. None means this observation needs none."""
    metrics = detail_metrics(settings, quality.get('face_profile') is True)
    if not metrics:
        return None
    return sum(SUPPORTED_SCORES[metric](quality) is not None for metric in metrics)


def floors(quality, settings):
    if settings.get('sharpness_mode') == 'edge_width':
        return [('max_edge_width_px', 'edge_width_px', settings.get('max_edge_width_px', 0))]
    if settings.get('sharpness_mode') == 'detail':
        return supported_floors(settings, quality.get('face_profile') is True)
    return _base_floors(quality, settings) + supported_floors(settings)


def _base_floors(quality, settings):
    mode = settings.get('sharpness_mode')
    if mode in SPLIT_MODES and estimated(gate_quality(quality, mode)):
        return [('min_'+kind+'_sharpness', kind+'_sharpness', settings.get('min_'+kind+'_sharpness', 0))
                for kind in ('focus', 'motion')]
    threshold = settings.get('profile_min_sharpness') if quality.get('face_profile') else None
    return [('min_sharpness', 'sharpness', settings.get('min_sharpness', 0) if threshold is None else threshold)]


def failure(quality, settings):
    if settings.get('sharpness_mode') == 'edge_width':
        cap = settings.get('max_edge_width_px', 0)
        width = interior_width(quality)
        return 'edge_width_px' if cap and width is not None and width > cap else None
    mode = settings.get('sharpness_mode')
    quality = gate_quality(quality, mode)
    limits = floors(quality, settings)
    has_detail = False
    for _, metric, floor in limits:
        if not floor:
            continue
        if metric in SUPPORTED_SCORES:
            value = SUPPORTED_SCORES[metric](quality)
            if value is None:
                continue
            has_detail = True
        elif metric == 'sharpness':
            value = legacy_score(quality, settings)
            if value is None and allows_missing_sharpness(quality, settings):
                continue
        else:
            value = quality.get(metric)
        if not valid(value) or value < floor:
            return metric
    # A missing detail score never hides a failure of another active floor.
    if mode == 'detail' and limits and not has_detail and not allows_missing_sharpness(quality, settings):
        return 'detail_evidence_missing'
    return None


def requires_pixels(settings):
    if settings.get('sharpness_mode') in ('detail', 'edge_width'):
        return False
    return bool(settings.get('min_sharpness') or settings.get('sharpness_mode') in SPLIT_MODES
                and (settings.get('min_focus_sharpness') or settings.get('min_motion_sharpness')))


def active(settings):
    if settings.get('sharpness_mode') == 'edge_width':
        return bool(settings.get('max_edge_width_px'))
    return bool(requires_pixels(settings) or supported_floors(settings))


def sql(alias, settings):
    if settings.get('sharpness_mode') == 'edge_width':
        cap = settings.get('max_edge_width_px', 0)
        if not cap:
            return '1=1'
        def field(name, fn='json_extract'):
            return f"{fn}({alias}.quality,'$.body_edge_width.{name}')"
        # Gate predicates are also used by offline SQL replay. Sanitize each
        # element before reading JSON fields, including malformed text scalars.
        elements = f"json_each({alias}.quality,'$.body_edge_width.interior.directions')"
        obj = "CASE WHEN d.type='object' THEN d.value ELSE '{}' END"
        angle = f"json_extract({obj},'$.angle')"
        median = f"json_extract({obj},'$.width_px')"
        tiles = f"json_extract({obj},'$.tiles')"
        width = field('interior.width_px')
        count = field('interior.directions','json_array_length')
        support = (f"(SELECT count(DISTINCT {angle})={count} AND max({median})={width} "
                   f"FROM {elements} d WHERE json_type({obj},'$.angle')='integer' AND {angle} IN (0,45,90,135) "
                   f"AND json_type({obj},'$.width_px') IN ('real','integer') AND {median}>0 AND {median}<={width} "
                   f"AND json_type({obj},'$.tiles')='integer' AND {tiles} BETWEEN 3 AND {field('interior.tiles')})")
        measured = (f"{field('method')}='{BODY_EDGE_METHOD}' AND {field('interior.reason')}='measured' "
                    f"AND {field('interior.tiles','json_type')}='integer' AND {field('interior.tiles')}>=3 "
                    f"AND {field('interior.directions','json_type')}='array' "
                    f"AND {count} BETWEEN 2 AND 4 AND {support} "
                    f"AND {field('interior.width_px','json_type')} IN ('integer','real')")
        return f'NOT COALESCE(({measured} AND {width}>{cap!r} AND {width}<=16),0)'
    if settings.get('sharpness_mode') == 'detail':
        def any_supported(profile):
            return ' OR '.join(_supported_sql(alias, metric) for metric in detail_metrics(settings, profile)) or '1=1'
        frontal, profile = any_supported(False), any_supported(True)
        base = frontal if profile == frontal else (f"CASE WHEN json_type({alias}.quality,'$.face_profile')='true' "
                                                   f"THEN ({profile}) ELSE ({frontal}) END")
        if base != '1=1':
            base = f'CASE WHEN ({base}) THEN 1 ELSE {_optional_sql(alias, settings)} END'
    else:
        base = _base_sql(alias, settings)
    for _, metric, floor in supported_floors(settings):
        score = f"json_extract({alias}.quality,'$.{metric}')"
        supported = _supported_sql(alias, metric)
        base = f"(({base}) AND NOT ({supported} AND {score} < {floor!r}))"
    return base


def _supported_sql(alias, metric):
    score = f"json_extract({alias}.quality,'$.{metric}')"
    if metric == 'texture_sharpness':
        support = (f"json_type({alias}.quality,'$.texture_sharpness_regions')='integer' "
                   f"AND json_extract({alias}.quality,'$.texture_sharpness_regions') BETWEEN 2 AND "
                   f"CASE WHEN json_type({alias}.quality,'$.face_profile')='true' THEN 3 ELSE 4 END")
    elif metric == 'regional_sharpness':
        support = (f"json_type({alias}.quality,'$.regional_sharpness_regions')='integer' "
                   f"AND json_extract({alias}.quality,'$.regional_sharpness_regions') BETWEEN 2 AND 4 "
                   f"AND json_type({alias}.quality,'$.face_profile') IS NOT 'true'")
    else:
        support = (f"{score}>0 AND json_type({alias}.quality,'$.directional_sharpness_tiles')='integer' "
                   f"AND json_extract({alias}.quality,'$.directional_sharpness_tiles') >= 2 "
                   f"AND json_type({alias}.quality,'$.directional_sharpness_angle')='integer' "
                   f"AND json_extract({alias}.quality,'$.directional_sharpness_angle') IN (0,45,90,135)")
    return (f"COALESCE((json_type({alias}.quality,'$.{metric}') IN ('real','integer') "
            f"AND {score} BETWEEN 0 AND 100 AND {support}),0)")


def _optional_sql(alias, settings):
    if 'measure_kim_blur' in settings:
        return '1' if settings['measure_kim_blur'] else '0'
    return kim_policy.measured_sql(alias)


def _base_sql(alias, settings):
    def supported(metric, floor):
        return (f"COALESCE(json_type({alias}.quality,'$.{metric}') IN ('integer','real') AND "
                f"json_extract({alias}.quality,'$.{metric}') BETWEEN {floor!r} AND 1.7976931348623157e308,0)")
    def minimum(metric, floor):
        return supported(metric, floor) if floor else '1=1'
    legacy = minimum('sharpness', settings.get('min_sharpness') or 0)
    if legacy != '1=1':
        missing = (f"json_extract({alias}.quality,'$.sharpness_pixels')=0 OR "
                   f"json_extract({alias}.quality,'$.sharpness_method')='unavailable' OR "
                   f"json_type({alias}.quality,'$.legacy_tile_supported')='false' OR "
                   f"NOT {supported('sharpness', 0.)}")
        legacy = f"CASE WHEN {legacy} THEN 1 WHEN {missing} THEN {_optional_sql(alias, settings)} ELSE 0 END"
    if settings.get('sharpness_mode') not in SPLIT_MODES:
        return legacy
    ready = ' AND '.join(f"COALESCE(json_type({alias}.quality,'$.{key}') IN ('integer','real') AND "
                        f"json_extract({alias}.quality,'$.{key}') BETWEEN {low} AND {high},0)"
                        for key, low, high in (('sharpness_confidence', .6, 1),
                                              ('focus_sharpness', 0, 100), ('motion_sharpness', 0, 100)))
    split = ' AND '.join(minimum(kind+'_sharpness', settings.get('min_'+kind+'_sharpness', 0))
                         for kind in ('focus', 'motion'))
    if settings.get('sharpness_mode') == recovery.MODE:
        retry = ' AND '.join(minimum('face_edge_retry.'+metric, settings.get('min_'+metric, 0))
                             for metric in recovery.COMPONENTS)
        return f'(CASE WHEN {ready} THEN ({split}) WHEN {recovery.ready_sql(alias)} THEN ({retry}) ELSE ({legacy}) END)'
    return f'(CASE WHEN {ready} THEN ({split}) ELSE ({legacy}) END)'


def validate(settings, name, prefix="", *, face=False):
    from .parameter_domains import SHARPNESS
    modes = ('legacy', 'detail', *SPLIT_MODES) if face else ('legacy', 'detail', 'split', 'edge_width')
    if settings.get(prefix+'sharpness_mode', 'legacy') not in modes:
        raise ValueError(name+'.'+prefix+'sharpness_mode must be one of '+', '.join(modes)+'.')
    if face:
        SHARPNESS.validate(settings.get(prefix+'min_texture_sharpness', 0), name+'.'+prefix+'min_texture_sharpness')
    else:
        from .parameter_domains import EDGE_WIDTH
        EDGE_WIDTH.validate(settings.get(prefix+'max_edge_width_px', 0), name+'.'+prefix+'max_edge_width_px')
    for key in FIELDS[1:]:
        SHARPNESS.validate(settings.get(prefix+key, 0), name+'.'+prefix+key)
