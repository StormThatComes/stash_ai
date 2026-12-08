"""One decision rule for scans, retained evidence, SQL replay and inspection."""
import math

from . import sharpness_recovery as recovery

SPLIT_MODES = ('split', recovery.MODE)

DETAIL_MODES = ('detail', recovery.MODE)
FIELDS = ('sharpness_mode', 'min_focus_sharpness', 'min_motion_sharpness', 'min_directional_sharpness', 'min_regional_sharpness')


def defaults(prefix=''):
    return {prefix+k: v for k, v in zip(FIELDS, ('legacy', 0., 0., 0., 0.), strict=True)}


def policy(settings, prefix='', legacy='min_sharpness'):
    return dict(min_sharpness=settings.get(legacy) or 0,
                **{key: settings.get(prefix+key, value) for key, value in defaults().items()})


def valid(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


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
    if (valid(score) and score <= 100 and type(tiles) is int and tiles >= 2
            and type(angle) is int and angle in (0, 45, 90, 135)):
        return score
    return None


def regional_score(quality):
    score, count = quality.get('regional_sharpness'), quality.get('regional_sharpness_regions')
    if (quality.get('face_profile') is not True and valid(score) and score <= 100
            and type(count) is int and 2 <= count <= 4):
        return score
    return None


SUPPORTED_SCORES = {'directional_sharpness': directional_score, 'regional_sharpness': regional_score}


def supported_floors(settings):
    if settings.get('sharpness_mode') not in DETAIL_MODES:
        return []
    return [('min_'+metric, metric, floor) for metric in SUPPORTED_SCORES
            if (floor := settings.get('min_'+metric))]


def floors(quality, settings):
    return _base_floors(quality, settings) + supported_floors(settings)


def _base_floors(quality, settings):
    mode = settings.get('sharpness_mode')
    if mode in SPLIT_MODES and estimated(gate_quality(quality, mode)):
        return [('min_'+kind+'_sharpness', kind+'_sharpness', settings.get('min_'+kind+'_sharpness', 0))
                for kind in ('focus', 'motion')]
    threshold = settings.get('profile_min_sharpness') if quality.get('face_profile') else None
    return [('min_sharpness', 'detail_sharpness' if mode == 'detail' else 'sharpness', settings.get('min_sharpness', 0) if threshold is None else threshold)]


def failure(quality, settings):
    quality = gate_quality(quality, settings.get('sharpness_mode'))
    for key, metric, floor in floors(quality, settings):
        if metric in SUPPORTED_SCORES and SUPPORTED_SCORES[metric](quality) is None:
            continue
        if floor and (not valid(quality.get(metric)) or quality[metric] < floor or
                      metric == 'detail_sharpness' and quality[metric] > 100):
            return metric
    return None


def requires_pixels(settings):
    return bool(settings.get('min_sharpness') or settings.get('sharpness_mode') in SPLIT_MODES
                and (settings.get('min_focus_sharpness') or settings.get('min_motion_sharpness')))


def active(settings):
    return bool(requires_pixels(settings) or supported_floors(settings))


def sql(alias, settings):
    base = _base_sql(alias, settings)
    for _, metric, floor in supported_floors(settings):
        score = f"json_extract({alias}.quality,'$.{metric}')"
        if metric == 'regional_sharpness':
            support = (f"json_type({alias}.quality,'$.regional_sharpness_regions')='integer' "
                       f"AND json_extract({alias}.quality,'$.regional_sharpness_regions') BETWEEN 2 AND 4 "
                       f"AND json_type({alias}.quality,'$.face_profile') IS NOT 'true'")
        else:
            support = (f"json_type({alias}.quality,'$.directional_sharpness_tiles')='integer' "
                       f"AND json_extract({alias}.quality,'$.directional_sharpness_tiles') >= 2 "
                       f"AND json_type({alias}.quality,'$.directional_sharpness_angle')='integer' "
                       f"AND json_extract({alias}.quality,'$.directional_sharpness_angle') IN (0,45,90,135)")
        reject = (f"json_type({alias}.quality,'$.{metric}') IN ('real','integer') "
                  f"AND {score} BETWEEN 0 AND 100 AND {support} AND {score} < {floor!r}")
        base = f'(({base}) AND NOT COALESCE(({reject}), 0))'
    return base


def _base_sql(alias, settings):
    def minimum(metric, floor):
        if not floor:
            return '1=1'
        maximum = '100' if metric == 'detail_sharpness' else '1.7976931348623157e308'
        return (f"COALESCE(json_type({alias}.quality,'$.{metric}') IN ('integer','real') AND "
                f"json_extract({alias}.quality,'$.{metric}') BETWEEN {floor!r} AND {maximum},0)")
    legacy = minimum('detail_sharpness' if settings.get('sharpness_mode') == 'detail' else 'sharpness', settings.get('min_sharpness') or 0)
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
    modes = ('legacy', 'detail', *SPLIT_MODES) if face else ('legacy', 'detail', 'split')
    if settings.get(prefix+'sharpness_mode', 'legacy') not in modes:
        raise ValueError(name+'.'+prefix+'sharpness_mode must be one of '+', '.join(modes)+'.')
    if settings.get(prefix+'sharpness_mode') == 'detail':
        keys = (('min_'+prefix+'sharpness',) if name == 'clustering' else
                (prefix+'min_sharpness', 'profile_min_sharpness'))
        for key in keys:
            if settings.get(key) is not None:
                SHARPNESS.validate(settings[key], name+'.'+key)
    for key in FIELDS[1:]:
        SHARPNESS.validate(settings.get(prefix+key, 0), name+'.'+prefix+key)
