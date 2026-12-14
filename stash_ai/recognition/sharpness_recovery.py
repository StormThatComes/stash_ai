"""Retained four-direction face fits usable by the opt-in split gate."""
from collections.abc import Mapping

from .split_blur import MAX_RESIDUAL, MIN_EDGES, MIN_TILES

MODE = 'split_with_retry'
METHOD = 'face-directional-footprint-v2-spatial-stability'
SPARSE = ('insufficient_edge_support', 'no_foreground_interior')
COMPONENTS = ('focus_sharpness', 'motion_sharpness')
COUNTS = {'edge_counts': MIN_EDGES, 'tile_counts': MIN_TILES}
FIELDS = ('method', 'reason', 'fit_residual', *COMPONENTS, *COUNTS)


def usable(quality):
    retry = quality.get('face_edge_retry')
    if (quality.get('sharpness_split_reason') not in SPARSE or not isinstance(retry, Mapping)
            or retry.get('method') != METHOD or retry.get('reason') != 'estimated'):
        return False
    residual = retry.get('fit_residual')
    if type(residual) not in (int, float) or not 0 <= residual < MAX_RESIDUAL:
        return False
    for field in COMPONENTS:
        score = retry.get(field)
        if type(score) not in (int, float) or not 0 <= score <= 100:
            return False
    for field, minimum in COUNTS.items():
        counts = retry.get(field)
        if (not isinstance(counts, (list, tuple)) or len(counts) != 4
                or any(type(n) is not int or n < minimum for n in counts)):
            return False
    return True


def ready_sql(alias):
    def value(path):
        return f"json_extract({alias}.quality,'$.{path}')"
    def kind(path):
        return f"json_type({alias}.quality,'$.face_edge_retry.{path}')"
    def retry(path):
        return value('face_edge_retry.'+path)

    checks = [f"{value('sharpness_split_reason')} IN {SPARSE!r}",
              f"{retry('method')}='{METHOD}'", f"{retry('reason')}='estimated'",
              f"{kind('fit_residual')} IN ('integer','real')",
              f"{retry('fit_residual')} >= 0 AND {retry('fit_residual')} < {MAX_RESIDUAL}"]
    for field in COMPONENTS:
        checks.extend((f"{kind(field)} IN ('integer','real')", f"{retry(field)} BETWEEN 0 AND 100"))
    for field, minimum in COUNTS.items():
        checks.append(f"json_array_length({alias}.quality,'$.face_edge_retry.{field}')=4")
        for index in range(4):
            path = f'{field}[{index}]'
            checks.extend((f"{kind(path)}='integer'", f"{retry(path)}>={minimum}"))
    return ' AND '.join(checks)


def fingerprint_fields(config):
    from .sharpness_gates import texture_enabled
    if config is None:
        return ''
    grouping = config.data['clustering']
    modes = (config.data['detection'].get('sharpness_mode'), grouping.get('anchor_sharpness_mode'),
             grouping.get('auxiliary_sharpness_mode'))
    fields = ''
    if config.data['detection'].get('measure_kim_blur'):
        fields += ",'$.sharpness_pixels','$.sharpness_method','$.legacy_tile_supported','$.kim_blur.method','$.kim_blur.status'"
        fields += ",'$.kim_blur.sharp','$.kim_blur.motion','$.kim_blur.defocus','$.kim_blur.blur'"
    if 'detail' in modes:
        fields += ",'$.detail_sharpness'"
    if 'detail' in modes or MODE in modes:
        fields += ", '$.regional_sharpness', '$.regional_sharpness_regions', '$.face_profile'"
        fields += ", '$.directional_sharpness', '$.directional_sharpness_tiles', '$.directional_sharpness_angle'"
    if any(texture_enabled(settings, prefix)
           for settings, prefix in ((config.data['detection'], ''), (grouping, 'anchor_'), (grouping, 'auxiliary_'))):
        fields += ", '$.texture_sharpness', '$.texture_sharpness_regions'"
    if MODE not in modes:
        return fields
    return fields + ",'$.sharpness_split_reason'" + ''.join(f",'$.face_edge_retry.{field}'" for field in FIELDS)
