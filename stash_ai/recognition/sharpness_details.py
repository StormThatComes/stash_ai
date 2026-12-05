"""Readable retained blur measurements, separate from admission/advice gates."""
from .sharpness_gates import SPLIT_MODES, estimated, gate_quality, valid
from .sharpness_recovery import MODE, usable
from .split_blur import METHOD

REASONS = {
    'input_too_small': 'Input is too small for the 15x15 measurement footprint',
    'no_foreground_interior': 'No foreground interior contains the full 15x15 footprint',
    'insufficient_edge_support': 'Too few reliable edges or tiles in one or more directions',
    'unstable_spatial_fit': 'Removing one spatial tile changes the scores too much or invalidates the fit',
    'invalid_spread': 'Edge widths do not support a valid blur covariance',
    'inconsistent_edge_widths': 'Directional edge widths disagree with the blur model',
    'mask_unavailable': 'The required foreground mask is unavailable',
}
FIELDS = ('face_profile', 'detail_sharpness', 'detail_sharpness_tiles', 'sharpness_preview', 'sharpness_preview_status', 'sharpness', 'focus_sharpness', 'motion_sharpness', 'sharpness_confidence',
          'sharpness_split_method', 'sharpness_split_status', 'sharpness_split_reason',
          'sharpness_split_diagnostics', 'sharpness_space', 'sharpness_input_size',
          'sharpness_method', 'sharpness_pixels', 'face_sharpness_256', 'face_edge_retry')


def summary(quality):
    return {key: quality.get(key) for key in FIELDS}


def reason(quality):
    if estimated(quality):
        return 'Supported edge directions and a consistent blur fit'
    retained = quality.get('sharpness_split_reason')
    if retained in REASONS:
        return REASONS[retained]
    if quality.get('sharpness_confidence') is None:
        return 'Split measurements were not retained; rerun recognition for this scene'
    if valid(quality.get('sharpness_confidence')) and 0 < quality['sharpness_confidence'] < .6:
        return 'Fit confidence is below the required 0.60'
    if retained == 'estimated':
        return 'Retained components or confidence are invalid or incomplete; rerun recognition'
    return 'Exact cause was not retained with this measurement; rerun recognition for this scene'


def value(quality, key, precision=2):
    measured = quality.get(key)
    return f'{measured:.{precision}f}' if valid(measured) else 'unavailable'


def gate_note(quality, settings):
    mode = settings.get('sharpness_mode', 'legacy')
    selected = gate_quality(quality, mode)
    if selected is not quality:
        return f"Split uses four-direction face retry. Primary: {reason(quality)}. Retry confidence {value(selected, 'sharpness_confidence', 3)}."
    if mode == 'detail':
        return 'Detail mode uses min_sharpness on the multiscale detail score. A positive floor requires a measured score.'
    if mode not in SPLIT_MODES:
        return 'Legacy mode: uses min_sharpness; split measurements are informational.'
    confidence = value(quality, 'sharpness_confidence', 3)
    if estimated(quality):
        return f'Split mode: uses focus/motion floors in place of min_sharpness; split confidence {confidence}.'
    note = f'Legacy fallback (split requested): {reason(quality)}. Split confidence {confidence}.'
    if mode == MODE:
        retry = quality.get('face_edge_retry')
        status = retry.get('reason') if isinstance(retry, dict) else 'not retained'
        note += f' Four-direction retry unavailable ({status}).'
    return note


def describe(quality):
    lines = ['Sharpness measurements (0-100; higher means sharper)',
             f"Multiscale detail: {value(quality, 'detail_sharpness')} · informative tiles: {value(quality, 'detail_sharpness_tiles', 0)} (requires 2)",
             f"Legacy sharpness: {value(quality, 'sharpness')}",
             f"Focus sharpness (isotropic softness): {value(quality, 'focus_sharpness')}",
             f"Motion sharpness (directional smear): {value(quality, 'motion_sharpness')}",
             f"Split confidence: {value(quality, 'sharpness_confidence', 3)} (required >= 0.60)",
             'Confidence 0 means the split estimate is unavailable, not zero sharpness.',
             'Confidence measures fit consistency; it is not a calibrated probability or a diagnosis of the blur cause.',
             f"Split status: {'estimated' if estimated(quality) else 'unavailable'}; {reason(quality)}."]
    if usable(quality):
        lines.append('The values above describe the primary fit. See the four-direction retry and the effective gates below.')
    method = quality.get('sharpness_split_method')
    lines.append(f'Estimation method: {method or "not retained"}')
    if method != METHOD:
        lines.append('Older or missing split measurement: rerun recognition and refresh to measure spatial stability.')
    size = quality.get('sharpness_input_size')
    dimensions = 'x'.join(map(str, size)) if isinstance(size, (list, tuple)) else 'not retained'
    lines.append(f"Measured input: {dimensions}; space: {quality.get('sharpness_space') or 'not retained'}")
    lines.append(f"Region: {quality.get('sharpness_method') or 'not retained'}; "
                 f"supported interior pixels: {value(quality, 'sharpness_pixels', 0)}")
    diagnostics = quality.get('sharpness_split_diagnostics') or {}
    edges, tiles = diagnostics.get('edge_counts'), diagnostics.get('tile_counts')
    if isinstance(edges, list) and isinstance(tiles, list) and len(edges) == len(tiles) == 4:
        lines.append('Reliable edges / tiles by direction (requires >=8 edges and >=2 tiles in each):')
        lines.append('  '+ '; '.join(f'{angle} deg: {edge} / {tile}'
                     for angle, edge, tile in zip((0, 90, 45, 135), edges, tiles)))
    lines.append(f"Fit residual: {value(diagnostics, 'fit_residual', 3)} (required < 0.30)")
    def stability(record):
        from .split_blur import MAX_TILE_RANGE
        for field in ('focus', 'motion'):
            bounds = record.get(field+'_range')
            if isinstance(bounds, list) and len(bounds) == 2 and all(valid(v) for v in bounds):
                lines.append(f"  {field.capitalize()} after omitting a tile: {bounds[0]:.1f}–{bounds[1]:.1f} (maximum span {MAX_TILE_RANGE:g})")
    stability(diagnostics)
    portrait = quality.get('face_sharpness_256')
    if isinstance(portrait, dict):
        lines.append(f"Portrait input 256×256 ({portrait.get('sharpness_method')}), diagnostic comparison")
        lines.append(f"  Sharpness {value(portrait, 'sharpness')} · focus {value(portrait, 'focus_sharpness')} · "
                     f"motion {value(portrait, 'motion_sharpness')} · {portrait.get('sharpness_split_reason')}")
        evidence = portrait.get('sharpness_split_diagnostics')
        if isinstance(evidence, dict):
            lines.append(f"  0°, 90°, 45°, 135° · edge counts {evidence.get('edge_counts')} · tiles {evidence.get('tile_counts')}")
    retry = quality.get('face_edge_retry')
    if isinstance(retry, dict):
        status = 'eligible for split_with_retry' if usable(quality) else 'diagnostic only'
        lines.append(f"Directional mask retry at 112×112 ({status}) · {retry.get('reason')}")
        lines.append(f"  Focus {value(retry, 'focus_sharpness')} · motion {value(retry, 'motion_sharpness')}"
                     f" · fit residual {value(retry, 'fit_residual', 3)}")
        lines.append(f"  0°, 90°, 45°, 135° · edge counts {retry.get('edge_counts')} · tiles {retry.get('tile_counts')}")
        stability(retry)
        partial = retry.get('three_directions')
        if isinstance(partial, dict):
            lines.append(f"Three-direction fit · ranges after omitting one spatial tile at a time "
                         f"({partial.get('tiles', '?')} tiles)")
            for label, key in [('Focus', 'focus_range'), ('Motion', 'motion_range')]:
                bounds = partial.get(key)
                if isinstance(bounds, (list, tuple)) and len(bounds) == 2 and all(valid(v) for v in bounds):
                    lines.append(f"  {label} {bounds[0]:.1f}–{bounds[1]:.1f}")
        elif 'three_directions' in retry:
            lines.append("Three directions had support, but the tile checks could not produce a valid range.")
    elif size == [112, 112] and not portrait and quality.get('sharpness_split_reason') in (
            'insufficient_edge_support', 'no_foreground_interior'):
        lines.append("Face retry evidence was not retained. Rerun recognition for this scene to collect it.")
    return lines


def decision_text(admission):
    from .admission_panel import SOURCES
    lines = describe(admission.get('sharpness') or {})
    lines.extend(('', 'Sharpness gates by stage'))
    for group in admission.get('groups', []):
        checks = [row for row in group['checks'] if row['parameter'].endswith('_sharpness')]
        if not checks:
            continue
        lines.extend(('', group['stage'], SOURCES[group['configuration_source']]))
        for row in checks:
            lines.append(f"[{row['status'].upper()}] {row.get('yaml_parameter', row['parameter'])}: "
                         f"{value(row, 'measured')} {row['operator']} {row['threshold']}")
            if row.get('note'):
                lines.append(row['note'])
    return '\n'.join(lines)
