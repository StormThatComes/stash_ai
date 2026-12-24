"""Readable retained blur measurements, separate from admission/advice gates."""
from itertools import groupby

from .sharpness_gates import (SPLIT_MODES, allows_missing_sharpness, detail_metrics, directional_score,
                              estimated, gate_quality, legacy_score, valid)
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
FIELDS = ('kim_blur', 'body_edge_width', 'regional_sharpness', 'regional_sharpness_regions', 'regional_detail',
          'texture_sharpness', 'texture_sharpness_regions', 'face_texture',
          'directional_sharpness', 'directional_sharpness_angle', 'directional_sharpness_tiles', 'face_profile', 'detail_sharpness', 'detail_sharpness_tiles', 'sharpness_preview', 'sharpness_preview_status', 'sharpness', 'focus_sharpness', 'motion_sharpness', 'sharpness_confidence',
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
    if key == 'directional_sharpness':
        measured = directional_score(quality)
        # A small positive score still participates in admission.
        if measured is not None and measured < 10**-precision:
            return f'{measured:.4g}'
    else:
        measured = legacy_score(quality, {}) if key == 'sharpness' else quality.get(key)
    return f'{measured:.{precision}f}' if valid(measured) else 'unavailable'


def gate_note(quality, settings):
    mode = settings.get('sharpness_mode', 'legacy')
    selected = gate_quality(quality, mode)
    if selected is not quality:
        return f"Split uses four-direction face retry. Primary: {reason(quality)}. Retry confidence {value(selected, 'sharpness_confidence', 3)}."
    if mode == 'edge_width':
        return 'Interior 10–90% edge width in encoder pixels. Smaller is sharper. Missing support skips this check. Outline is diagnostic only.'
    if mode == 'detail':
        metrics = detail_metrics(settings, quality.get('face_profile') is True)
        if metrics and allows_missing_sharpness(quality, settings):
            return 'Kim is required. Compare each supported detail score and skip missing scores.'
        if metrics:
            return 'Requires at least one measured score from '+', '.join(metrics)+'.'
        return 'All applicable detail floors are off. No measurement is required.'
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


def edge_lines(quality):
    evidence = quality.get('body_edge_width')
    if not isinstance(evidence, dict):
        return ['Body edge widths unavailable. Rescan to measure them.']
    reasons = {'mask_disabled': 'mask use for sharpness was disabled', 'mask_unavailable': 'foreground mask unavailable',
               'no_outer_contour': 'no exterior silhouette in the crop',
               'insufficient_edge_support': 'requires 3 spatially separated tiles in each of 2 directions'}
    lines = []
    for key, label in (('interior', 'Interior'), ('outline', 'Outline (diagnostic only)')):
        region = evidence.get(key)
        region = region if isinstance(region, dict) else {}
        width = region.get('width_px')
        result = f'{width:.2f} px' if valid(width) else 'unavailable · '+reasons.get(region.get('reason'), 'missing evidence')
        lines.append(f"{label} · {result} · {region.get('centers', 0)} centers, {region.get('tiles', 0)} tiles")
        for item in region.get('directions') or ():
            if not isinstance(item, dict) or not valid(item.get('width_px')) or not all(k in item for k in ('angle', 'centers', 'tiles')):
                continue
            lines.append(f"  {item['angle']}° · {item['width_px']:.2f} px · {item['centers']} centers in {item['tiles']} tiles")
    return lines


def regional_lines(quality):
    if quality.get('sharpness_split_reason') == 'mask_unavailable':
        return ['Regional detail unavailable. The required foreground mask is missing.']
    info = quality.get('regional_detail')
    if not isinstance(info, dict):
        return ['Regional detail unavailable. Rescan to collect regional evidence.']
    if info.get('layout') == 'profile' or quality.get('face_profile') is True:
        return ['Regional detail skipped for a profile face.']
    if info.get('layout') == 'unavailable':
        return ['Regional detail unavailable. The input has insufficient region geometry.']
    count = quality.get('regional_sharpness_regions') or 0
    layout = {'pose': 'pose regions', 'silhouette': 'silhouette quadrants', 'frontal': 'frontal face regions'}.get(info.get('layout'), 'regions')
    lines = [f"Regional detail {value(quality, 'regional_sharpness')} · {count} supported {layout} (requires 2)"]
    for name, region in (info.get('regions') or {}).items():
        area = region.get('area') or 0
        pixels = region.get('pixels') or 0
        coverage = f'{pixels}/{area} centers ({pixels/area:.0%})' if area else 'no defined area'
        lines.append(f"  {name.replace('_', ' ').capitalize()} · {value(region, 'score')} · {coverage}")
    return lines


def texture_lines(quality):
    info = quality.get('face_texture')
    if not isinstance(info, dict):
        return ['Fine texture unavailable. Rescan to collect regional texture measurements.']
    if info.get('layout') == 'unavailable':
        return ['Fine texture unavailable. The input has insufficient face geometry.']
    lines = [f"Fine texture {value(quality, 'texture_sharpness')} · "
             f"{quality.get('texture_sharpness_regions', 0)} supported face regions (requires 2)"]
    for name, region in (info.get('regions') or {}).items():
        lines.append(f"  {name.replace('_', ' ').capitalize()} · {value(region, 'score')} · "
                     f"{region.get('patches', 0)}/{region.get('possible', 0)} patches")
    return lines


def kim_lines(quality):
    from .kim_policy import METHOD, score
    record = quality.get('kim_blur')
    if not isinstance(record, dict):
        return ['No Kim measurement recorded. Enable measurement and rescan this scene to collect it.']
    if record.get('method') != METHOD:
        return ['Unrecognized Kim measurement version.']
    region = {'faceocc_mask': 'visible face mask', 'face_ellipse': 'face ellipse',
              'sam_mask': 'person mask', 'person_crop': 'person box'}.get(record.get('region'), 'unavailable')
    if record.get('status') != 'measured':
        reasons = {'empty_region': 'empty subject region', 'mask_unavailable': 'required mask unavailable',
                   'invalid_landmarks': 'invalid face landmarks', 'model_unavailable': 'model unavailable',
                   'invalid_probabilities': 'invalid class probabilities'}
        return [f"Kim blur unavailable · {reasons.get(record.get('status'), 'unknown reason')} · region {region}"]
    def number(channel):
        v = score(record, channel)
        return 'unavailable' if v is None else f'{v:.6f}'
    return [f"Blur {number('blur')}   Motion {number('motion')}   Defocus {number('defocus')}   Sharp {number('sharp')}",
            f"Region · {region}. Scores are mean pixel probabilities. Blur is motion + defocus."]


def describe(quality, *, kind=None):
    lines = ['Sharpness measurements (0-100; higher means sharper)',
             f"Multiscale detail: {value(quality, 'detail_sharpness')} · informative tiles: {value(quality, 'detail_sharpness_tiles', 0)} (requires 2)",
             f"Legacy sharpness: {value(quality, 'sharpness')}",
             f"Focus sharpness (isotropic softness): {value(quality, 'focus_sharpness')}",
             f"Motion sharpness (directional smear): {value(quality, 'motion_sharpness')}",
             f"Split confidence: {value(quality, 'sharpness_confidence', 3)} (required >= 0.60)",
             'Confidence 0 means the split estimate is unavailable, not zero sharpness.',
             'Confidence measures fit consistency; it is not a calibrated probability or a diagnosis of the blur cause.',
             f"Split status: {'estimated' if estimated(quality) else 'unavailable'}; {reason(quality)}."]
    body = kind in ('person', 'body') or quality.get('sharpness_input_size') == [384, 384] or quality.get('body_edge_width')
    if body:
        lines.extend(['Body edge widths (10–90% in encoder pixels, smaller is sharper)', *edge_lines(quality)])
        if quality.get('regional_detail'):
            lines.extend(['Historical body Regional measurement', *regional_lines(quality)])
    else:
        lines.extend(regional_lines(quality))
        lines.extend(texture_lines(quality))
    tiles = quality.get('directional_sharpness_tiles')
    if directional_score(quality) is not None:
        lines.append(f"Weakest supported direction: {value(quality, 'directional_sharpness')} at "
                     f"{quality.get('directional_sharpness_angle')}° across {tiles} tiles.")
    elif type(tiles) is int and tiles >= 2 and quality.get('directional_sharpness') in (None, 0):
        lines.append('Directional detail unavailable. Reblurring showed no measurable energy loss '
                     f'in the weakest direction across {tiles} tiles.')
    else:
        lines.append('Directional detail unavailable (requires two informative tiles in a direction and a scan recording this measurement).')
    if usable(quality):
        lines.append('The values above describe the primary fit. The retry scores are listed below.')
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
    lines.extend(['Kim blur model (0–1)', *kim_lines(quality)])
    return lines


METRICS = {'kim_blur': 'Blur', 'kim_motion': 'Motion', 'kim_defocus': 'Defocus', 'detail_evidence': 'Detail evidence', 'edge_width_px': 'Interior edge width', 'regional_sharpness': 'Regional detail', 'texture_sharpness': 'Fine texture', 'directional_sharpness': 'Directional detail', 'sharpness': 'Legacy', 'detail_sharpness': 'Detail',
           'focus_sharpness': 'Focus', 'motion_sharpness': 'Motion'}
METHOD_LABELS = {'kim': 'Kim blur', 'edge_width': 'Body edge width', 'face_texture': 'Regional fine texture', 'regional_detail': 'Primary regional measurement', 'directional_detail': 'Primary directional measurement', 'legacy': 'Legacy mode', 'detail': 'Detail evidence', 'split_primary': 'Primary split',
           'split_retry': 'Four-direction face retry', 'legacy_fallback': 'Legacy fallback'}
STAGES = {'face_person_association': 'Face-associated body', 'face_detection': 'Face scan', 'face_auxiliary_quality': 'Face auxiliary',
          'face_anchor_quality': 'Face anchor', 'independent_person_collection': 'Body collection',
          'person_anchor_quality': 'Body anchor'}


def comparison(row):
    score, floor = row['measured'], row['threshold']
    if row['sharpness_metric'] == 'kim_measurement':
        if not floor:
            return 'Kim measurement off'
        return 'Complete Kim measurement' if score else 'Required Kim measurement unavailable or incomplete'
    metric = METRICS[row['sharpness_metric']]
    if row.get('sharpness_source') == 'kim':
        if row['status'] == 'not_evaluated':
            return f'{metric} unavailable (maximum {floor:g}, comparison skipped)'
        measured = 'unavailable' if score is None else f'{score:.6f}'
        if not floor:
            return f'{metric} {measured} (maximum off)'
        if score is None:
            return f'{metric} unavailable (maximum {floor:g} requires a score)'
        maximum = f'{floor:.6f}'
        if score != floor and measured == maximum:
            measured, maximum = repr(score), repr(floor)
        return f"{metric} {measured} {'≤' if score <= floor else '>'} {maximum}"
    if row['sharpness_metric'] == 'detail_evidence':
        if row['status'] == 'disabled':
            return row['note']
        metrics = ' or '.join(key.split('_')[0].capitalize() for key in row['metrics'])
        return f'{metrics}: {int(score)} supported (requires at least 1)'
    if row['sharpness_metric'] == 'edge_width_px':
        if not floor:
            return f'{metric} · maximum off'
        if score is None:
            return f'{metric} unavailable (comparison skipped, maximum {floor:g} px)'
        operator = '≤' if score <= floor else '>'
        measured, maximum = f'{score:.4g}', f'{floor:.4g}'
        if score != floor and measured == maximum:
            measured, maximum = str(score), str(floor)
        return f'{metric} {measured} {operator} {maximum} px'
    if row['sharpness_metric'] in ('directional_sharpness', 'regional_sharpness', 'texture_sharpness'):
        if score is None:
            return f'{metric} unavailable (comparison skipped, minimum {floor:g})'
        if row['sharpness_metric'] != 'directional_sharpness':
            metric += f" ({row['regions']} supported regions)"
        else:
            metric += f" ({row['angle']}°, {row['tiles']} informative tiles)"
    if score is None and floor and row['status'] == 'disabled':
        return f'{metric} unavailable (comparison skipped, minimum {floor:g})'
    if row['status'] == 'disabled':
        measured = f'{score:.4g}' if score is not None else 'unavailable'
        return f'{metric} {measured} (threshold off)'
    if score is None:
        return f'{metric} unavailable (minimum {floor:g} requires a score)'
    measured, minimum = f'{score:.4g}', f'{floor:.4g}'
    if score != floor and measured == minimum:
        measured, minimum = str(score), str(floor)
    operator = '≥' if row['status'] == 'pass' else '<'
    return f'{metric} {measured} {operator} {minimum}'


def gate_summary(admission, *, parameters=False):
    from .admission_panel import SOURCES
    lines = []
    for group in admission.get('groups', ()):
        stage = group['stage']
        if stage == 'face_person_association':
            lines.append('Body collection · Face-associated observation inherits face admission.')
        rows = [r for r in group['checks'] if 'sharpness_metric' in r]
        if not rows:
            continue
        lines.append(f"{STAGES.get(stage, stage)} · {SOURCES[group['configuration_source']]}")
        for (source, role), checks in groupby(rows, lambda r: (r['sharpness_source'], r.get('sharpness_role'))):
            checks = list(checks)
            label = METHOD_LABELS[source]
            if stage == 'face_anchor_quality':
                label = f"{role.capitalize()} requirement · {label}"
            if checks[0]['parameter'].endswith('.profile_min_sharpness'):
                label += ' (profile floor)'
            def status(row):
                if row['status'] == 'disabled' and row['threshold'] and row['measured'] is None:
                    return 'SKIPPED'
                return row['status'].upper()
            scores = ' · '.join(f"[{status(r)}] {comparison(r)}" for r in checks)
            lines.append(f'  {label} · {scores}')
            if parameters:
                lines.append('    ' + ' · '.join(r.get('yaml_parameter', r['parameter']) for r in checks))
                if source in ('split_retry', 'legacy_fallback'):
                    lines.append('    ' + checks[0]['note'])
    if not lines:
        return ''
    kind = admission.get('evidence_kind')
    header = 'Sharpness gates by stage'
    if kind == 'face':
        profile = (admission.get('sharpness') or {}).get('face_profile')
        kind = {True: 'profile face', False: 'frontal face'}.get(profile, 'face')
    if kind:
        header += f' · {kind}'
    if any(row.get('sharpness_metric') == 'motion_sharpness'
           for group in admission['groups'] for row in group['checks']):
        lines.append('Focus measures softness in all directions. A high Motion score means little estimated directional smear.')
    return '\n'.join([header, *lines])


def decision_text(admission):
    gates = gate_summary(admission, parameters=True) or 'No sharpness thresholds available for this observation.'
    return '\n'.join([gates, '', 'Recorded measurements (primary input unless labeled otherwise)',
                      *describe(admission.get('sharpness') or {}, kind=admission.get('evidence_kind'))])
