"""Explain retained admission measurements without rerunning models or matching."""
import json
import math
from types import SimpleNamespace

from .body_overlap import admission_overlap
from .person_anchor import pixels
from .pose_policy import anchor_pose_limit, measurement_required
from .visibility import cached
from .sharpness_details import summary as sharpness_summary, gate_note


def check(parameter, measured, threshold, operator='>=', *, enabled=True, note=None):
    """A boundary applies to this gate only, not to the whole detection pipeline."""
    numeric = type(measured) in (int, float) and math.isfinite(measured) and measured >= 0
    valid = type(measured) is bool if operator == '==' else numeric
    result = dict(parameter=parameter, measured=measured if valid else None,
                  threshold=threshold, operator=operator, status='unknown',
                  margin=None, parameter_requirement=None)
    if not enabled:
        result['status'] = 'disabled'
    elif valid:
        passed = (measured >= threshold if operator == '>=' else
                  measured > threshold if operator == '>' else
                  measured <= threshold if operator == '<=' else measured == threshold)
        result['status'] = 'pass' if passed else 'fail'
        if operator != '==':
            result['margin'] = measured-threshold if operator in ('>', '>=') else threshold-measured
            result['parameter_requirement'] = dict(
                operator={'<=': '>=', '>=': '<=', '>': '<'}[operator], boundary=measured)
    if note:
        result['note'] = note
    return result


def group(name, checks, *, source='current_configuration', note=None, context=None):
    states = {row['status'] for row in checks}
    status = ('fail' if 'fail' in states else 'unknown' if 'unknown' in states else
              'disabled' if states == {'disabled'} else 'pass')
    return dict(stage=name, configuration_source=source, status=status, checks=checks,
                **({'note': note} if note else {}), **({'context': context} if context else {}))


def report(config, **result):
    """Keep internal keys for advice, and public names for every presentation."""
    from .config_layout import public_path
    def name(path):
        if getattr(config, 'document_version', 1) == 2:
            try:
                return public_path(path)
            except KeyError:
                pass  # Mandatory geometry checks have no YAML parameter.
        return path
    for stage in result['groups']:
        for row in stage['checks']:
            row['yaml_parameter'] = name(row['parameter'])
        if 'context' in stage:
            stage['context'] = {name(k): v for k, v in stage['context'].items()}
    return result


class Policies:
    """Resolve hashes against saved effective configurations, once per report.

    Matching a hash verifies the settings, not which run created an observation.
    Missing/old snapshots never get silently filled with today's defaults.
    """
    def __init__(self, db, config, scope, namespace):
        self.db, self.config, self.scope, self.namespace = db, config, scope, namespace
        self.saved = None
        self.cache = {}

    def fingerprint(self, config, kind):
        if kind == 'face':
            from .scanning import scan_identity
            return scan_identity(config, self.namespace)
        if kind == 'body':
            from .body_observations import contract
        else:
            from .person_signal import contract
        return contract(config)

    def resolve(self, kind, fingerprint):
        key = kind, fingerprint
        if key in self.cache:
            return self.cache[key]
        if self.fingerprint(self.config, kind) == fingerprint:
            result = self.config, 'current_configuration_hash_verified'
        else:
            if self.saved is None:
                self.saved = []
                for row in self.db.execute('SELECT config FROM runs WHERE scope=? ORDER BY started DESC,id', (self.scope,)):
                    try:
                        data = json.loads(row['config'])['effective']
                        if isinstance(data, dict):
                            self.saved.append(SimpleNamespace(data=data))
                    except (KeyError, TypeError, ValueError):
                        continue
            result = self.config, 'current_configuration_only_historical_unavailable'
            for candidate in self.saved:
                try:
                    if self.fingerprint(candidate, kind) == fingerprint:
                        result = candidate, 'retained_configuration_hash_verified'
                        break
                except (KeyError, TypeError, ValueError, AttributeError):
                    continue
        self.cache[key] = result
        return result


def kim_checks(quality, settings, path, *, current=None):
    from .kim_policy import CAPS, measured as kim_measured, score
    rows = []
    available = kim_measured(quality.get('kim_blur'))
    if settings.get('measure_kim_blur') or current and current.get('measure_kim_blur'):
        required = settings.get('measure_kim_blur', False)
        row = check(path + 'measure_kim_blur', available, required, '==', enabled=required,
                    note='Kim requires complete scores even when all three maxima are zero.')
        row.update(sharpness_metric='kim_measurement', sharpness_source='kim')
        if current is not None and current.get('measure_kim_blur', False) != required:
            now = current.get('measure_kim_blur', False)
            row.update(current_threshold=now, current_status=('pass' if available else 'fail') if now else 'disabled')
        rows.append(row)
    for key, channel in CAPS.items():
        if key not in settings:
            continue
        maximum = settings[key]
        measured = score(quality.get('kim_blur'), channel) if available else None
        row = check(path + key, measured, maximum, '<=', enabled=bool(maximum))
        if maximum and measured is None:
            # A required measurement can fail once. No numeric maximum was exceeded.
            row.update(status='not_evaluated' if settings.get('measure_kim_blur') else 'fail',
                       note='No complete Kim measurement to compare with this maximum.')
        row.update(sharpness_metric='kim_' + channel, sharpness_source='kim')
        if current is not None and key in current and current[key] != maximum:
            now = check(path + key, measured, current[key], '<=', enabled=bool(current[key]))
            row.update(current_threshold=current[key], current_status='not_evaluated' if now['status'] == 'unknown' else now['status'])
        rows.append(row)
    return rows


def sharpness_checks(quality, settings, path, prefix='', legacy='min_sharpness'):
    from .sharpness_gates import (SPLIT_MODES, SUPPORTED_SCORES, detail_evidence, detail_metrics, floors,
                                  gate_quality, interior_width, legacy_score, allows_missing_sharpness, policy)
    selected = dict(settings) if not prefix else policy(settings, prefix, legacy)
    note = gate_note(quality, selected)
    mode = selected.get('sharpness_mode', 'legacy')
    effective = gate_quality(quality, mode)
    optional = allows_missing_sharpness(quality, selected)
    rows = []
    if mode == 'detail':
        count = detail_evidence(quality, selected)
        metrics = detail_metrics(selected, quality.get('face_profile') is True)
        required = bool(metrics) and not optional
        row = check(path+prefix+'sharpness_mode', count, int(required), enabled=required, note=note)
        row.update(sharpness_metric='detail_evidence', sharpness_source='detail', sharpness_role=prefix.rstrip('_'),
                   parameter_requirement=None, metrics=list(metrics))
        rows.append(row)
    for key, metric, floor in floors(effective, selected):
        parameter = legacy if key == 'min_sharpness' else prefix+key
        if key == 'min_sharpness' and quality.get('face_profile') and selected.get('profile_min_sharpness') is not None:
            parameter = 'profile_min_sharpness'
        source = mode
        if mode in SPLIT_MODES and metric not in SUPPORTED_SCORES:
            if metric == 'sharpness':
                source = 'legacy_fallback'
            else:
                source = 'split_primary' if effective is quality else 'split_retry'
        if metric == 'edge_width_px':
            measured = interior_width(quality)
            row = check(path+parameter, measured, floor, '<=', enabled=bool(floor) and measured is not None, note=note)
        elif metric in SUPPORTED_SCORES:
            source = {'directional_sharpness': 'directional_detail', 'regional_sharpness': 'regional_detail',
                      'texture_sharpness': 'face_texture'}[metric]
            measured = SUPPORTED_SCORES[metric](quality)
            row = check(path+parameter, measured, floor, enabled=measured is not None)
            if metric in ('regional_sharpness', 'texture_sharpness'):
                row['regions'] = quality.get(metric+'_regions')
            else:
                row['angle'] = quality.get('directional_sharpness_angle')
                row['tiles'] = quality.get('directional_sharpness_tiles')
        else:
            measured = legacy_score(effective, selected) if metric == 'sharpness' else effective.get(metric)
            skipped = measured is None and optional
            row = check(path+parameter, measured, floor, enabled=bool(floor) and not skipped, note=note)
        if floor and measured is None and optional:
            row['note'] = 'Comparison skipped. Kim is required and this score is unavailable.'
        row.update(sharpness_metric=metric, sharpness_source=source)
        if prefix:
            row['sharpness_role'] = prefix.rstrip('_')
        rows.append(row)
    return rows


def face(quality, geometry, config, policies, fingerprint):
    scan, source = policies.resolve('face', fingerprint)
    d, c = scan.data['detection'], config.data['clustering']
    visible = quality.get('visible_face_fraction') if cached(quality) else None
    score = geometry[14] if isinstance(geometry, list) and len(geometry) == 15 else None
    visibility = quality.get('visibility') or {}
    coverage = visibility.get('source_fraction', quality.get('visibility_source_fraction'))
    visibility_note = quality.get('visibility_geometry_error', 'Requires a retained valid visibility measurement.')
    if failure := quality.get('visibility_failure'):
        visibility_note += f" Initial geometry failed ({failure})."
        if visible is None:
            visibility_note += ' Visibility could not be measured. No occlusion percentage is inferred.'
    if quality.get('mesh_retry_enabled') is False:
        visibility_note += ' Second mesh crop disabled.'
    if isinstance(quality.get('mesh_retry_checks'),dict):
        visibility_note += ' Retry checks · ' + ', '.join(
            f"{gate} {'pass' if ok else 'fail'}" for gate,ok in quality['mesh_retry_checks'].items())+'.'
    if visible is not None and visible < (d.get('min_visible_face_fraction') or 0):
        visibility_note += ' Measured visible fraction below the configured floor.'
    if quality.get('mesh_primary_error'):
        visibility_note = f"MediaPipe: {quality['mesh_primary_error']} 3DDFA-V2: {visibility_note}"
    if coverage is not None:
        visibility_note += f' Face region inside the source: {coverage:.2%}.'
    if visibility.get('region_method'):
        visibility_note += ' Region: '+visibility['region_method']+'.'
    if visibility.get('region_fallback_reason'):
        visibility_note += ' Fallback: '+visibility['region_fallback_reason']
    if quality.get('mesh_retry_skip') or quality.get('mesh_retry_result')=='wide_crop_not_isolated':
        gate = quality.get('mesh_retry_skip') or 'wide_crop_not_isolated'
        visibility_note += f" Second mesh crop skipped ({gate.replace('_',' ')})."
    elif quality.get('mesh_retry_result'):
        visibility_note += f" Second mesh crop at {quality.get('mesh_retry_scale')}× gave {quality['mesh_retry_result']}."
    source_floor = d.get('min_face_source_fraction')
    checks = [
        check('detection.score_threshold', score, d['score_threshold'], '>'),
        check('detection.small_query_min_pixels', quality.get('pixels'), d['small_query_min_pixels'],
              note='Attachment only. Requires two independent strict anchors.')
        if quality.get('small_face_query') and d.get('small_query_min_pixels') is not None else
        check('detection.min_face_pixels', quality.get('pixels'), d['min_face_pixels']),
        *sharpness_checks(quality, d, 'detection.'),
        *kim_checks(quality, d, 'detection.', current=config.data['detection']),
        check('detection.require_complete_face', quality.get('complete'), d['require_complete_face'], '==', enabled=d['require_complete_face']),
        check('detection.max_pose_deviation', quality.get('pose_deviation'), d['max_pose_deviation'], '<=',
              enabled=d['max_pose_deviation'] is not None),
        check('detection.min_face_source_fraction', coverage, source_floor, '>' if source_floor == 0 else '>=',
              enabled=measurement_required(scan) and source_floor is not None,
              note='A nonempty source region is required even at zero.'),
        check('detection.min_visible_face_fraction', visible, d['min_visible_face_fraction'],
              enabled=measurement_required(scan), note=visibility_note),
        check('alignment_valid', quality.get('alignment_valid'), True, '==',
              note='Mandatory geometry gate: finite alignment, real source coverage and landmarks within the face box (5% edge tolerance). No YAML switch.'),
        check('landmarks_inside', quality.get('landmarks_inside'), True, '==',
              enabled=d['max_pose_deviation'] is not None, note='Required when the detection pose limit is enabled.'),
    ]
    groups = [group('face_detection', checks, source=source,
        context={'detection.'+key: d[key] for key in ('nms_threshold', 'max_faces_per_frame')},
        note='NMS and result limits depend on other detections; their boundary cannot be recovered from one retained crop.')]
    for role in ('anchor', 'auxiliary'):
        checks = []
        for suffix, field in (('face_pixels', 'pixels'),):
            keys = ['min_auxiliary_'+suffix] + (['min_anchor_'+suffix] if role == 'anchor' else [])
            for key in keys:
                floor = c[key]
                checks.append(check('clustering.'+key, quality.get(field), floor, enabled=bool(floor)))
        for r in (('auxiliary', 'anchor') if role == 'anchor' else ('auxiliary',)):
            checks.extend(sharpness_checks(quality, c, 'clustering.', r+'_', 'min_'+r+'_sharpness'))
        keys = ['min_auxiliary_visible_face_fraction'] + (['min_anchor_visible_face_fraction'] if role == 'anchor' else [])
        for key in keys:
            checks.append(check('clustering.'+key, visible, c[key], enabled=bool(c[key])))
        if role == 'anchor':
            if quality.get('mesh_retry_query'):
                checks.append(check('detection.mesh_retry_query_only', True, False, '==',
                    note='Recovered mesh query. Requires two independent strict anchors and cannot be an anchor.'))
            maximum = c['max_anchor_pose_deviation']
            checks.append(check('clustering.max_anchor_pose_deviation', quality.get('pose_deviation'), maximum, '<=',
                                enabled=maximum is not None))
            cap = anchor_pose_limit(quality, c)
            if cap != maximum:
                checks.append(check('clustering.small_anchor_max_pose_deviation',
                                    quality.get('pose_deviation'), cap, '<=',
                                    note='Additional pose limit for anchors under 32 source pixels.'))
        groups.append(group('face_'+role+'_quality', checks,
            note='Additional current quality gates after scan admission; passing does not establish identity membership.'))
    return report(config, evidence_kind='face', groups=groups, sharpness=sharpness_summary(quality))


def person(metadata, config, policies, fingerprint, *, independent=False, face_evidence=None, observation=None):
    collected, source = policies.resolve('body' if independent else 'person', fingerprint)
    settings = collected.data['sapiensid']
    person = metadata.get('person') or {}
    quality = metadata.get('quality') or {}
    pose = settings['pose']
    checks = [
        check('sapiensid.pose.score_threshold', person.get('score'), pose['score_threshold'], '>'),
        check('sapiensid.pose.keypoint_score_threshold', None, pose['keypoint_score_threshold'], '>',
              note='Individual raw keypoint confidences are not retained; accepted coordinates alone cannot recover them.'),
    ]
    groups = [group('person_detection', checks, source=source,
        context={'sapiensid.pose.'+key: pose[key] for key in ('nms_threshold', 'max_people_per_frame')},
        note='Keypoint confidence filters individual points. NMS/result limits depend on the entire frame.')]
    if independent:
        collection = settings['collection']
        checks = [check('sapiensid.collection.'+key, value, collection[key], op)
            for key, value, op in (
                ('min_person_pixels', pixels(metadata), '>='),
                ('min_keypoints', quality.get('keypoints'), '>='))]
        checks.extend(sharpness_checks(quality, collection, 'sapiensid.collection.'))
        checks.extend(kim_checks(quality, collection, 'sapiensid.collection.', current=config.data['sapiensid']['collection']))
        skipped = quality.get('overlap_skipped_peer_indices', [])
        maximum = admission_overlap(quality)
        overlap_check = check('sapiensid.collection.max_overlap', maximum, collection['max_overlap'], '<=',
                              enabled=not skipped or maximum is not None)
        notes = []
        if quality.get('collection_failures'):
            notes.append('Recorded collection checks outside limits include ' +
                         ', '.join(quality['collection_failures']) + '.')
        if 'overlap_peer_index' in quality:
            notes.append(f"Maximum against P{quality['overlap_peer_index']} in this cue "
                         f"using {quality['overlap_pair_basis']}. Pair box overlap "
                         f"{quality['overlap_pair_box_fraction']:.2%}.")
            if quality.get('overlap_peer_observation'):
                notes.append(f"Peer observation {quality['overlap_peer_observation']}.")
        if quality.get('admission_overlap_basis') in ('peer_mask_in_box', 'mixed'):
            notes.append("For peers with a usable mask, measured the fraction of this person's box covered by their mask.")
        if skipped:
            peers = ', '.join(f'P{index}' for index in skipped)
            notes.append(f"This person has a valid mask. Skipped peers without a usable mask ({peers}).")
        if notes:
            overlap_check['note'] = ' '.join(notes)
        checks.append(overlap_check)
        for row in checks:
            if row['parameter'].endswith('.min_sharpness') and 'sharpness_pixels' in quality:
                detail = person.get('pose_refinement', {})
                row['note'] += (f" Method {quality.get('sharpness_method', 'unknown')}, "
                               f"{quality['sharpness_pixels']} interior pixels. "
                               f"Pose {detail.get('status', 'unavailable')}.")
                if detail.get('reason'):
                    row['note'] += ' ' + detail['reason'] + '.'
        groups.append(group('independent_person_collection', checks, source=source,
            note='An ambiguous face/person association can also reject the observation.'))
    else:
        collection = settings['collection']
        checks = [check('unique_face_person_association', bool(person) if 'person' in metadata else None, True, '==')]
        if collection.get('measure_kim_blur'):
            checks.extend(sharpness_checks(quality, collection, 'sapiensid.collection.'))
        checks.extend(kim_checks(quality, collection, 'sapiensid.collection.', current=config.data['sapiensid']['collection']))
        groups.append(group('face_person_association', checks, source=source,
            note='Face-associated evidence inherits face admission. With body Kim enabled, measured body sharpness limits also apply.'))
    identity = config.data['sapiensid']['identities']
    from .person_anchor import anchor_gate
    gate = anchor_gate(metadata, identity, face_evidence=face_evidence)
    floor = identity['anchor_min_person_pixels']
    checks = [check('sapiensid.identities.anchor_min_person_pixels', pixels(metadata), floor, enabled=floor is not None)]
    checks.extend(check('sapiensid.identities.'+key, gate.get(field), identity[key])
                  for key, field in (('anchor_min_keypoints', 'keypoints'),))
    checks.extend(sharpness_checks(quality, identity, 'sapiensid.identities.', 'anchor_', 'anchor_min_sharpness'))
    groups.append(group('person_anchor_quality', checks,
        note='Current quality gates only. Face authority, complete evidence, support and matching are separate requirements.'))
    from .pose_anchor_rules import retained_profiles
    profiles = retained_profiles(person, identity.get('anchor_keypoint_rules',{}))
    if profiles:
        checks[1]['note'] = 'Retained pose before face supplementation · ' + ' | '.join(
            ('retained' if not p['presence'] and not p['visibility'] else
             ' '.join(f"{key} > {p[key]:g}" for key in ('presence','visibility') if p[key])) +
            f" → {p['points']} points, " + ('regions pass' if p['eligible'] else 'missing '+', '.join(p['missing']))
            for p in profiles)
    regional = gate['keypoint_rules']
    for mode in ('all', 'any'):
        rows = regional[mode]
        if not rows:
            continue
        checks = [dict(check(row['parameter'], row['measured'], row['minimum'], enabled=row['minimum'] > 0),
                       label=row['label'], points=row['points'], present=row['present']) for row in rows]
        for checked, rule in zip(checks, rows):
            if 'point_sources' in rule:
                checked['point_sources'] = rule['point_sources']
                recovered = [name for name, source in rule['point_sources'].items() if source == 'face_detector']
                fallback = regional['face_landmark_fallback']
                outcome = ', '.join(recovered) if recovered else str(fallback.get('reason') or fallback['skipped'] or 'not needed')
                checked['note'] = 'Face detector fallback: '+outcome+'.'
                if requested := fallback.get('requested'):
                    checked['note'] += ' Missing in pose · '+', '.join(requested)+'.'
                if 'face_score' in fallback:
                    checked['note'] += f" Confidence {fallback['face_score']:.4f}, minimum {fallback['min_face_score']:g}."
                if fallback.get('face_observation'):
                    checked['note'] += f" Linked face: {fallback['face_observation']}."
                if fallback.get('face_rejection'):
                    checked['note'] += f" Face admission rejection: {fallback['face_rejection']}."
                if recovered:
                    checked['note'] += ' Original pose points and encoder count unchanged.'
                elif fallback.get('reason') == 'linked_face_score':
                    checked['note'] += f" Detection score {fallback['face_score']:g} < {fallback['min_face_score']:g}."
        summary = group('person_anchor_keypoints_'+mode, checks,
            note=('Every rule must pass.' if mode == 'all' else 'At least one rule must pass; other failed alternatives do not reject the anchor.')+
                 ' Counts use detected pose points inside the person crop, before the encoder filters the nose and eyes. A minimum of zero adds no requirement.'+
                 (' Missing head points may use the separately verified face detector evidence shown below.'
                  if 'face_landmark_fallback' in regional else ''))
        passed = all(row['passed'] for row in rows) if mode == 'all' else any(row['passed'] for row in rows)
        if passed:
            summary['status'] = 'pass'
        elif mode == 'any':
            summary['status'] = 'unknown' if any(row['measured'] is None for row in rows) else 'fail'
        groups.append(summary)
    result = report(config, evidence_kind='person', route='independent' if independent else 'face_associated',
                    groups=groups, anchor_gate=gate, sharpness=sharpness_summary(quality))
    if profiles:
        result['retained_pose_profiles'] = profiles
    if independent and observation is not None:
        from .body_diagnostics import diagnosis
        geometry = observation['geometry']
        if isinstance(geometry, str):
            try:
                geometry = json.loads(geometry)
            except (ValueError, RecursionError):
                geometry = None
        verified = collection if source.endswith('_hash_verified') else None
        result['diagnosis'] = diagnosis(observation['rejected'], quality, geometry,
                                         linked=observation['face'] is not None, collection=verified)
        mask = quality.get('rf_quality') or {}
        if isinstance(mask, dict) and mask.get('reason'):
            result['diagnosis']['mask_reason'] = mask['reason']
    return result
