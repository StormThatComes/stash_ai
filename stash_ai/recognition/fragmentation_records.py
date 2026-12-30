"""Small, explicitly projected records for a shareable fragmentation review."""
from collections import Counter
import hashlib
import json
import math
import re

from . import admission_report, body_identity, body_observations, person_signal
from .assignment_explanation import (BODY_MEASUREMENTS, references, terminal_body_evidence,
                                     terminal_body_proof, terminal_face_evidence)
from .clustering import matching_policy
from .decision_contexts import unpack_many
from .face_landmark_fallback import body_face_sql
from .inspection_runtime import check_cancelled
from .reference_roles import latest_candidate_rowid, strict_sql


def key(kind, value):
    """Stable joins between reports without publishing internal addresses."""
    if value is not None:
        return kind + hashlib.sha256(str(value).encode()).hexdigest()[:20]


def obs(value):
    return key('o', value)


def person(value):
    return key('p', value)


def code(value):
    if isinstance(value, str) and re.fullmatch('[a-z][a-z0-9_]{0,87}', value):
        return value


def numeric(value):
    return type(value) in (int, float, bool) and math.isfinite(value)


def numbers(record, fields):
    return {k: record[k] for k in fields if numeric(record.get(k))}


def settings(data):
    """Whitelist scalar matching options, including the historical effective YAML."""
    from .config import defaults
    model = defaults()
    result = {}
    enums = {'metric', 'sharpness_mode', 'anchor_sharpness_mode', 'auxiliary_sharpness_mode',
             'scene_bonus_mode', 'alignment_filter', 'detector', 'recognizer', 'backend', 'mode',
             'visibility_region', 'sharpness_metric', 'first_pass_resize', 'first_pass_padding',
             'variant', 'first_pass_upscale', 'first_pass_downscale', 'upscale', 'downscale',
             'rf_contact_mesh_mode', 'rf_contact_mesh_trigger'}
    for path in ('models', 'detection', 'recognition', 'clustering', 'sapiensid', 'sapiensid.pose',
                 'sapiensid.pose.refinement', 'sapiensid.pose.deduplication', 'sapiensid.collection',
                 'sapiensid.identities', 'sapiensid.identities.anchor_face_landmark_fallback',
                 'sapiensid.matching', 'sapiensid.global_matching', 'sapiensid.model', 'sapiensid.execution'):
        schema, record = model, data
        for part in path.split('.'):
            schema = schema[part]
            record = record.get(part) or {}
        for name, default in schema.items():
            if name not in record or isinstance(default, (list, dict)):
                continue
            value = record[name]
            if value is None or numeric(value) or name in enums and code(value):
                result[path+'.'+name] = value
    from .pose_anchor_rules import PARAMETER, POINTS, indices, validate
    rules = data.get('sapiensid', {}).get('identities', {}).get('anchor_keypoint_rules')
    if rules:
        try:
            validate(rules)
        except ValueError:
            return result
        for mode in ('all', 'any'):
            for index, rule in enumerate(rules.get(mode, ())):
                result[f'{PARAMETER}.{mode}.{index}'] = dict(min=rule['min'],
                    points=[POINTS[i] for i in indices(rule)])
    return result


QUALITY = ('pixels', 'width', 'height', 'face_profile', 'pose_deviation', 'visible_face_fraction',
           'complete', 'alignment_valid', 'alignment_error', 'landmarks_inside', 'query_only',
           'sharpness', 'sharpness_pixels', 'sharpness_confidence', 'focus_sharpness', 'motion_sharpness',
           'directional_sharpness', 'regional_sharpness', 'texture_sharpness', 'detail_sharpness',
           'keypoints', 'overlap', 'box_overlap', 'admission_overlap', 'detected_people', 'pose_ownership_blocked')
MEASUREMENTS = (*BODY_MEASUREMENTS, 'ranking_score', 'minimum_query_support', 'base_view_threshold',
                'base_view_cohesion_threshold', 'fragment_support', 'support', 'independent_votes',
                'required', 'votes', 'count', 'measured', 'limit', 'partner_score', 'box_overlap',
                'overlap', 'detected_people', 'head_error', 'confirmed', 'eligible', 'margin')


def quality_record(quality):
    result = numbers(quality, QUALITY)
    if isinstance(item := quality.get('single_box_review'),dict):
        result['single_box_review'] = dict(signal=code(item.get('signal')),encoder=code(item.get('encoder')),
            **numbers(item,('separated','mask_valid','unsupported_fraction','alternate_requested')))
    for field in ('embedding_foreground', 'embedding_mask_reason', 'merged_pose_risk','query_only_reason'):
        if value := code(quality.get(field)):
            result[field] = value
    review = quality.get('contact_review')
    if isinstance(review,dict):
        result['contact_summary'] = dict(
            **{name:code(review.get(name)) for name in ('partner_data','separation','priority','risk','orientation')},
            **numbers(review,('mask_peak','box_peak','unverified_box_peak','peer_head_hits')),
            unresolved_peer_overlap=review.get('unresolved_peer_overlap') is True,
            peer_only_joints=[j for j in (review.get('peer_only_joints') or ()) if type(j) is int and 0<=j<17][:17])
    if quality.get('kim_recovery') in ('mask_only','measurement_only','pose_required','other_gates'):
        result['kim_recovery'] = quality['kim_recovery']
    if isinstance(quality.get('collection_failures'), list):
        result['collection_failures'] = [code(c) for c in quality['collection_failures'][:16]
                                         if code(c) and c.startswith('person_')]
    if quality.get('rf_torso_crop_blocker') == 'rival_limb':
        result['rf_torso_crop_blocker'] = 'rival_limb'
    if quality.get('rf_torso_crop') in ('missing_hip_region', 'missing_shoulder_region'):
        result['rf_torso_crop'] = quality['rf_torso_crop']
    if quality.get('rf_overflow_pose') in ('recovered', 'unsupported'):
        result['rf_overflow_pose'] = quality['rf_overflow_pose']
    if isinstance(rf := quality.get('rf_quality'),dict):
        result['rf_quality'] = dict(stage=code(rf.get('stage')), reason=code(rf.get('reason')),
            first_rejection=code(rf.get('first_rejection')), kim_retry_skip=code(rf.get('kim_retry_skip')),
            **numbers(rf, ('matched','fallback','replacement','mask_valid','foreground','attempts','mask_score')))
        projection = result['rf_quality']
        if rf.get('wrist_crop_angle') in (90, 270):
            projection['wrist_crop_angle'] = rf['wrist_crop_angle']
            if rf.get('withheld_ankle') in (15, 16):
                projection['withheld_ankle'] = rf['withheld_ankle']
        if type(rf.get('composite_query')) is int:
            projection['composite_query'] = rf['composite_query']
        if type(rf.get('unassigned_query')) is int:
            projection['unassigned_query'] = rf['unassigned_query']
        if type(rf.get('remeasured_head_roll')) is int:
            projection['remeasured_head_roll'] = rf['remeasured_head_roll']
        if rf.get('remeasured_shoulder') in (5, 6):
            projection['remeasured_shoulder'] = rf['remeasured_shoulder']
        if isinstance(event := rf.get('pose_ownership'), dict) and event:
            safe = numbers(event, ('peer_index', 'pairs_tested', 'retry_count', 'face_anchor', 'late_pass'))
            for field in ('source', 'result', 'rtmo', 'retry_reason', 'exclusive_trial'):
                if value := code(event.get(field)):
                    safe[field] = value
            for field in ('own', 'peer', 'both', 'outside', 'shared', 'withheld'):
                if isinstance(indices := event.get(field), list):
                    safe[field] = [i for i in indices if type(i) is int and 0 <= i < 17][:17]
            distances = event.get('distances_px')
            if (isinstance(distances, list) and len(distances) == len(safe.get('shared', ()))
                    and all(type(d) in (float, int) and math.isfinite(d) and d >= 0 for d in distances)):
                safe['distances_px'] = distances
            projection['pose_ownership'] = safe
        if rf.get('contact_split') == 'exclusive_pose':
            projection['contact_split'] = 'exclusive_pose'
            if type(n := rf.get('exclusive_mask_peers')) is int and n > 0:
                projection['exclusive_mask_peers'] = n
        if isinstance(joints := rf.get('disputed_torso'), list):
            projection['disputed_torso'] = [k for k in joints if type(k) is int and k in (5, 6, 11, 12)][:2]
        projection.update(numbers(rf, ('opposing_prompts_removed',)))
        if isinstance(review := rf.get('torso_review'),dict):
            projection['torso_review'] = dict(reason=code(review.get('reason')),
                **numbers(review,('outside','missed','retained','available')))
        if isinstance(ranking := rf.get('ranking'), dict) and ranking:
            projection['ranking'] = numbers(ranking, ('considered', 'changed', 'peer_signal',
                'face_signal', 'split_signal', 'core_points', 'core_hits', 'spill'))
        for field in ('rerank_skip', 'sam_reason'):
            if value := code(rf.get(field)):
                projection[field] = value
        projection.update(numbers(rf, ('ranked_retained', 'sam_score', 'sam_checked')))
        if isinstance(check := rf.get('recovery_check'), dict):
            result['rf_quality']['recovery_check'] = numbers(check, (
                'score','floor','explicit','own','independent','bilateral','regions','foreign_clear'))
    if isinstance(retry := quality.get('rf_local_retry'),dict):
        result['rf_local_retry'] = dict(kind=code(retry.get('kind')),result=code(retry.get('result')), reason=code(retry.get('reason')),
            **numbers(retry,('mask_valid','face_linked','kim_available')))
        for field in ('prior_kind', 'prior_result', 'face_crop'):
            if value := code(retry.get(field)):
                result['rf_local_retry'][field] = value
        if peer := code(retry.get('peer_result')):
            result['rf_local_retry']['peer_result'] = peer
    if isinstance(probe := quality.get('foreground_probe'),dict):
        result['foreground_probe'] = dict(mode=code(probe.get('mode')), status=code(probe.get('status')),
            **numbers(probe, ('extra_calls','self_score','rival_score')))
    kim = quality.get('kim_blur')
    if isinstance(kim, dict):
        result['kim'] = dict(status=code(kim.get('status')), **numbers(kim, ('blur', 'motion', 'defocus', 'sharp')))
    for field in ('visibility_failure','mesh_retry_result','mesh_retry_skip','query_only_reason'):
        if value := code(quality.get(field)):
            result[field] = value
    result.update(numbers(quality, ('mesh_retry_scale','small_face_query','mesh_retry_query','visibility_source_fraction',
                                    'mesh_presence_logit','visibility_source_pixels','visibility_face_pixels')))
    if code(quality.get('orientation')):
        result['orientation'] = quality['orientation']
    return result


def gates(report):
    """Use Inspect's measured gates and provenance, excluding all free-form notes."""
    return {group['stage']: dict(source=group['configuration_source'], status=group['status'],
            checks={row['yaml_parameter']: [row['status'], row['operator'], row['measured'], row['threshold'],
                                            row['margin']] for row in group['checks']
                    if row['status'] != 'disabled' and all(v is None or numeric(v) for v in
                                                          (row['measured'], row['threshold'], row['margin']))})
            for group in report['groups']}


def comparison(record):
    result = numbers(record, MEASUREMENTS)
    for field in ('reason', 'stage', 'attachment_blocker', 'full_body_reason', 'mode'):
        if value := code(record.get(field)):
            result[field] = value
    if isinstance(bank := record.get('bank_evidence'), dict) and (bank.get('bank_size') or bank.get('influence')):
        result['bank_evidence'] = dict(
            bank=key('b',bank.get('bank_key')), weakest=obs(bank.get('weakest_id')),
            strongest=obs(bank.get('strongest_id')),
            **numbers(bank, ('bank_size','strongest_score','weakest_score')))
        from .body_domain_audit import export
        if bank.get('influence'):
            from .bank_evidence import export_influence
            result['bank_evidence']['influence'] = export_influence(bank['influence'])
        if bank.get('input_pair'):
            result['bank_evidence']['input_pair'] = export(bank['input_pair'])
        if bank.get('uniform'):
            result['bank_evidence']['uniform'] = {
                name:dict(status=code(v.get('status')), **numbers(v, ('mean','minimum','support')))
                for name,v in bank['uniform'].items() if name in ('full','masked')}
    if isinstance(record.get('failed_checks'), list):
        result['failed_checks'] = [c for c in record['failed_checks'] if c in ('score','minimum','support','margin')]
    for field in ('rival', 'candidate_owner', 'rival_cluster', 'query_owner'):
        if isinstance(record.get(field), str):
            result[field] = person(record[field])
    for field in ('peer', 'rival_observation', 'view_rival_observation'):
        if isinstance(record.get(field), str):
            result[field] = obs(record[field])
    if isinstance(rival := record.get('rival_evidence'), dict):
        result['rival_evidence'] = numbers(rival, ('score','minimum','independent_support','admissible',
                                                    'owner_admissible','copresent','witness_cue',
                                                    'runner_without_mode','margin_without_mode','would_pass_margin'))
        if isinstance(rival.get('witness'), str):
            result['rival_evidence'].update(witness=obs(rival['witness']),
                witness_quality=numbers(rival.get('witness_quality', {}), (
                    'width','height','keypoints','overlap','sharpness','detected_people')))
    votes = record.get('query_votes')
    if isinstance(votes, dict):
        result['query_votes'] = dict(numbers(votes, ('independent_support', 'minimum_query_support', 'duplicate_count')),
            duplicates=[dict(observation=obs(r.get('observation')), **numbers(r, ('same_time', 'same_pixels')))
                        for r in votes.get('duplicate_examples', ())[:8]])
        if code(votes.get('mutual_reason')):
            result['query_votes'].update(numbers(votes, ('mutual_score','mutual_threshold')),
                other_cues=[v for v in votes.get('other_cues', ())[:2] if type(v) is int],
                mutual_reason=code(votes['mutual_reason']), canonical_owner=person(votes.get('canonical_owner')),
                prior_owners=[person(v) for v in votes.get('prior_owners', ())[:8]])
    for field in ('match_gate_range', 'cohesion_gate_range'):
        values = record.get(field)
        if isinstance(values, list) and len(values) == 2 and all(map(numeric, values)):
            result[field] = values
    return result


def frozen_review(record):
    if record.get('replay') != 'after_redirect':
        return {}
    result = dict(replay='after_redirect')
    pair = record.get('frozen_pair')
    if isinstance(pair, dict):
        projected = dict(first_blocker=code(pair.get('first_blocker')),
                         **numbers(pair, ('attempts', 'score', 'threshold', 'minimum', 'mean')))
        for name, token in (('owners', person), ('mapped', person), ('witnesses', obs)):
            values = pair.get(name)
            if isinstance(values, (list, tuple)) and len(values) == 2:
                projected[name] = [token(v) for v in values]
        projected.update(numbers(pair, ('internal_floor',)))
        counts = pair.get('blocker_counts')
        if isinstance(counts, dict):
            projected['blocker_counts'] = {k: v for k, v in list(counts.items())[:12]
                                            if code(k) and type(v) is int and v >= 0}
        best = pair.get('best_rejected')
        if isinstance(best, dict):
            projected['best_rejected'] = dict(
                witnesses=[obs(i) for i in best.get('witnesses', ())[:2]],
                blockers=[code(k) for k in best.get('blockers', ())[:12] if code(k)],
                **numbers(best, ('score', 'threshold', 'minimum', 'mean', 'internal_floor', 'mean_margin')))
        result['frozen_pair'] = projected
    return result


def local_merge_proof(item, payload):
    """Keep replay identities distinct from the final durable decision owner."""
    result = numbers(item, ('format', 'same_scene_local', 'cooccurring', 'effective_match_threshold',
                            'effective_cohesion_threshold', 'cooccurrence_merge_threshold',
                            'min_merge_support', 'representative_limit'))
    if isinstance(scores := item.get('scores'), dict):
        result['scores'] = numbers(scores, ('minimum_cross_similarity', 'minimum_cross_mean'))
    # Older retained candidates store the original edge only in the replay chain.
    edge = item
    if 'source' not in item and isinstance(chain := payload.get('replay_merge_chain'), list):
        edge = next((e for e in reversed(chain) if isinstance(e, dict)
                     and e.get('route') == 'same_scene_merge' and e.get('evidence') == item), {})
    for side in ('source', 'target'):
        result[side] = person(edge.get(side))
        if isinstance(group := item.get(side + '_constituents'), dict):
            result[side + '_constituents'] = dict(**numbers(group, ('count',)),
                                                references=key('r', group.get('references')))
    # public_votes already enforces independent time slots AND retained crops.
    if isinstance(votes := item.get('support_cues'), list):
        witnesses = list(dict.fromkeys(v['observation'] for v in votes
                         if isinstance(v, dict) and isinstance(v.get('observation'), str)))
        result.update(independent_cues=len(witnesses), witnesses=[obs(i) for i in witnesses[:16]],
                      witnesses_truncated=len(witnesses) > 16)
    return result


def decision(row, payload, expected, *, body):
    if not row['status']:
        return None
    if body:
        proof = terminal_body_proof(payload)
        metrics, refs = terminal_body_evidence(proof, row['face'])
        route = proof.get('reason')
    else:
        route, proof, metrics = terminal_face_evidence(payload)
        refs = references(proof, 'face')
    measured = comparison(metrics)
    for field in ('stage', 'mode', 'match_gate_range', 'cohesion_gate_range'):
        if field in proof:
            measured.update(comparison({field: proof[field]}))
    result = dict(status=code(row['status']), reason=code(payload.get('reason')), route=code(route),
                  policy=key('m', row['policy']), policy_matches_current=row['policy'] == expected,
                  owner=person(row['decision_owner']), measurements=measured,
                  witness_count=len(refs), unique_witness_count=len({r['observation'] for r in refs}),
                  witnesses_truncated=len(refs)>16, witnesses=[obs(r['observation']) for r in refs[:16]])
    for field in ('track_blocker', 'contact_confirmation', 'cohort_resolution', 'final_recovery',
                  'strict_partition', 'global_view_merge', 'same_scene_merge', 'strict_appearance',
                  'pose_recovery', 'hybrid_query', 'cross_scene', 'anchor_view', 'view_prototype'):
        item = payload.get(field)
        if isinstance(item, dict):
            result[field] = comparison(item)
            if field == 'same_scene_merge':
                result[field].update(local_merge_proof(item, payload))
            if field == 'contact_confirmation':
                if item.get('attachment') in ('corroborated_short_gap', 'corroborated_torso_axis',
                                              'head_over_shoulder_axis'):
                    result[field]['attachment'] = item['attachment']
                if item.get('competing_body'):
                    result[field]['competing_body'] = obs(item['competing_body'])
                if isinstance(check := item.get('attachment_review'), dict):
                    result[field]['attachment_review'] = dict(reason=code(check.get('reason')),
                        **numbers(check, ('eligible','contact_limit','pose_limit','head_limit','head_points','head_error',
                            'probe_count','inside_count','anatomy_min','anatomy_support','corridor_min',
                            'corridor_support','gap_limit','max_gap','strong_gap_geometry','head_mask_connected')))
                    if isinstance(cal := check.get('calibration'), dict):
                        result[field]['attachment_review']['calibration'] = dict(
                            trial=code(cal.get('trial')),
                            blockers=[code(k) for k in cal.get('blockers',[])[:24] if code(k)],
                            **numbers(cal, ('trial_head_limit',)))
                if item.get('attachment') in ('geometry_and_mask','exclusive_head_connected_mask',
                        'peripheral_face_contact','corroborated_shoulder_axis','corroborated_face_contact'):
                    result[field]['attachment'] = item['attachment']
            for name in ('same_frame', 'crowding', 'temporal'):
                if isinstance(item.get(name), dict):
                    result[field][name] = comparison(item[name])
                    contact = item[name]
                    if name=='same_frame':
                        from .contact_face_evidence import READABLE_VERSIONS
                        if contact.get('version') in READABLE_VERSIONS:
                            result[field][name]['version'] = contact['version']
                        if isinstance(pair := item.get('input_comparison'),dict):
                            result[field]['compared_body'] = obs(item.get('compared_body'))
                            result[field]['input_comparison'] = dict(status=code(pair.get('status')),
                                **{view:numbers(pair[view],('linked','inferred'))
                                   for view in ('full','masked') if view in pair})
                        for field_name in ('evidence_gap','link_source','measurement_stage'):
                            if value := code(contact.get(field_name)):
                                result[field][name][field_name] = value
                        result[field].update(numbers(item, ('linked_score','inferred_score')))
                        from .contact_review import signals
                        result[field]['signals'] = signals(item)
                        result[field][name]['upper_checks'] = {
                            k: code(v) for k, v in contact.get('upper_body', {}).get('checks', {}).items()
                            if k in ('mask','head','faces','shoulders','face_landmark_mask')}
                        for source, prefix in ((contact,''), (contact.get('upper_body',{}),'upper_')):
                            if source.get('peers'):
                                result[field][name][prefix+'peers'] = [
                                    dict(reason=code(p.get('reason')), observation=obs(p.get('observation')),
                                         **numbers(p, ('face_pixels','pose_pixels','pose_radius_pixels','face_fraction',
                                                       'pose_fraction','mask_available','head_error','competing_head','landmark_contact','face_edge_only')))
                                    for p in source['peers'][:16]]
                    if name=='temporal' and contact.get('neighbours'):
                        from .sparse_vtt_review import neighbour_status
                        result[field][name]['neighbours'] = [
                            dict(availability=code(neighbour_status(n)), reason=code(n.get('reason')), own=obs(n.get('own_observation')),
                                 rival=obs(n.get('rival_observation')),
                                 **numbers(n, ('cue','gap_seconds','threshold','candidates','own_score','rival_score','credible_rival')))
                            for n in contact['neighbours'][:2]]
    if body:
        result['measurements'].update(comparison({k:proof.get(k) for k in ('failed_checks','query_owner','rival','rival_evidence')}))
        if proof.get('bank_evidence'):
            result['measurements'].update(comparison({'bank_evidence': proof['bank_evidence']}))
        size = proof.get('reference_count')
        if type(size) is int:
            result.update(reference_count=size, examples_shown=len(result['witnesses']),
                          witnesses_truncated=size > len(result['witnesses']) or result['witnesses_truncated'])
        if proof.get('paired_use') in ('query','reference','both','audit'):
            result['paired_use'] = proof['paired_use']
        if isinstance(item := proof.get('separated_probe'),dict):
            result['separated_probe'] = dict(status=code(item.get('status')), skip=code(item.get('skip')),
                path=code(item.get('path')), **numbers(item,('score','margin','support','minimum',
                    'confirmed','vector','complete','left','right')))
        if isinstance(review := proof.get('core_review'), dict):
            result['core_review'] = dict(reason=code(review.get('reason')),
                **numbers(review, ('reference_count', 'score', 'minimum', 'threshold', 'cohesion_threshold')))
        if isinstance(split := proof.get('track_split'), dict):
            result['track_split'] = dict(reason=code(split.get('reason')),
                **numbers(split, ('tracks', 'supported', 'untracked', 'between')))
        if proof.get('reason')=='ambiguous_or_insufficient_face_body_bank':
            from .episode_claims import condition, deficits
            result['bank_condition'] = condition(proof)
            result['bank_deficits'] = list(deficits(proof))
        if isinstance(item := proof.get('outside_shot'),dict):
            from .paired_body_banks import export as export_paired
            result['outside_shot'] = dict(export_paired(item), **numbers(item,('confirmed','segment_size','other_collision_cues')))
        if isinstance(item := proof.get('shot_stability'),dict):
            result['shot_stability'] = numbers(item,('anchors','attachments','collisions','support','local','stable','evaluated','mean','minimum'))
        if proof.get('contact_endpoint'):
            result['contact_endpoint'] = obs(proof['contact_endpoint'])
        if isinstance(item := proof.get('contact_confirmation'),dict):
            upper = item.get('same_frame',{}).get('upper_body',{})
            if upper.get('local_path'):
                result['contact_path'] = code(upper['local_path'])
        if isinstance(proof.get('paired_banks'), dict):
            from .paired_body_banks import export as export_paired
            result['paired_banks'] = export_paired(proof['paired_banks'])
        if isinstance(stability := proof.get('bank_stability'), dict):
            result['bank_stability'] = dict(side=code(stability.get('side')),
                neighbors=code(stability.get('neighbors')), durable=stability.get('durable') is True)
        if isinstance(proof.get('owner_probe'), dict):
            from .owner_probe import export
            result['owner_probe'] = export(proof['owner_probe'])
        if proof.get('contested_by'):
            result['contested_by'] = obs(proof['contested_by'])
        if isinstance(dual := proof.get('two_anchor_review'), dict):
            result['two_anchor_review'] = dict(scores=[v for v in dual.get('scores',[])[:2] if numeric(v)],
                **numbers(dual, ('weak','adjacent','independent')))
        if isinstance(core := proof.get('small_core'),dict):
            result['small_core'] = dict(scores=[v for v in core.get('scores',[])[:2] if numeric(v)],
                **numbers(core, ('continuous','face_conflict','attachments')))
        if isinstance(sparse := proof.get('sparse_review'), dict):
            from .sparse_vtt_review import export as export_sparse
            result['sparse_review'] = export_sparse(sparse)
        if isinstance(link := proof.get('endpoint_review'), dict):
            result['endpoint_review'] = dict(endpoints=[obs(i) for i in link['endpoints'][:2]],
                                             scores=[v for v in link['scores'][:2] if numeric(v)])
        from .claim_trials import export as export_trials
        export_trials(proof, result)
        if proof.get('claim_review'):
            result['claim_review'] = code(proof['claim_review'])
        if isinstance(link := proof.get('connected_face'), dict) and isinstance(link.get('face'),str):
            result['connected_face'] = dict(face=obs(link['face']), **numbers(link,
                ('face_fraction','landmarks_same','joints_same','joints_total','shoulders_same')))
        result['role'] = code(row['role'])
        result['track'] = person(proof.get('anonymous_fragment') or proof.get('fragment'))
        result['scene_fragment'] = person(row['decision_owner'] or proof.get('anonymous_fragment') or row['id'])
        result['prior_attempts'] = [comparison(a) for a in proof.get('previous_attempts', ())]
    else:
        if isinstance(payload.get('final_view_review'), list):
            limits = payload.get('final_view_coverage') or {}
            result['final_view_coverage'] = dict(status=code(limits.get('status')) or 'legacy_unknown',
                **numbers(limits,('version','total','shown','omitted')))
            result['final_view_review'] = [dict(reason=code(r.get('reason')),
                component=key('v', r.get('component')), mapped=person(r.get('mapped')),
                current=person(r.get('current')), **frozen_review(r), **numbers(r, ('size', 'simulated')))
                for r in payload['final_view_review'][:8] if isinstance(r, dict)]
        result['reference_role'] = code(payload.get('reference_role'))
        selected = payload.get('reference_selected')
        if isinstance(payload.get('owner_ranking'), list):
            result['owner_ranking'] = [dict(owner=person(v.get('owner')), **numbers(v, ('score','minimum','support')))
                                       for v in payload['owner_ranking'][:16] if isinstance(v,dict)]
            result.update(numbers(payload, ('owner_count',)))
        result['reference_selected'] = selected if type(selected) is bool else None
        for field in ('prior_reason', 'merge_withheld_reason', 'anchor_view_probe', 'auxiliary_view_probe'):
            if value := code(payload.get(field)):
                result[field] = value
    return result


class Records:
    """Stream the terminal decision and the current membership separately."""
    def __init__(self, db, config, scope, namespace):
        self.db, self.config = db, config
        self.policies = admission_report.Policies(db, config, scope, namespace)
        self.face_policy = matching_policy(config)
        self.body_policy = body_identity.policy(config)
        self.contract = body_observations.contract(config)
        self.has_body = body_identity.available(db)
        self.associated = (person_signal.contract(config)
                           if config.data['sapiensid']['enabled'] and person_signal.available(db) else None)

    def faces(self, scan):
        extra, join, bindings = '', '', []
        if self.associated:
            extra = ',e.status AS person_status,e.metadata AS person_metadata'
            join = ' LEFT JOIN person_evidence e ON e.observation=o.id AND e.contract=?'
            bindings.append(self.associated)
        rows = self.db.execute(
            'SELECT o.id,o.cue,o.seconds,o.quality,o.geometry,o.rejected,m.person,c.person AS decision_owner,'
            'c.status,c.policy,c.payload,'+strict_sql()+' AS authority'+extra+' FROM observations o '
            'LEFT JOIN members m ON m.observation=o.id LEFT JOIN candidates c ON c.rowid='+
            latest_candidate_rowid('o.id')+' AND c.scan=o.scan'+join+' WHERE o.scan=? ORDER BY o.cue,o.id',
            (*bindings, scan['id']))
        while batch := rows.fetchmany(128):
            check_cancelled()
            payloads = unpack_many(self.db, (r['payload'] or '{}' for r in batch))
            for row, payload in zip(batch, payloads, strict=True):
                quality = json.loads(row['quality'])
                admission = admission_report.face(quality, json.loads(row['geometry']), self.config,
                                                  self.policies, scan['policy_sha'])
                item = self.record(row, quality, admission, decision(row, payload, self.face_policy, body=False),
                                   'face', strict_authority=bool(row['authority']))
                from .frame_controls import frame
                item['control'] = dict(frame=frame(scan, row))
                if self.associated:
                    metadata = json.loads(row['person_metadata'] or '{}')
                    item['associated_person'] = dict(status=code(row['person_status']) or 'no_current_record',
                        reason=code(metadata.get('identity_rejection')) or code(metadata.get('reason')), quality=quality_record(metadata.get('quality') or {}))
                yield item

    def bodies(self, scan):
        if not self.has_body:
            return
        from . import final_owner_review as final
        final_index = None
        from .frame_controls import source_frames
        frames = source_frames(self.db,scan)
        from .fragmentation_heads import HeadReview
        heads = HeadReview(self.db, scan['id'], self.config)
        anchor = body_face_sql(settings=self.config.data['sapiensid']['identities'])
        rows = self.db.execute(
            "SELECT b.id,b.cue,b.seconds,b.quality,b.geometry,b.rejected,b.face,b.contract,m.status,m.role,m.proof,m.policy,"
            "m.person AS decision_owner,CASE WHEN m.status='accepted' THEN m.person END AS person,"+anchor+
            ' FROM body_observations b LEFT JOIN body_members m ON m.observation=b.id '
            'WHERE b.scan=? ORDER BY b.cue,b.id', (scan['id'],))
        for row in rows:
            check_cancelled()
            metadata = json.loads(row['quality'])
            geometry = json.loads(row['geometry'] or '{}')
            admission = admission_report.person(metadata, self.config, self.policies, row['contract'],
                                                 independent=True, face_evidence=row['anchor_face'],
                                                 observation=dict(row, geometry=geometry))
            recorded = decision(row, json.loads(row['proof'] or '{}'), self.body_policy, body=True)
            from .bank_evidence import mask_stats
            from .mask_attempts import contact_review
            trials = contact_review(geometry.get('pose_refinement') or {})
            if row['person'] and recorded and recorded.get('route') in final.ROUTES:
                if final_index is None:
                    final_index = final.index(self.db, scan['id'])
                if clash := final.assess(final_index, row['cue'], row['person'], geometry):
                    recorded['final_owner_review'] = clash
            from .frame_controls import control
            locator = control(scan, row, geometry, metadata.get('quality') or {})
            if row['cue'] in frames:
                locator['source_frame'] = frames[row['cue']]
            check = negative_mask(geometry)
            diagnosis = admission['diagnosis']
            projected = dict(primary=code(diagnosis['primary']), subreason=diagnosis['subreason'],
                             flags=diagnosis['flags'])
            head = heads.review(row, geometry)
            yield self.record(row, metadata.get('quality', {}), admission, recorded, 'body',
                              **({'face_pose': head} if head else {}),
                              diagnosis=projected,
                              control=locator, mask_stats=mask_stats(geometry), **({'negative_mask': check} if check else {}),
                              **({'contact_trials': trials} if trials else {}),
                              face=obs(row['face']), contract_matches_current=row['contract'] == self.contract,
                              anchor_reason=code(admission['anchor_gate'].get('reason')),
                              **self._area_trial(scan, row, metadata, geometry, recorded))

    def _area_trial(self, scan, row, metadata, geometry, recorded):
        from .area_trial import assess, linked_only
        trial = assess(metadata, geometry, recorded, row['contract'] == self.contract,
                       self.config.data['sapiensid'],
                       lambda: linked_only(self.db, scan['id'], row, self.config.data['clustering']))
        return {'unsupported_area_trial': code(trial)} if trial else {}

    @staticmethod
    def record(row, quality, admission, recorded, kind, **extra):
        return dict(id=obs(row['id']), kind=kind, cue=row['cue'], seconds=row['seconds'],
                    view_shot=quality.get('view_shot') if type(quality.get('view_shot')) is int else None,
                    member=person(row['person']), rejection=code(row['rejected']),
                    quality=quality_record(quality), gates=gates(admission), decision=recorded, **extra)


def tally(counts, record):
    decision = record['decision'] or {}
    kind = counts.setdefault(record['kind'], Counter())
    if record['kind']=='body':
        head = record.get('face_pose') or {}
        if head.get('candidate_status') == 'unlinked_pair':
            kind['face_pose.unlinked_pair'] += 1
            if head.get('usable_head') == []:
                kind['face_pose.unlinked_without_head'] += 1
            if (mask := head.get('foreground')) and mask['status'] == 'measured':
                kind['face_pose.mask_measured'] += 1
        if head.get('retry'):
            kind['face_pose.retry.' + head['retry']] += 1
        if head.get('crop_skipped') == 'budget':
            kind['face_pose.crop_skipped.budget'] += 1
        diagnosis = record.get('diagnosis') or {}
        if primary := diagnosis.get('primary'):
            kind['diagnosis.'+primary] += 1
        kind.update('evidence.'+flag for flag in diagnosis.get('flags', ()))
        q = record.get('quality') or {}
        status = q.get('kim', {}).get('status')
        if status in ('mask_unavailable','empty_region','model_unavailable','invalid_probabilities','estimator_exception'):
            kind['kim.'+status] += 1
        if status and status != 'measured':
            from .body_diagnostics import recovery
            kind['kim_input.'+recovery(q.get('collection_failures'),status)] += 1
        review = q.get('contact_summary') or {}
        if review.get('peer_only_joints'):
            kind['contact.peer_only_joints'] += 1
        if review.get('orientation') == 'unknown':
            kind['contact.orientation_unknown'] += 1
        if record.get('unsupported_area_trial'):
            kind['unsupported_area_trial.'+record['unsupported_area_trial']] += 1
        from .kim_retry_outcomes import stages
        kind.update('kim_retry.'+stage for stage in stages(record))
        if decision.get('bank_condition'):
            kind['bank_condition.'+decision['bank_condition']['reason']] += 1
        if decision.get('outside_shot'):
            kind['outside_shot.'+decision['outside_shot']['status']] += 1
        if (record.get('quality') or {}).get('single_box_review', {}).get('alternate_requested'):
            from .separated_probe import stages as probe_stages
            kind.update('separated_probe.'+s for s in probe_stages(record))
        for name in ('joint_trial','input_dispute','rival_review'):
            if item := decision.get(name):
                kind[name+'.'+(item.get('cause') or item.get('status') or 'unknown')] += 1
                if item.get('outside'):
                    kind[name+'.outside.'+item['outside']] += 1
        if decision.get('claim_review')=='supported_separated_pair':
            kind['supported_separated_pair'] += 1
    kind['observations'] += 1
    kind['memberships'] += int(record['member'] is not None)
    if record.get('contract_matches_current') is False:
        kind['other_body_contract'] += 1
    if record['rejection']:
        kind['rejected.'+record['rejection']] += 1
    if decision:
        kind[decision['status'] or 'unknown'] += 1
        kind['reason.'+(decision['reason'] or 'unknown')] += 1
        if not decision['policy_matches_current']:
            kind['other_matching_policy'] += 1
    elif not record['rejection']:
        kind['no_decision'] += 1


def negative_mask(geometry):
    """Project one paired decode without seeds, coordinates, queries or digests."""
    record = (geometry or {}).get('pose_refinement') or {}
    check = record.get('rf_negative_check') or record.get('rf_negative')
    from .mask_attempts import SOURCES, history, variants
    if not isinstance(check, dict):
        if not any(record.get(k) for k in ('rf_contact_candidates', 'rf_negative_skip', 'rf_mesh_generation')):
            return None
        check = {}
    outcome = (code(check.get('result')) or 'unknown') if check else 'skipped'
    source = check.get('source') if check else 'none'
    if check and source not in SOURCES:
        source = 'unknown'
    scores = check.get('scores')
    recorded_scores = isinstance(scores, (list, tuple)) and len(scores) in (1, 2, 4)
    selected = record.get('rf_negative') or {}
    if record.get('mask_conflict') or record.get('reason') == 'shared_mask_pixels':
        choice = 'ownership_conflict'
    elif not record.get('mask_valid'):
        choice = 'no_valid_mask'
    elif (outcome == 'applied' and selected.get('digest')
          and selected.get('digest') == check.get('digest')
          and selected.get('query') == record.get('mask_instance')):
        choice = 'corrected'
    elif record.get('rf_sam'):
        choice = 'sam_fallback'
    elif record.get('mask_instance') == check.get('query') and check.get('query') is not None:
        choice = 'original'
    else:
        choice = 'alternative'
    fields = ('before_pixels', 'before_clean_pixels', 'after_pixels', 'after_clean_pixels',
              'removed_pixels', 'removed_fraction', 'supported_joints', 'retained_joints')
    report = {k: check[k] for k in fields if numeric(check.get(k))}
    if check.get('limb_support') in ('target', 'rival', 'both'):
        report['limb_support'] = check['limb_support']
    if 'after_pixels' not in report and 'removed_pixels' in report and 'before_pixels' in report:
        report['after_pixels'] = report['before_pixels'] - report['removed_pixels']
    if 'supported_joints' in report and 'retained_joints' in report:
        report['lost_joints'] = report['supported_joints'] - report['retained_joints']
    if alternative := code(check.get('alternative')):
        report.update(alternative=alternative, **numbers(check, ('alternative_lost_joints',)))
    if isinstance(joint := record.get('rf_joint_check'), dict):
        report['joint_check'] = dict(result=code(joint.get('result')),
                                     **numbers(joint, ('overlap_pixels', 'peer_preserved')))
    else:
        report['joint_check'] = dict(result='not_recorded')
    report.update(history(record, check, choice == 'corrected'))
    return dict(report, source=source, variant=variants(check.get('mesh_variant')), result=outcome, rf_reason=code(check.get('rf_reason')),
                scores=[v if numeric(v) else None for v in scores] if recorded_scores else None,
                final=choice, final_reason=code(record.get('reason')),
                final_pixels=record.get('mask_pixels') if numeric(record.get('mask_pixels')) else None)
