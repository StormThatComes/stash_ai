"""Project retained evidence into observation-level explanations without replay."""
from .body_attempts import terminal as terminal_body_proof
from .decision_evidence import REASONS
from .inspection_bank_checks import bank_checks

FOREGROUND_PROOFS = {
    'pending_body_competition': 'mask_competition',
    'mask_torso_pixels': 'mask_pixels_pair',
    'mask_pixel_pair': 'mask_pixels_pair',
    'mask_pair_evidence': 'mask_pair',
    'ambiguous_background_motion': 'mask_positions',
    'mask_core_query': 'mask_fragment',
    'conflicting_body_positions': 'mask_positions',
    'mask_occupant_return': 'mask_fragment',
    'mask_distinct_occupants': 'mask_occupants',
    'mask_companion_endpoints': 'mask_companion',
    'mask_companion_torso': 'mask_companion',
    'mask_torso_support': 'mask_torso',
    'mask_stationary_return': 'mask_fragment',
    'mask_group_confirmed': 'mask_group',
    'distinct_visible_subject': 'mask_cohort',
    'partial_visible_subject': 'mask_cohort',
    'mask_fragment_return': 'mask_fragment',
    'mask_profile_support': 'mask_fragment',
    'mask_edge_support': 'mask_fragment',
    'mask_boundary_path': 'mask_fragment',
    'mask_disputed_endpoint': 'mask_path',
    'mask_partner_return': 'mask_fragment',
    'mask_partner_turn': 'mask_fragment',
    'unresolved_mask_singleton': 'mask_pending',
    'cohort_continuation': 'mask_continuation',
    'cohort_motion': 'mask_cohort',
    'cohort_reappearance': 'mask_cohort',
    'indistinguishable_bodies': 'mask_cohort',
    'mask_bracket_attachment': 'mask_bracket',
    'mask_core_continuity': 'mask_continuity',
    'mask_pair_turn': 'mask_turn',
    'mask_pair_confirmed': 'mask_pair',
    'mask_separate_subject': 'mask_path',
    'mask_occlusion_path': 'mask_path',
    'incomplete_mask_singleton': 'partial_mask',
    'mask_face_consensus': 'mask_faces',
    'mask_multiple_foregrounds': 'mask_split',
    'mask_repeated_pair': 'mask_repetition',
    'mask_occluded_torso': 'mask_repetition',
    'mask_body_pair': 'mask_fragment',
    'mask_shoulder_support': 'mask_fragment',
    'mask_repeated_upper_body': 'mask_fragment',
    'mask_companion_return': 'mask_fragment',
    'mask_occlusion_return': 'mask_fragment',
    'mask_controlled_return': 'mask_fragment',
    'mask_pixel_return': 'mask_fragment',
    'mask_assignment_return': 'mask_fragment',
    'mask_pair_assignment': 'mask_assignment',
    'mask_supported_companion': 'mask_assignment',
    'mask_global_confirmation': None,
    'mask_unexplained_head': None,
}


def foreground(proof):
    key = FOREGROUND_PROOFS.get(proof.get('reason'))
    return proof[key] if key and isinstance(proof.get(key), dict) else {}


BODY_REASONS = {
    'pending_body_competition': 'A different visible person matched this body more closely in every supporting cue.',
    'ambiguous_background_motion': 'A small body changes position and a separate visible person matches more closely.',
    'mask_core_query': 'One unassigned view agrees with a confirmed two-view body core and beats every visible rival.',
    'conflicting_body_positions': 'Both positions stay occupied. The proposed body track would switch people.',
    'mask_occupant_return': 'Two separate body matches across a cut have independent masks and no competing owner.',
    'mask_distinct_occupants': 'Separate masks and body comparisons resolve both occupants. Rejected faces supply no identity votes.',
    'mask_companion_endpoints': 'Repeated head views and a separate torso track rule out a swapped pairing.',
    'mask_companion_torso': 'Three mutually consistent torso masks separate this participant from the other person.',
    'mask_stationary_return': 'Repeated silhouettes match in position, measured foreground pixels and appearance, ahead of all visible rivals.',
    'mask_pair_evidence': 'Independent foreground masks agree above all visible rivals. This evidence stays within the scene.',
    'mask_pixel_pair': 'Two matching silhouettes each contain one supported head. Only the valid face link corroborates the local body pair.',
    'mask_torso_pixels': 'Two consecutive torso masks agree in position and appearance with no competing head or body assignment.',
    'mask_torso_support': 'A separated torso in an adjacent cue matches this mask well above all nearby alternatives.',
    'mask_group_confirmed': 'Independent masks consistently match one another and beat the other visible people.',
    'partial_visible_subject': 'Two independent layouts confirm separate visible torsos. Only one view counts in this scene.',
    'distinct_visible_subject': 'Simultaneous separate torsos establish distinct subjects in this scene only.',
    'mask_fragment_return': 'Independent masked bodies agree across scenes and outrank their simultaneous rivals.',
    'mask_edge_support': 'The boundary mask matches the adjacent torso and a separate recurring face confirms the context.',
    'mask_profile_support': 'Two independent face views and a connected upper-body mask support this profile despite a mouth landmark outside the edge.',
    'mask_boundary_path': 'A continuous torso path, separate head and reciprocal background matches distinguish the two people.',
    'mask_disputed_endpoint': 'A separate torso reaches this endpoint, but the earlier view needed to assign an owner is missing.',
    'mask_partner_return': 'The recurring partner matches by face and body. Both subjects beat simultaneous alternatives.',
    'mask_partner_turn': 'A recurring partner and independent views on each side of the turn rule out a swap.',
    'unresolved_mask_singleton': 'A cropped upper body or a disputed partner lacks independent evidence for a new identity.',
    'cohort_continuation': 'A verified group layout supports reciprocal matches in another scene. Unmatched subjects remain unresolved.',
    'cohort_motion': 'All torsos have reciprocal, separated matches in a continuous neighbouring frame.',
    'cohort_reappearance': 'The subject beats alternative appearances in both frames and all simultaneous rivals.',
    'indistinguishable_bodies': 'Visible people match one another. Appearance cannot identify the returning person.',
    'mask_bracket_attachment': 'Two independent observations on either side support the same person.',
    'mask_core_continuity': 'A separate neighbouring mask and both original anchors agree.',
    'mask_pair_turn': 'A recurring partner and independent observations on both sides confirm the turn.',
    'mask_pair_confirmed': 'The recurring partner matches by face and body. Both assignments beat a swap.',
    'mask_separate_subject': 'A second head remains visible beside the moving body during the occlusion.',
    'mask_occlusion_path': 'Continuous torso motion and independent body matches contradict a proposed swap.',
    'incomplete_mask_singleton': 'This isolated close-up lacks a usable face and enough torso points for a new identity.',
    'mask_unexplained_head': 'The partial silhouette covers a face that the measured pose cannot explain.',
    'mask_face_consensus': 'Repeated face matches and all facial landmarks confirm ownership despite mask contact.',
    'mask_multiple_foregrounds': 'Two separate silhouettes in a nearby frame cover most of this mask.',
    'mask_repeated_pair': 'Repeated face and body matches distinguish this person from an occluded companion.',
    'mask_occluded_torso': 'Independent torso matches separate this person from a recurring face track.',
    'mask_body_pair': 'Two body views agree in appearance and measured mask support. Rejected faces supply no identity votes.',
    'mask_shoulder_support': 'Repeated shoulder masks and body comparisons agree. No face was used for identity.',
    'mask_repeated_upper_body': 'Repeated silhouettes agree with three or more independent face views and a verified shoulder link.',
    'mask_companion_return': 'Two matching head views span an ordered cut. Three independent torso masks verify a separate person.',
    'mask_occlusion_return': 'Three continuous views verify both subjects across the cut. Only the two supported views receive assignments.',
    'mask_controlled_return': 'A third view and a distinct returning subject corroborate both masks across the boundary.',
    'mask_pixel_return': 'Independent views agree in appearance and pass bitmap and face checks at the scan boundary.',
    'mask_assignment_return': 'Two simultaneous assignments agree with all four independent companion views across scans.',
    'mask_pair_assignment': 'Both simultaneous assignments agree with an independent four-view companion track.',
    'mask_supported_companion': 'All four views are mutually consistent and beat the simultaneous alternatives.',
    'mask_global_confirmation': 'Independent observations from another scene confirmed this provisional body group.',
    'contact_witness_withdrawn': 'The only other contact witness covered a second face. This body needs independent support.',
    'contact_birth_pending': 'Waiting for independent evidence outside contact before establishing this body group.',
    'body_owner_unconfirmed': 'This uncertain crop or weak unopposed match lacks two independent measured endpoints.',
    'unconfirmed_contact_face': 'The overlapping body/face link lacks independent ownership confirmation or has conflicting evidence.',
    'disputed_body_birth': 'Both unassigned face links and their body scores favor the same existing person. Neither link can authorize a new identity.',
    'measured_face_association': 'This body was associated with an assigned face in the same cue.',
    'face_rooted_body_view': 'The body matched a view supported by tracks with identified face endpoints.',
    'face_rooted_crossing': 'The body was recovered through a crossing between identified face endpoints.',
    'fragment_face_endpoints': 'Face evidence at track endpoints linked this fragment to the owner.',
    'external_rear_view': 'The body matched a certified view from another scan.',
    'frozen_face_body_bank': 'The body matched references established by face associations.',
    'body_core_inconsistent': 'This body failed the scene core check against other independent anchors.',
    'body_scene_core': 'Independent body observations established a scene core.',
    'body_core_attachment': 'The body matched a scene core as an auxiliary observation.',
    'body_confirmed_core_attachment': 'The body matched a confirmed core during recovery.',
    'local_body_track': 'The body was linked through a scene track to its recorded root.',
    'unverified_core_contact': 'A frequently contested body core lacks a local link to the visible face.',
    'disputed_body_input': 'The full crop and foreground crop favor different people for a weak body match.',
    'unlinked_face_competition': 'Too few joints support this weak body match beside an unlinked face.',
    'unsupported_contact_rival': 'The weak whole-crop match lacks a reliable comparison against the other person.',
    'contested_face_position': 'The pose has a limb conflict and the same identity already has a disputed face link on another body.',
    'unresolved_face_positions': 'Two separate face positions and a viable rival leave too little pose evidence for this weak body match.',
    'unverified_body_closeup': 'A weak, frame-wide body crop matched only the minimum reference set without a competing identity or confirmed endpoints.',
    'disconnected_body_closeup': 'A weak full-crop match lacks shoulder support and its only head point is far from the visible face.',
    'joint_body_claim': 'Joint resolution assigned the body among competing claims in the same cue.',
    'scene_body_attachment': 'The body matched an owner with independently supported evidence in this scene.',
    'anonymous_body_track': 'A provisional track groups body observations without an identified owner.',
}

# Select only the proof for the recorded route. A candidate can also retain
# scores and unsuccessful probes from earlier stages.
FACE_PROOF = {
    'prior_reference_identity': 'historical_reference', 'hybrid_query': 'hybrid_query',
    'known_identity': 'face_comparison', 'candidate_group': 'face_comparison',
    'anchor_view_identity': 'anchor_view', 'view_identity': 'view_prototype',
    'auxiliary_identity': 'strict_confirmation', 'same_scene_identity': 'same_scene_context',
    'global_view_identity': 'global_view', 'cross_scene_identity': 'cross_scene',
    'cross_scene_provisional': 'cross_scene', 'historical_identity': 'historical_reference',
    'historical_view_identity': 'historical_reference', 'pooled_view_identity': 'provisional_pool',
    'global_reference_attachment': 'reference_registry', 'shared_view_identity': 'shared_reference',
    'final_recovery_identity': 'final_recovery', 'strict_appearance_identity': 'strict_appearance',
    'pose_uncertain_identity': 'pose_recovery', 'selected_view_identity': 'shared_reference',
    'selected_cohort_identity': 'shared_reference', 'historical_cohort_identity': 'historical_reference',
    'late_strict_identity': 'shared_reference',
}
RECOVERY_PROOFS = {'pose_uncertain': 'pose_recovery', 'strict_appearance': 'strict_appearance',
                   'final_recovery': 'final_recovery'}
FACE_PROOF.update({prefix + '_insufficient_support': field for prefix, field in RECOVERY_PROOFS.items()})
MEASUREMENTS = ('score', 'face_score', 'peer_score', 'peer_threshold', 'peer_margin', 'similarity', 'match_score', 'mean_score', 'minimum',
                'track_floor', 'threshold', 'match_threshold', 'cohesion_threshold', 'ambiguity_margin',
                'required_margin', 'independent_support', 'anchor_support', 'rival_score', 'runner', 'rival',
                'signal', 'rival_scope', 'rival_cluster', 'perspective', 'required_support', 'reference_count', 'certified_floor', 'face_threshold')
BODY_MEASUREMENTS = (*MEASUREMENTS, 'claim_minimum', 'claim_maximum_rival', 'claim_required_margin',
                     'retained_body_label', 'clean_support', 'required_clean_support', 'missing_clean_support', 'attachment_blocker', 'candidate_owner', 'view_score', 'view_runner', 'view_rival', 'edge_margin')


def references(proof, kind, linked_face=None):
    result = []
    seen = set()

    def add(address, label, source_kind=kind):
        if isinstance(address, str) and (address, label, source_kind) not in seen:
            result.append(dict(kind=source_kind, observation=address, label=label))
            seen.add((address, label, source_kind))

    add(linked_face, 'Linked face', 'face')
    if kind == 'body' and proof.get('reason') == 'contact_birth_pending':
        for address in (proof.get('contact_birth') or {}).get('clean_witness_ids', ()):
            add(address, 'Independent clean cue')
    add(proof.get('root'), 'Track root')
    add(proof.get('medoid'), 'View medoid')
    for key in ('witness_ids', 'support_ids', 'support_examples', 'source_reference_ids',
                'owner_reference_ids', 'medoids', 'local_roots', 'scoring_references', 'core_observations'):
        for address in proof.get(key) or ():
            add(address, key.replace('_', ' ').capitalize())
    support = proof.get('support')
    if isinstance(support, list):
        for item in support:
            if isinstance(item, dict):
                add(item.get('observation'), 'Supporting cue')
    for item in proof.get('view_evidence', ()):
        add(item.get('medoid'), 'View medoid')
        for address in item.get('support_ids', ()):
            add(address, 'View support')
    if kind == 'body':
        local = foreground(proof)
        for oid in local.get('face_witnesses', ()):
            add(oid, 'Independent face comparison', 'face')
        for oid in local.get('witness_ids', ()):
            add(oid, 'Mask comparison')
        add(local.get('adjacent'), 'Neighbouring mask')
        add(local.get('competitor'), 'Separate participant')
        add(local.get('excluded_peer'), 'Disjoint recovered mask (excluded)')
        for field, label in (('view_roots', 'View root'), ('view_witnesses', 'View witness')):
            for address in proof.get(field) or ():
                add(address, label)
        add(proof.get('rival_observation'), 'Track rival body')
        add(proof.get('view_rival_observation'), 'View rival body')
    contact = proof.get('contact_confirmation', {})
    for address in contact.get('witness_ids', ()):
        add(address, 'Contact endpoint')
    for neighbour in contact.get('temporal', {}).get('neighbours', ()):
        add(neighbour.get('own_observation'), 'Contact supporting body')
        add(neighbour.get('rival_observation'), 'Contact rival body')
    local = contact.get('same_frame', {})
    for peer in [*local.get('peers', ()), *local.get('upper_body', {}).get('peers', ())]:
        add(peer.get('observation'), 'Same-cue contact peer')
    for index, track in enumerate(proof.get('source_tracks') or (), 1):
        if isinstance(track, (list, tuple)) and len(track) == 3:
            start, end, witness = track
            for address, label in ((start, 'start'), (witness, 'witness'), (end, 'end')):
                add(address, f'Track {index} {label}')
    return result


def merge_path(source, merges, target):
    """Only include a chain that actually reaches the reported identity."""
    result, seen = [], set()
    while source in merges and source not in seen:
        seen.add(source)
        row = merges[source]
        result.append(dict(source=source, target=row['target'], route=row['evidence'].get('route'),
                           proof_location='identity_merges'))
        source = row['target']
    return result if source == target else []


def terminal_face_evidence(payload):
    """Resolve the recorded assignment route before reading any measurements."""
    reason = payload.get('reason')
    origin = payload.get('body_merge_origin') or {}
    original = origin.get('reason') or (payload.get('prior_reason') if reason in ('hybrid_identity', 'body_global_identity') else None)
    route = original or reason
    proof = payload.get(FACE_PROOF.get(route)) or {}
    if route == 'late_strict_identity' and not proof:
        proof = payload.get('provisional_pool') or payload.get('historical_reference') or {}
    if route in ('candidate_group', 'known_identity') and payload.get('compared_references'):
        proof = dict(proof, scoring_references=payload['compared_references'])
    data = {k: proof[k] for k in (*MEASUREMENTS, 'ranking_score', 'minimum_query_support') if proof.get(k) is not None}
    for field, gate in (('threshold','match_gate_range'), ('cohesion_threshold','cohesion_gate_range')):
        if gate in proof:
            low, high = proof[gate]
            data[field] = low if low == high else f'{low:g} to {high:g} across this cohort'
    # Historical strict and relaxed-pose decisions stored a base view threshold;
    # its exact effective gate was not recorded for each scoring route.
    if 'match_gate_range' not in proof and proof.get('mode') in ('view','strict') and 'ranking_score' in proof:
        for field in ('threshold','cohesion_threshold'):
            if field in data:
                data['base_view_' + field] = data.pop(field)
    # The score that passed can differ from the initial ranking score.
    for alias, fields in (('score', ('mean_score', 'match_score')), ('runner', ('rival_score',)),
                          ('threshold', ('match_threshold',)), ('required_margin', ('ambiguity_margin',))):
        for field in fields:
            if field in data:
                data.setdefault(alias, data[field])
                break
    local_scores = ('known_identity', 'candidate_group', 'same_scene_identity', 'auxiliary_identity', 'view_identity',
                    'ambiguous_identity', 'insufficient_match_or_cohesion', 'auxiliary_ambiguous', 'auxiliary_unmatched')
    if route in local_scores and proof.get('stage') != 'seed' and payload.get('scores'):
        data.setdefault('score', payload['scores'][0])
        if len(payload['scores']) > 1:
            data.setdefault('runner', payload['scores'][1])
    return route, proof, data


def face(decisions, assignment, merges, target):
    variants = []
    for item in decisions:
        if not item['supports_membership'] or (
                assignment['evidence_status'] == 'recorded_current_policy' and not item['matches_current_policy']):
            continue
        payload = item['recorded']
        reason = payload.get('reason')
        route, proof, data = terminal_face_evidence(payload)
        origin = payload.get('body_merge_origin') or {}
        source = origin.get('person') or payload.get('merged_from') or item['person_id']
        path = merge_path(source, merges, target)
        local_edges = payload.get('replay_merge_chain') or ()
        if local_edges:
            path = [dict(source=edge['source'], target=edge['target'], route=edge['route'],
                         proof_location='replay_merge_chain', proof_index=index)
                    for index, edge in enumerate(local_edges)] + path
        else:
            fields = [k for k in ('same_scene_merge','global_view_merge','final_subcomponent_merge') if payload.get(k)]
            path = [dict(source=payload.get('merged_from') if len(fields)==1 else None,
                         target=None, route=k, proof_location=k) for k in fields] + path
        summary = REASONS.get(route, ('unknown', item['explanation']))[1]
        if route == 'hybrid_query' and proof.get('signal')=='face':
            summary = 'The face matched a frozen reference in the hybrid query stage.'
        if proof.get('stage') == 'seed':
            summary = 'This observation started the candidate group, which subsequently met the identity support requirement.'
        elif route == 'candidate_group' and proof.get('stage') == 'match':
            summary = 'This observation matched the existing candidate group before its support was resolved.'
        links = references(proof, 'face')
        binding = payload.get('body_label_binding')
        if binding:
            if binding.get('basis') == 'profile_face_witnesses':
                summary += ' Both faces already supported this anonymous profile identity.'
                data['body_binding_basis'] = binding['basis']
                links.extend(dict(kind='face', observation=oid, label='Profile face witness')
                             for oid in binding.get('face_witnesses', ()))
            else:
                summary += ' Independent masked bodies confirmed reuse of an anonymous identity.'
                data.update(body_binding_minimum=binding['minimum'], body_binding_margin=binding['margin'])
            links.extend(references(binding, 'body'))
        variants.append(dict(reason=route, summary=summary, stage=proof.get('stage'),
                             final_reason=reason, policy=item['policy'], reference_role=payload.get('reference_role'),
                             reference_selected=payload.get('reference_selected'), metrics=data,
                             references=links, merge_source=source if source != target else None,
                             merges=path))
    return dict(evidence_status=assignment['evidence_status'], status='accepted',
                role=assignment['role'], decisions=variants)


def terminal_body_evidence(proof, linked_face=None):
    """Read retained measurements and typed references from the final body proof."""
    proof = terminal_body_proof(proof)
    metrics = {key: value for key, value in proof.items() if value is not None
               and (type(value) in (int, float, bool) or key in BODY_MEASUREMENTS)}
    # A measured cosine can itself be -1. Keep it when a rival is identified.
    for field, owner, observation in (('runner', 'rival', 'rival_observation'),
                                      ('view_runner', 'view_rival', 'view_rival_observation')):
        if metrics.get(field) == -1 and proof.get(owner) is None and proof.get(observation) is None:
            del metrics[field]
    if 'margin_rival' in proof and proof['margin_rival'] is None:
        metrics.pop('edge_margin', None)
    if proof.get('reason') == 'contact_birth_pending':
        metrics.update(clean_counts(proof.get('contact_birth')))
    for key, value in foreground(proof).items():
        if type(value) in (float, int, bool):
            metrics['mask_' + key] = value
        elif isinstance(value, (tuple, list)) and all(type(v) in (int, float) for v in value):
            for i, measurement in enumerate(value, 1):
                metrics[f'mask_{key}_{i}'] = measurement
    links = references(proof, 'body', linked_face)
    check = proof.get('claim_check')
    if isinstance(check, dict):
        for key in ('minimum', 'maximum_rival', 'required_margin'):
            if type(check.get(key)) in (int, float):
                metrics['claim_' + key] = check[key]
        links.extend(dict(kind='body', observation=oid, label='Common core witness')
                     for oid in check.get('witness_ids', ()) if isinstance(oid, str)
                     and not any(r.get('observation') == oid for r in links))
    return metrics, links


def clean_counts(record):
    """Derive counts for earlier proofs. Never read a new threshold for old decisions."""
    if not isinstance(record,dict):
        return {}
    ids, required = record.get('clean_witness_ids'), record.get('required_clean_support')
    if not isinstance(ids,list) or type(required) is not int or required < 0:
        return {}
    total = len({v for v in ids if isinstance(v,str) and v})
    return dict(clean_support=total, required_clean_support=required,
                missing_clean_support=max(0,required-total))


def body(proof, *, linked_face, role, status, policy, current, merges, target):
    proof = terminal_body_proof(proof)
    reason = proof.get('reason')
    metrics, refs = terminal_body_evidence(proof, linked_face)
    metrics = {k: v for k, v in metrics.items() if k in BODY_MEASUREMENTS
               or reason in FOREGROUND_PROOFS and (k.startswith('mask_') or k == 'unexplained_face_fraction')}
    summary = BODY_REASONS.get(proof.get('route'), BODY_REASONS.get(reason))
    reference_role = None
    if 'scene_anchor_check' in proof:
        metrics.update(face_assignment=proof['face_assignment'], scene_anchor_check=proof['scene_anchor_check'])
        if proof['scene_anchor_check'] == 'confirmed':
            reference_role = 'scene-local body anchor'
            metrics['reference_scope'] = proof['reference_scope']
            summary = 'Independent body references confirmed the same-scene face assignment. This body qualified as a reference within this scene.'
        else:
            reference_role = 'auxiliary'
            blocker = proof['scene_anchor_check'].replace('_', ' ')
            summary = f'The body followed its same-scene face assignment. Local body anchor check: {blocker}.'
    if reason in FOREGROUND_PROOFS:
        summary = BODY_REASONS[reason]
        if proof.get('reference_scope') == 'scene':
            reference_role = 'scene-local auxiliary'
    if proof.get('retained_body_label') and summary:
        summary += ' The complete stationary match retained its earlier anonymous label.'
    sources = [link['source'] for key in ('global_merge','hybrid_merge')
               if isinstance(link := proof.get(key), dict) and link.get('source')]
    paths = [(src, merge_path(src, merges, target)) for src in sources]
    source, path = max(paths, key=lambda item: len(item[1]), default=(None, []))
    return dict(evidence_status='recorded_current_policy' if current else 'recorded_other_policy',
                status=status, role=role, decisions=[dict(reason=reason, summary=summary or
                'See the retained body decision for this assignment.', policy=policy, metrics=metrics,
                bank_checks=bank_checks(proof),
                references=refs, reference_role=reference_role, merge_source=source,
                merges=path, previous_attempts=proof.get('previous_attempts', []), contact_confirmation=proof.get('contact_confirmation'))])
