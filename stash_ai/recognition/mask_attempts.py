"""Bounded, anonymous projection of RF proposal history."""
SOURCES = ('peer_keypoints', 'unassigned_face', 'unassigned_instance',
           'mesh', 'parts', 'rtmo_chain', 'rtmo_island')
VARIANTS = ('RF', 'boxes', 'RF+points', 'boxes+points')
SKIPS = {
    'local evidence only': 'local_evidence_only',
    'already attempted': 'already_attempted',
    'geometric seed only': 'geometric_seed_only',
    'rejected masks only': 'rejected_masks_only',
    'no independent rival pose, face or instance': 'no_independent_rival',
    'insufficient measured own torso or connected limb support': 'insufficient_own_support',
    'multiple rival poses': 'multiple_rival_poses',
    'ambiguous rival face': 'ambiguous_rival_face',
}


def variants(values):
    if isinstance(values, (tuple, list)) and 0 < len(values) <= 2:
        return [v if v in VARIANTS else 'unknown' for v in values]


def history(record, check, corrected):
    from .fragmentation_records import code, numeric
    result = {}
    if isinstance(skip := record.get('rf_negative_skip'), str):
        result['skip'] = ('ineligible_rf_rejection' if skip.startswith('ineligible RF rejection (')
                          else SKIPS.get(skip, 'unknown'))
    mesh = record.get('rf_mesh_generation') or {}
    if mesh:
        result['mesh_generation'] = dict(status=code(mesh.get('mesh')),
            selected=variants(mesh.get('mesh_selected')), compare_skip=code(mesh.get('mesh_compare_skip')))
        if isinstance(compare := mesh.get('mesh_comparison'),dict):
            from .fragmentation_records import numbers
            result['mesh_generation']['comparison'] = dict(policy=code(compare.get('policy')),
                **numbers(compare,('people','suspect','second_jobs','max_disagreement','second_selected')))
    rows = [r for r in record.get('rf_contact_candidates') or () if isinstance(r, dict)]
    # The selected candidate is copied into the check before JSON serialization.
    if check and check not in rows:
        rows.append(check)
    attempts = result['attempts'] = []
    matched = False
    for row in rows:
        primary = not matched and row == check
        matched |= primary
        scores = row.get('scores')
        recorded_scores = isinstance(scores, (list, tuple)) and len(scores) in (1, 2, 4)
        attempts.append(dict(source=row['source'] if row.get('source') in SOURCES else 'unknown',
            variant=variants(row.get('mesh_variant')), result=code(row.get('result')) or 'unknown',
            scores=[s if numeric(s) else None for s in scores] if recorded_scores else None,
            decoder_calls=row.get('decoder_calls') if type(row.get('decoder_calls')) is int
                          and 0<=row['decoder_calls']<=4 else None,
            primary=primary, selected=primary and corrected))
    return result
