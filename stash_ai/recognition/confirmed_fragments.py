"""Recheck a sole minimum veto only after independent withdrawal of its source."""


def lost_veto(proof, decisions):
    if (proof.get('reason') != 'ambiguous_or_insufficient_face_body_bank'
            or proof.get('failed_checks') != ['minimum'] or not proof.get('query_owner')):
        return False
    key = proof.get('bank_evidence', {}).get('weakest_id')
    witness = decisions.get(key)
    return bool(witness and (witness.get('view_exclusion') or
                witness.get('status') == 'withheld' and witness.get('reason') == 'body_copresence_conflict'))


def stable(query, references, scores, settings, decisions, runner):
    from .body_identity import independent, quality
    if quality(query).get('query_only'):
        return False
    refs = independent(references, settings)
    if len(refs)<max(3,settings['attach_min_support']) or len(independent([query,*refs],settings))<=len(refs):
        return False
    shots = set()
    for ref in refs:
        d = decisions[ref['id']]
        if (d.get('status') != 'accepted' or d.get('role') != 'anchor' or d.get('view_exclusion')
                or d.get('reason') not in ('measured_face_association','body_scene_core')):
            return False
        shots.add(quality(ref).get('view_shot'))
    if len(shots-{None})<3:
        return False
    for order in (refs,refs[::-1]):
        mean, low = scores.compare_query(query,order)
        if not (mean >= settings['match_threshold'] and low >= settings['cohesion_threshold']
                and mean-runner >= settings['ambiguity_margin']):
            return False
    return True
