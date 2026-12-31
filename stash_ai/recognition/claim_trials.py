"""Read-only VTT ownership checks on complete, frozen body rankings."""
from collections import defaultdict
from contextlib import nullcontext
from itertools import combinations
import json


MAX_PARTICIPANTS = 6


def rival_cause(proof):
    rival = proof.get('rival_evidence') or {}
    if rival.get('owner_admissible'):
        return 'admissible'
    for field, gate, cause in (('independent_support','required_support','support'),
                               ('minimum','cohesion_threshold','cohesion'),
                               ('score','threshold','mean')):
        if rival.get(field) is None or proof.get(gate) is None:
            return 'unmeasured'
        if rival[field] < proof[gate]:
            return cause
    return 'other'


def separated(a, b):
    """An unranked query can only be isolated with explicit non-overlap."""
    boxes = [json.loads(r['geometry']).get('bounds') for r in (a,b)]
    if not all(box and len(box)==4 and box[0]<box[2] and box[1]<box[3] for box in boxes):
        return False
    x, y = boxes
    return x[2] <= y[0] or y[2] <= x[0] or x[3] <= y[1] or y[3] <= x[1]


def assignments(members, decisions, rankings, settings, reflection):
    """Return persistently separated winners, never changing a membership."""
    from .body_identity import quality
    from .contact_anchors import _distinct, joint_options
    from .joint_claims import partial
    if not 2 <= len(members) <= MAX_PARTICIPANTS:
        return {}, 'crowd_limit'
    active, obstacles, locked = [], [], set()
    for r in members:
        q = quality(r)
        if max(q.get('expected_people') or 0, q.get('detected_people') or 0) > len(members):
            return {}, 'incomplete_cue'
        d = decisions[r['id']]
        if d.get('reason') == 'measured_face_association' and d.get('person'):
            locked.add(d['person'])
        elif q.get('query_only'):
            obstacles.append(r)
        elif not rankings.get(r['id']):
            return {}, 'missing_ranking'
        else:
            active.append(r)
    if (not active or any(not r.get('geometry') for r in members)
            or not _distinct(members)):
        return {}, 'unverified_separation'
    for a,b in combinations(members, 2):
        x, y = a.get('_face_vector'), b.get('_face_vector')
        if x is not None and y is not None and len(x)==len(y) and float(x @ y) >= reflection:
            return {}, 'possible_reflection'
    if any(not separated(a,b) for a in active for b in obstacles):
        return {}, 'overlapping_obstacle'
    margin = max(1e-6, settings['ambiguity_margin'])
    domains = []
    for r in active:
        candidates = [(owner,mean,low) for mean,low,owner,_,_,_ in joint_options(rankings[r['id']],settings)
                      if owner not in locked and mean >= settings['match_threshold']
                      and low >= settings['cohesion_threshold']]
        domains.append(candidates)
    trace = {}
    chosen = partial(domains, lambda i,a,j,b: a[0] is None or a[0]!=b[0],
                     settings['match_threshold'], margin, diagnostics=trace)
    if trace['status']=='budget_exhausted':
        return {}, 'combination_limit'
    winners = {active[i]['id']:option for i,option in chosen}
    # A rejected winner can no longer explain away a rival of another row.
    while winners:
        occupied = locked | {option[0] for option in winners.values()}
        failed = {oid for oid,(_,score,_) in winners.items() if any(
            owner not in occupied and score-raw < margin
            for _,_,owner,_,_,raw in rankings[oid])}
        if not failed:
            break
        for oid in failed:
            del winners[oid]
    return winners, 'partial' if winners else 'ambiguous'


def review(rows, decisions, rankings, settings, frozen, *, reflection, limit):
    """One bounded off-shot recheck per query. Missing rivals always abstain."""
    from . import episode_claims, paired_consumers
    if not frozen or not frozen.modes:
        return
    prepared, cache = {}, {}
    allowance = min(limit, 100000)
    cost = None
    cues = defaultdict(list)

    def verify(r, owner):
        nonlocal allowance, cost
        d = decisions[r['id']]
        result = d.get('outside_shot')
        if not r.get('_paired_input'):
            return 'missing_input'
        if result is None:
            if cost is None:
                cost = sum(2*len(mode) for groups in frozen.modes.values() for mode in groups)
            if cost > allowance:
                return 'budget'
            allowance -= cost
            with getattr(paired_consumers, 'diagnostics', nullcontext)():
                result = episode_claims.external(r, frozen, prepared, cache=cache)
            d['outside_shot'] = result
        if result.get('owners') != len(frozen.modes) or not result.get('complete'):
            return 'incomplete'
        if episode_claims.strong(result,owner,settings):
            return 'confirmed'
        return 'disputed'

    for r in rows:
        d = decisions[r['id']]
        cues[r.get('scan'),r['cue']].append(r)
        if d.get('reason') == 'weak_body_alternative':
            d['input_dispute']['outside'] = verify(r,d['input_dispute']['owner'])
        if (d.get('reason') == 'ambiguous_or_insufficient_face_body_bank'
                and d.get('failed_checks') == ['margin']):
            cause = rival_cause(d)
            info = d['rival_review'] = dict(cause=cause, owner=d.get('query_owner'))
            if cause == 'support' and d.get('rival') in frozen.modes and d.get('query_owner') in frozen.modes:
                info['outside'] = verify(r,d['query_owner'])
    for members in cues.values():
        if not 2 <= len(members) <= MAX_PARTICIPANTS:
            continue
        targets = [r for r in members if decisions[r['id']].get('reason') in (
            'body_copresence_conflict','ambiguous_or_insufficient_face_body_bank','body_group_ambiguous')]
        if not targets:
            continue
        winners, status = assignments(members,decisions,rankings,settings,reflection)
        for r in targets:
            oid = r['id']
            d = decisions[oid]
            trial = d['joint_trial'] = dict(status=status, participants=len(members))
            if oid not in winners:
                if winners:
                    trial['status'] = 'abstain'
                continue
            owner, score, low = winners[oid]
            trial.update(owner=owner, score=score, minimum=low, outside=verify(r,owner))
            trial['confirmed'] = trial['outside'] == 'confirmed'


def export(proof, result):
    from .fragmentation_records import code, numbers, person
    for field in ('joint_trial','rival_review','input_dispute'):
        if isinstance(item := proof.get(field), dict):
            summary = result[field] = numbers(item,('participants','score','minimum','confirmed','threshold'))
            if item.get('owner'):
                summary['owner'] = person(item['owner'])
            for key in ('status','outside','cause','side'):
                if item.get(key):
                    summary[key] = code(item[key])
    if 'outside_shot' in result:
        result['outside_shot'].update(numbers(proof['outside_shot'],(
            'surviving_size','segment_endpoint','endpoint_confirmed','credible_switch')))
