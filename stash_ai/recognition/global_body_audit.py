"""Bounded provenance of the last global body transaction and read-only recheck."""
import json

from .config import digest
from .database import encoded


def _key(scope, namespace):
    return 'last-global-body-plan:' + digest([scope, namespace])


_EXTRA_CHECKS = {
    'sparse_pairs': 'sparse_support',
    'reciprocal_pairs': 'shared_neighbours',
    'local_challenges': 'local_challenge',
    'isolated_minima': 'isolated_body_minimum',
}


def _corroboration(decision):
    """Summarise the extra verification separately from the compact body search."""
    if strict := decision.get('strict_consensus'):
        links = strict['links']
        extra = {key: sum(bool(pair.get(field)) for pair in links)
                 for key, field in _EXTRA_CHECKS.items()}
        extra['withdrawn_bodies'] = len({oid for pair in links for oid, _ in pair.get('withdrawals', ())})
        return dict(route='strict_consensus', verified_pairs=len(links),
                    direct_pairs=sum(bool(pair.get('decisive')) for pair in links),
                    body_pairs=sum('body' in pair for pair in links),
                    **{k: v for k, v in extra.items() if v})
    votes = [entry['independent_matches'] for entry in decision.get('link_reviews', ())
             if entry.get('origin') == 'unassigned_scene_links' and entry.get('confirmed')]
    if votes:
        return dict(route='unassigned_scene_links', independent_matches=min(votes))
    return {}


def _safe_details(item):
    if item.get('route') == 'strict_consensus':
        fields = ('verified_pairs','direct_pairs','body_pairs')
    elif item.get('route') == 'unassigned_scene_links':
        fields = ('independent_matches',)
    else:
        return {}
    if not all(type(item.get(k)) is int and 0 <= item[k] <= 1024 for k in fields):
        return {}
    result = dict(route=item['route'], **{k:item[k] for k in fields})
    if item['route'] == 'strict_consensus':
        # Old projections have no extra fields. Never expose raw plans or ids.
        for key in (*_EXTRA_CHECKS, 'withdrawn_bodies'):
            maximum = item['verified_pairs'] * (128 if key == 'withdrawn_bodies' else 1)
            if type(item.get(key)) is int and 0 < item[key] <= maximum:
                result[key] = item[key]
    return result


def project(decisions, applied, *, replay=False):
    from .fragmentation_records import code, person, obs
    rows = []
    remaining = 1024
    for d in decisions:
        people = d['people']
        if len(people) > remaining:
            return dict(components=rows, truncated=True)
        remaining -= len(people)
        target = applied.get(tuple(people))
        cores = d.get('cores', {})
        rows.append(dict(people=[person(p) for p in people], **_corroboration(d),
                         outcome=code(d['outcome']), blockers=[code(b) for b in d.get('blockers', ())[:8]],
                         applied_to=person(target), order=len(rows),
                         core_sizes=[len(cores.get(p, ())) for p in people],
                         examples=[[obs(oid) for oid in cores.get(p, ())[:2]] for p in people],
                         status=('rechecked' if replay else 'applied' if target else
                                 'blocked' if d['outcome'] != 'merge' else 'not_applied')))
    return dict(components=rows, truncated=False)


def record(db, config, scope, namespace, selected, decisions, applied):
    from .body_identity import policy
    value = dict(policy=policy(config), selection=digest(sorted(s['scan'] for s in selected)),
                 **project(decisions, applied))
    db.execute('INSERT OR REPLACE INTO metadata(key,value) VALUES (?,?)',
               (_key(scope,namespace), encoded(value)))


def compare(db, config, scope, namespace, scans):
    """Repeat the production planner on current evidence, without applying aliases."""
    from .body_identity import policy
    from .body_global import _report
    from .fragmentation_records import code
    import re
    row = db.execute('SELECT value FROM metadata WHERE key=?', (_key(scope,namespace),)).fetchone()
    previous = dict(status='unavailable')
    if row:
        saved = json.loads(row[0])
        if saved['policy'] != policy(config):
            previous = dict(status='different_policy')
        elif saved['selection'] != digest(sorted(s['id'] for s in scans.values())):
            previous = dict(status='different_scan_selection')
        else:
            # Whitelist the retained projection again at the export boundary.
            def token(value, prefix):
                return value if isinstance(value,str) and re.fullmatch(prefix+'[0-9a-f]{20}',value) else None
            previous = dict(status='recorded', truncated=bool(saved['truncated']), components=[
                dict(people=[token(p,'p') for p in item['people']], outcome=code(item['outcome']), **_safe_details(item),
                     status=code(item['status']), applied_to=token(item.get('applied_to'),'p'),
                     blockers=[code(b) for b in item['blockers']], order=i,
                     core_sizes=[int(v) for v in item['core_sizes']],
                     examples=[[token(o,'o') for o in side] for side in item['examples']])
                for i,item in enumerate(saved['components'])])
    final = _report(db,config,scope,namespace,compact=True,decisions_only=True)
    current = project(final['decisions'], {}, replay=True)
    before = {tuple(sorted(c['people'])) for c in previous.get('components',()) if c['status']=='applied'}
    for item in current['components']:
        if item['outcome']=='merge' and previous['status']=='recorded' and not previous['truncated']:
            item['same_group_applied'] = tuple(sorted(item['people'])) in before
    return dict(last_reconciliation=previous, current_compact_plan=current)


def changes(audit, groups, body, hybrid, splits=()):
    """Compare exact sets, never promote a blocked parent or infer missing edges."""
    from itertools import combinations
    previous = audit.get('last_reconciliation', {})
    current = audit.get('current_compact_plan', {})
    if previous.get('status') != 'recorded' or previous.get('truncated') or current.get('truncated'):
        return dict(status='incomplete_history', reviews=[])
    reviews = []
    for plan in current.get('components', []):
        people = sorted(plan['people'])
        if plan['outcome'] != 'merge' or plan.get('same_group_applied') or len(people) < 2:
            continue
        members = set(people)
        prior = [p for p in previous['components'] if members.intersection(p['people'])]
        exact = [p for p in prior if set(p['people']) == members]
        reasons = set(plan['blockers'])
        if not members <= groups.keys() or len({groups.get(p) for p in people}) != 1:
            reasons.add('mixed_or_unknown_group')
        if members.intersection(splits):
            reasons.add('split_member')
        supported = missing = 0
        for pair in combinations(people, 2):
            proof = body.get(pair)
            if not proof or proof.get('blockers') is None:
                reasons.add('unmeasured_body_pair')
            elif proof['blockers']:
                reasons.update(proof['blockers'])
            else:
                supported += 1
            guards = hybrid.get(pair, {}).get('blockers', ())
            if 'face_contradiction' in guards:
                reasons.add('face_contradiction')
            if 'missing_original_core_evidence' in guards:
                missing += 1
        reviews.append(dict(people=people, previous_orders=[p['order'] for p in prior],
            change='decision_changed' if exact else 'membership_changed' if prior else 'new_component',
            supported_pairs=supported, required_pairs=len(people)*(len(people)-1)//2,
            missing_hybrid_pairs=missing, blockers=sorted(reasons),
            status='blocked' if reasons else 'review_sources' if missing else 'review_only'))
    return dict(status='compared', reviews=reviews)
