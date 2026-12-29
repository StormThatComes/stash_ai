"""Nominate an earlier masked fragment for one ordinary retained-scope rebuild."""
from .body_guards import FaceGuard
from .body_identity import Scores, enabled, independent, policy
from .body_observations import contract
from .foreground_identity import active, evidence
from .foreground_profile import anchors, profile, support
from .foreground_scenes import candidates, cost, snapshot, writable


def witnesses(row):
    """Only direct observations used by a completed assignment can nominate."""
    if row['status'] != 'accepted' or row['role'] != 'auxiliary':
        return ()
    proof = row['proof']
    group = proof.get('mask_fragment')
    if not group or proof.get('reference_scope') != 'scene':
        return ()
    return (*group.get('witness_ids', ()), *group.get('companion', {}).get('witness_ids', ()))


def profiles(db, scans, rows, config, settings):
    """Two face views can justify replaying a frozen provisional body.

    Do not transfer a stale provisional owner. The joint rebuild will compute
    both the face partition and body owners from the original observations.
    """
    cfg = config.data
    if (cfg['clustering']['auxiliary_min_support'] > 2 or cfg['recognition']['min_identity_support'] > 2
            or not settings.get('scene_match_bonus')):
        return
    roots = [r for r in rows if r.get('face_person') and r.get('person') and r.get('face')
             and (r['status'], r['proof'].get('reason')) in (
                 ('accepted', 'measured_face_association'), ('provisional', 'contact_birth_pending'))]
    totals = {s['id']: s['total'] for s in scans}
    if not roots:
        return
    scores = Scores(config)
    guard = FaceGuard(db, config, scores=scores)
    for query in rows:
        if profile(query) is None:
            continue
        bank = anchors(db, scans, config, query['seconds'])
        nominated = set()
        for root in roots:
            if (root['selected'] == query['selected'] or root['face'] not in bank
                    or totals[root['scan']] + totals[query['scan']] > settings['contact_max_cues']):
                continue
            if root['status'] == 'accepted' and root['face_person'] != root['person']:
                continue
            face = dict(root, person=root['face_person'])
            if any(support(query, face, bank, settings, scores, guard, cfg)):
                nominated.add(root['scan'] if query['selected'] else query['scan'])
        if len(nominated) == 1:
            yield from nominated


def endpoints(db, scans, rows, config, limits, room):
    """Rebuild a frozen single-cue query only after a unique boundary check."""
    from collections import defaultdict
    from .foreground_edges import extensions
    from .foreground_fragments import pair
    from .masked_face_claims import reservations
    groups = defaultdict(list)
    for row in rows:
        groups[row['scan']].append(row)
    frozen = [s for s in scans if not s['selected'] and s['total'] == 1 and
              any(r['proof'].get('reason') == 'body_anchor_keypoint_rules' for r in groups[s['id']])]
    if not frozen:
        return
    scores = Scores(config)
    guard = FaceGuard(db, config, scores=scores)
    def fragment(s):
        return s, groups[s['id']], reservations(db, s['id'], contract(config))
    current = [fragment(s) for s in scans if s['selected'] and len(groups[s['id']]) >= 3]
    for scan in frozen:
        query = fragment(scan)
        matches = 0
        for other in current:
            context = pair(query, other, limits, scores, guard)
            if context:
                matches += sum(1 for _ in extensions(db, *context, config, room, frozen=True))
        if matches == 1:
            yield scan['id']


def rebindings(db, scans, rows, config, limits):
    """A later face decision can invalidate an otherwise complete body core.

    This is a dependency check, not an instruction to merge. Require independent
    body confirmation on both sides and rerun the normal joint solver once.
    """
    from collections import defaultdict
    current, frozen = defaultdict(list), defaultdict(list)
    totals = {s['id']: s['total'] for s in scans}
    for r in rows:
        if not r['person']:
            continue
        if not r['selected']:
            frozen[r['person']].append(r)
        elif (r['status'] == 'accepted' and r['role'] == 'anchor' and r['face_person'] == r['person']
              and r['proof'].get('reason') == 'measured_face_association' and evidence(r, paired_face=True)):
            current[r['person'], r['scan']].append(r)
    scores = Scores(config)
    threshold = max(limits['match_threshold'], limits['cohesion_threshold']) + limits['ambiguity_margin']
    for owner, group in frozen.items():
        targets = {r['face_person'] for r in group if r['face_person']}
        scan = group[0]['scan']
        if (len(targets) != 1 or owner in targets or len(group) < 2 or
                not all(r['scan'] == scan and r['status'] == 'accepted' and r['role'] == 'anchor'
                        and r['proof'].get('reason') in ('body_scene_core', 'body_core_attachment')
                        and not r['proof'].get('global_merge') and evidence(r, paired_face=True) for r in group)
                or len(independent(group, limits)) < 2 or not writable(db, owner, scan)):
            continue
        for (person, other), roots in current.items():
            if (person in targets and totals[scan] + totals[other] <= limits['contact_max_cues']
                    and len(independent(roots, limits)) >= 2
                    and all(scores.compare_query(r, [s])[0] >= threshold for r in group for s in roots)):
                yield scan
                break


def layouts(db, scans, rows, config, limits):
    """A later full layout may warrant one joint replay of an earlier query."""
    from collections import defaultdict
    from .foreground_fragments import pair, proposal
    from .foreground_layout import matches
    from .masked_face_claims import reservations
    anchors = {r['scan'] for r in rows if r['selected'] and r['status'] == 'accepted'
               and r['proof'].get('reason') == 'distinct_visible_subject'}
    if not anchors:
        return
    groups = defaultdict(list)
    for r in rows:
        groups[r['scan']].append(r)
    scores = Scores(config)
    guard = FaceGuard(db, config, scores=scores)
    expected = contract(config)
    sources = [(s, groups[s['id']], reservations(db, s['id'], expected)) for s in scans if s['id'] in anchors]
    for scan in scans:
        group = groups[scan['id']]
        if scan['selected'] or not group or any(r['status'] == 'accepted' or r['face_person'] for r in group):
            continue
        reasons = {r['proof'].get('reason') for r in group}
        ordinary = {'indistinguishable_bodies', 'body_scene_core'}
        # A local competition may leave other cues without enough joints.
        # Those rows can remain bystanders, never the proposed return.
        if not reasons <= ordinary and not (
                {'indistinguishable_bodies', 'body_group_competing_identity'} <= reasons
                and all(r['status'] == 'withheld' and not r['person'] for r in group)
                and reasons <= ordinary | {'body_group_competing_identity', 'body_anchor_keypoint_rules',
                                           'body_group_ambiguous'}):
            continue
        if any(not writable(db, p, scan['id']) for p in {r['person'] for r in group if r['person']}):
            continue
        # Simulate the writable selection on copies only. Never copy the result
        # into the run. The ordinary joint pass has to prove it again.
        query = scan, [dict(r, selected=True) for r in group], reservations(db, scan['id'], expected)
        candidates = set()
        for source in sources:
            ctx = pair(source, query, limits, scores, guard, ordered=True)
            if not ctx or ctx[0].reserved:
                continue
            scene, left, right = ctx
            for assignments, proof in matches(scene, left, right):
                if proposal(db, scene, 'cohort_continuation', assignments, proof):
                    candidates.add(source[0]['id'])
        if len(candidates) == 1:
            yield scan['id']


def masked_groups(db, scans, rows, config, limits, room):
    """Check incoming anchors against frozen provisional queries on copies."""
    from collections import defaultdict
    from itertools import chain
    from .foreground_fragments import pair, proposal
    from .foreground_static import stationary
    from .foreground_triad import triads
    from .masked_face_claims import reservations
    queries = {r['scan'] for r in rows if not r['selected'] and r['status'] == 'provisional'
               and r['proof'].get('reason') in ('body_scene_core', 'contact_birth_pending')}
    if not queries:
        return
    groups = defaultdict(list)
    for r in rows:
        groups[r['scan']].append(r)
    scores = Scores(config)
    guard = FaceGuard(db, config, scores=scores)
    expected = contract(config)

    def fragment(s):
        return (s, [dict(r, selected=True, clock_origin=s.get('clock_origin')) for r in groups[s['id']]],
                reservations(db, s['id'], expected))

    sources = [fragment(s) for s in scans if s['selected'] and
               any(r['status'] == 'accepted' and r['person'] and not r['face_person'] for r in groups[s['id']])]
    for scan in scans:
        if scan['id'] not in queries:
            continue
        query = fragment(scan)
        matches = set()
        for source in sources:
            ctx = pair(source, query, limits, scores, guard)
            if not ctx:
                continue
            scene, left, right = ctx
            for reason, assignments, proof in chain(triads(scene), stationary(db, scene, left, right, room)):
                plan = proposal(db, scene, reason, assignments, proof)
                if plan and all(r['scan'] == scan['id'] and r['status'] == 'provisional'
                                for _, r in plan[2]):
                    matches.add(source[0]['id'])
        if len(matches) == 1:
            yield scan['id']


def pending_companions(rows):
    """The two accepted witnesses may have an unresolved neighbour in each scan."""
    frozen = {r['id']: r for r in rows if not r['selected'] and r['status'] == 'accepted'}
    pending = {r['scan'] for r in rows if r['person'] and r['status'] == 'provisional'
               and r['proof'].get('reason') == 'body_scene_core'}
    for query in rows:
        if (not query['selected'] or query['scan'] not in pending or not query['person']
                or query['proof'].get('reason') != 'mask_core_query'):
            continue
        ids = set(witnesses(query))
        if len(ids) != 3 or query['id'] not in ids:
            continue
        peers = [frozen[i] for i in ids if i in frozen]
        if (len(peers) == 2 and peers[0]['scan'] in pending
                and all(r['scan'] == peers[0]['scan'] and r['person'] == query['person'] for r in peers)):
            yield peers[0]['scan']


class BoundarySelection(list):
    """Only the masked path asks to replay these scenes, never their faces."""

    def __init__(self, items, boundary):
        super().__init__(items)
        self.boundary = [s for s in items if s['scan'] in boundary]
        self.faces = [s for s in items if s['scan'] not in boundary]


class BodySelection(list):
    """Writable scans for direct body checks, with the current face partition frozen."""


def expand(db, selected, config):
    """Read candidate scan IDs only. Apply no labels and make no database writes."""
    from .replay_intervention import omitted
    data = config.data['sapiensid']
    options = data['consolidation']
    if (not selected or options['scope'] != 'retained' or len(selected) >= options['max_scenes']
            or len(selected) > 32 or not enabled(config) or omitted('global_body_merge')):
        return selected
    local, match = data['identities'], data['global_matching']
    if (not active(local) or not match['enabled']
            or max(match['min_support'], local['min_support'], local['contact_birth_support']) > 2):
        return selected
    allowed = set(options['scene_ids'])
    stamp, expected = policy(config), contract(config)
    scans = [s for s in candidates(db, selected, local['contact_max_cues'])
             if s['selected'] or not allowed or s['scene'] in allowed]
    if not any(not s['selected'] for s in scans):
        return selected
    remaining = data['execution']['reference_bytes']
    rows = []
    for scan in scans:
        count = db.execute('SELECT COUNT(*) FROM body_cues WHERE scan=? AND contract=?',
                           (scan['id'], expected)).fetchone()[0]
        if count != scan['total']:
            continue
        group = snapshot(db, scan, stamp, expected)
        remaining -= cost(group)
        if remaining < 0:
            return selected
        rows.extend(dict(r, selected=scan['selected']) for r in group)
    dormant = {r['id']: r['scan'] for r in rows if not r['selected'] and r['status'] != 'accepted'}
    nominated, boundary = set(), set()
    for r in rows:
        if r['selected']:
            target = boundary if r['proof'].get('reason') == 'mask_boundary_path' else nominated
            target.update(dormant[oid] for oid in witnesses(r) if oid in dormant)
    limits = dict(local, **{k: max(local[k], match[k]) for k in (
        'match_threshold', 'cohesion_threshold', 'ambiguity_margin')})
    nominated.update(pending_companions(rows))
    from .foreground_pair_evidence import companions
    nominated.update(companions(db, rows, config, limits))
    from .foreground_assignment import nominate
    body_only = set()
    nominated.update(nominate(db, scans, rows, config, limits, remaining, body_only=body_only))
    nominated.update(masked_groups(db, scans, rows, config, limits, remaining))
    nominated.update(layouts(db, scans, rows, config, limits))
    nominated.update(rebindings(db, scans, rows, config, limits))
    nominated.update(profiles(db, scans, rows, config, limits))
    nominated.update(endpoints(db, scans, rows, config, limits, remaining))
    # A legacy rebuild still takes precedence. Do not silently include
    # additional scans in its face partition for an auxiliary body check.
    # An independent nomination still requests the regular joint rebuild.
    boundary -= nominated
    nominated.update(boundary)
    direct = not nominated and bool(body_only)
    if direct:
        nominated = body_only
    if not nominated or len(selected) + len(nominated) > options['max_scenes']:
        return selected
    extra = [dict(scene=s['scene'], scan=s['id']) for s in scans if s['id'] in nominated]
    items = sorted([*selected, *extra], key=lambda s: (int(s['scene']), s['scan']))
    if boundary:
        return BoundarySelection(items, boundary)
    return BodySelection(items) if direct else items


def recheck(db, selected, expanded, config):
    """Apply only the newly corroborated cross-scan bodies in this transaction."""
    from .body_cache import stamp
    from .foreground_fragments import recover
    data = config.data['sapiensid']
    local, match, budget = data['identities'], data['global_matching'], data['execution']
    limits = dict(local, **{k: max(local[k], match[k]) for k in (
        'match_threshold', 'cohesion_threshold', 'ambiguity_margin')})
    scopes = {s['scan'] for s in expanded}
    scans = [s for s in candidates(db, expanded, local['contact_max_cues'])
             if s['selected'] and s['id'] in scopes]
    if len(scans) != len(scopes):
        return False
    scores = Scores(config)
    changed = recover(db, scans, config, policy(config), contract(config), limits, scores,
                      FaceGuard(db, config, scores=scores), budget['reference_bytes'],
                      budget['plan_bytes'], budget['max_candidate_pairs'],
                      direct={s['scan'] for s in selected})
    if changed:
        # Only the original selection completed all normal rebuild stages.
        stamp(db, selected, config)
    return bool(changed)
