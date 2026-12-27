"""Conservative, non-transitive recovery of short masked fragments."""
from collections import Counter, defaultdict
from itertools import chain, combinations

from .body_identity import independent, quality
from .database import encoded
from .foreground_clock import separate, step
from .foreground_contact import consensus
from .foreground_cut_contact import cut_contact
from .foreground_identity import Scene, accept
from .foreground_motion import frame_distance
from .foreground_scenes import cost, snapshot, writable
from .masked_face_claims import reservations


def target(rows):
    """Preserve committed and read-only owners. Ambiguous choices are vetoes."""
    fixed = {r['person'] for r in rows if r['person'] and not r['selected']}
    if not fixed:
        fixed = {r['person'] for r in rows if r['person'] and r['status'] == 'accepted'}
    if fixed:
        return next(iter(fixed)) if len(fixed) == 1 else None
    support = Counter(r['person'] for r in rows)
    def priority(r):
        return (-support[r['person']], r['seconds'], r['geometry'], quality(r).get('pixel_digest') or '')
    return next((r['person'] for r in sorted(rows, key=priority) if r['person']), None)


def clean_group(scene, rows):
    """Every view must be independently supported, including the weakest one."""
    if (not max(3, scene.settings['contact_birth_support']) <= len(rows) <= 8
            or len(independent(rows, scene.settings)) != len(rows)
            or len({r['cue'] for r in rows}) != len(rows)
            or not all(scene.eligible(r) for r in rows)):
        return
    masks = [scene.mask(r) for r in rows]
    if (sum(m['head'] >= 2 and m['torso'] >= 3 for m in masks) < 2
            or any(m['head'] < 2 and m['torso'] < 4 for m in masks)
            or any(quality(r).get('mask_overlap_peak') for r in rows)):
        return
    values = []
    for a, b in combinations(rows, 2):
        value = scene.score(a, b)
        if (value < scene.settings['cohesion_threshold'] + scene.margin
                or value - max(scene.rival(a, b), scene.rival(b, a)) < scene.margin):
            return
        values.append(value)
    mean = sum(values) / len(values)
    if mean >= scene.floor + max(.1, 2 * scene.margin):
        return dict(minimum=min(values), mean=mean, witness_ids=[r['id'] for r in rows])


def bracket(scene, group):
    """An incomplete query needs two independent, already proven endpoints."""
    bonus = min(scene.settings.get('scene_match_bonus') or 0., scene.floor / 4)
    if bonus <= 0:
        return
    ordered = sorted(group, key=lambda r: r['cue'])
    if any(not step(x, y, float('inf')) for x, y in zip(ordered, ordered[1:])):
        return
    for a, b in zip(ordered, ordered[1:]):
        if not 1 < b['cue'] - a['cue'] <= scene.settings.get('contact_max_hidden', 0) + 1:
            continue
        for cue in range(a['cue'] + 1, b['cue']):
            for r in scene.by_cue.get(cue, ()):
                if (r['proof'].get('reason') != 'unresolved_mask_singleton'
                        or not r['proof'].get('mask_pending', {}).get('upper_body_gap')
                        or not step(a, r, 10) or not step(r, b, 10)
                        or not scene.eligible(r, allow_unbound=True) or scene.mask(r)['torso'] < 3
                        or len(independent([a, r, b], scene.settings)) != 3):
                    continue
                sizes = [scene.mask(x)['pixels'] for x in (a, r, b)]
                values = [scene.score(r, x) for x in (a, b)]
                if (max(sizes) <= 2 * min(sizes) and min(values) + bonus >= scene.settings['cohesion_threshold']
                        and sum(values) / 2 + bonus >= scene.floor
                        and all(v - max(scene.rival(r, x), scene.rival(x, r)) >= scene.margin
                                for x, v in zip((a, b), values))):
                    yield r, values


def supported_context(a, b, extra):
    """Anonymous appearances alone must not join unrelated short videos."""
    if any(frame_distance(x, y) <= 8 for x in a for y in b):
        return True
    # Across a cut the thumbnails can differ substantially. Require both a
    # separate bracket observation and compatible, ordered capture context.
    if len(extra) != 1:
        return False
    query, _ = extra[0]
    size = quality(query).get('frame_size')
    if not size or any(quality(r).get('frame_size') != size for r in a + b):
        return False
    adjacent = sorted(a + b + [query], key=lambda r: r['cue'])
    return all(step(left, right, 10)
               for left, right in zip(adjacent, adjacent[1:]))


def returns(scene, first, second, *, db=None, room=0):
    def groups(rows):
        by_owner = defaultdict(list)
        for r in rows:
            if r['person'] or r['proof'].get('reason') == 'incomplete_mask_singleton':
                by_owner[r['person'] or r['id']].append(r)
        for group in by_owner.values():
            if any(r['proof'].get('reason') == 'body_confirmed_core_attachment' for r in group):
                if (not all(r['status'] == 'accepted' for r in group)
                        or not any(r['role'] == 'anchor' and r['proof'].get('reason') == 'body_scene_core'
                                   for r in group)):
                    continue
            if all(r['proof'].get('reason') in ('contact_birth_pending', 'anonymous_body_track',
                    'body_scene_core', 'body_core_attachment', 'body_confirmed_core_attachment', 'mask_global_confirmation',
                    'incomplete_mask_singleton') and not r['proof'].get('reference_scope') for r in group):
                yield group
    if db is not None:
        from .foreground_cut_contact import pending_splits
        for group in pending_splits(scene,first,second):
            if check := cut_contact(db,scene,group,room):
                yield 'mask_fragment_return', [(target(group), group)], check
    for a in groups(first):
        for b in groups(second):
            group = a + b
            if (not any(r['proof'].get('reason') in ('anonymous_body_track', 'contact_birth_pending',
                                                     'mask_global_confirmation') for r in group)
                    or any(r.get('face_person') or r.get('_face_vector') is not None for r in group)):
                continue
            owner = target(group)
            if not owner:
                continue
            if not (proof := clean_group(scene, group)):
                if check := cut_contact(db, scene, group, room):
                    yield 'mask_fragment_return', [(owner, group)], check
                continue
            extra = list(bracket(scene, group))
            if separate(a[0], b[0]) and supported_context(a, b, []):
                # The complete clique and camera already suffice, in either
                # order. Do not invent a temporal bracket for an extra row.
                proof['order_independent'] = True
                extra = []
            elif separate(a[0], b[0]):
                # No shared clock. A lookalike or matching background cannot
                # establish the order. Demand the distinct interior query.
                if len(extra) != 1 or proof['minimum'] < scene.floor + max(.12, 2 * scene.margin):
                    continue
            if not supported_context(a, b, extra):
                continue
            if len(extra) == 1:
                row, values = extra[0]
                proof.update(adjacent=row['id'], bracket_scores=values)
                group.append(row)
            yield 'mask_fragment_return', [(owner, group)], proof


def companions(scene, groups, proof):
    """Keep the original strict face ID across a cut, never infer it from a peer."""
    partner, _ = groups[0]
    peers = dict.fromkeys(proof['witness_ids'], partner)
    for owner, rows, evidence in consensus(scene, {}, peer_owners=peers):
        if len({r['scan'] for r in rows}) == 2:
            yield (owner, rows), evidence


def proposal(db, scene, reason, groups, proof):
    """Validate a whole assignment against the frozen scene and every rival."""
    owners = {owner for owner, _ in groups}
    if None in owners or len(owners) != len(groups):
        return
    ids = {r['id'] for _, rows in groups for r in rows}
    updates = []
    if len(ids) != sum(len(rows) for _, rows in groups):
        return
    for owner, rows in groups:
        if len({r['cue'] for r in rows}) != len(rows):
            return
        for r in rows:
            previous = r['person']
            if (r['proof'].get('contested_by') or r['proof'].get('query_only_reason')
                    or r['proof'].get('view_exclusion') or r['proof'].get('contact_correction')
                    or (r['cue'], owner) in scene.reserved or r.get('face_person') not in (None, owner)
                    or any(x['id'] not in ids and owner in (x['person'], x['face_person'])
                           for x in scene.by_cue[r['cue']])):
                return
            if previous and previous != owner:
                # An anonymous local plan is still inside the transaction. It
                # may follow a frozen ID only as a complete, unowned group.
                local = (r['status'] == 'accepted' and r['proof'].get('reason') in (
                    'body_scene_core', 'body_core_attachment', 'mask_torso_support', 'mask_group_confirmed')
                    and not r.get('face_person') and r.get('_face_vector') is None
                    and not r['proof'].get('global_merge')
                    and (reason == 'mask_stationary_return' or
                         any(x['person'] == owner and not x['selected'] for x in rows)))
                if (not r['selected'] or not (r['status'] == 'provisional' or local)
                        or any(x['id'] not in ids for x in scene.groups[previous])
                        or not writable(db, previous, r['scan'])):
                    return
            if r['selected'] and (r['status'] != 'accepted' or previous != owner):
                if r.get('_face_vector') is not None and not scene.guard.allows(r, [], owner):
                    return
                updates.append((owner, r))
    if updates:
        return ids, owners, updates, reason, proof


def pair(first, second, settings, scores, guard, *, ordered=False):
    left, right = (first, second) if ordered else sorted((first, second), key=lambda item: min(r['seconds'] for r in item[1]))
    return context_for([left, right], settings, scores, guard)


def context_for(fragments, settings, scores, guard):
    if sum(f[0]['total'] for f in fragments) > settings['contact_max_cues']:
        return
    offset = 0
    parts, claims = [], []
    for scan, group, reserved in fragments:
        parts.append([dict(r, cue=r['cue'] + offset, scene_offset=offset) for r in group] if offset else group)
        claims.extend((cue + offset, owner, oid) for cue, owner, oid in reserved)
        offset += scan['total']
    rows = list(chain.from_iterable(parts))
    decisions = {r['id']: dict(r['proof'], person=r['person'], status=r['status']) for r in rows}
    scene = Scene(rows, decisions, settings, scores, guard, dict(masked_face_claims=claims))
    if any(len(group) > 16 for group in scene.by_cue.values()):
        return
    return scene, *parts


def short_turns(db, fragments, settings, scores, guard):
    """Four direct views can straddle two cuts. Do not chain pair matches."""
    from .foreground_partners import partners
    if not 3 <= len(fragments) <= 8:
        return
    def start(part):
        return min(r['seconds'] for r in part[1])
    from .foreground_assignment import across
    for triple in combinations(sorted(fragments, key=start), 3):
        if (not any(f[0]['selected'] for f in triple)
                or any(separate(a[1][0], b[1][0]) for a, b in combinations(triple, 2))
                or not any(f[0]['total'] == 1 for f in triple)
                or any(not 0 < start(b) - max(r['seconds'] for r in a[1])
                       for a, b in zip(triple, triple[1:]))):
            continue
        ctx = context_for(triple, settings, scores, guard)
        if not ctx:
            continue
        scene = ctx[0]
        from .foreground_occluded import cut_plans
        for plan in cut_plans(db, scene):
            if plan[4]['scans'] == 3:
                yield plan
        for reason, groups, proof in across(scene):
            if proof['scans'] == 3 and (plan := proposal(db, scene, reason, groups, proof)):
                yield plan
        if any(start(b) - max(r['seconds'] for r in a[1]) > 3 for a, b in zip(triple, triple[1:])):
            continue
        for reason, groups, proof in partners(scene):
            if reason != 'mask_partner_turn' or len({r['scan'] for r in groups[0][1]}) != 3:
                continue
            plan = proposal(db, scene, reason, groups, dict(proof, scans=3))
            if plan:
                yield plan


def proposals(db, scans, fragments, config, expected, settings, scores, guard, remaining):
    from .foreground_profile import proposals as profile_plans
    from .foreground_layout import matches
    from .foreground_repetition import plans as repeated
    from .foreground_body_pair import plans as bodies
    repeatable = [f for f in fragments if not any(r['proof'].get('mask_cohort') for r in f[1])]
    # An otherwise dormant scan only participates in an extension of a
    # repeated group. Keep all other cross-scan proposals unchanged.
    fragments = [f for f in fragments if not f[0].get('repeat_only')]
    ordinary = [f for f in repeatable if not f[0].get('repeat_only')]
    yield from bodies(db, ordinary, settings, scores, guard, remaining)
    yield from repeated(db, repeatable, settings, scores, guard, remaining)
    yield from short_turns(db, ordinary, settings, scores, guard)
    yield from profile_plans(db, scans, ordinary, config, settings, scores, guard)
    for first, second in combinations(fragments, 2):
        if not first[0]['selected']:
            break
        context = pair(first, second, settings, scores, guard)
        if not context:
            continue
        scene, a, b = context
        if any(r['proof'].get('mask_cohort') for r in chain(a, b)):
            if not scene.reserved:
                for source, query in ((a, b), (b, a)):
                    for groups, proof in matches(scene, source, query):
                        plan = proposal(db, scene, 'cohort_continuation', groups, proof)
                        if plan:
                            yield plan
            continue
        from .foreground_partners import partners
        from .foreground_boundary import crossings
        from .foreground_edges import extensions
        from .foreground_static import stationary
        from .foreground_triad import triads
        from .foreground_assignment import across
        from .foreground_occluded import cut_plans
        from .foreground_pair_control import plans as controlled
        yield from controlled(db, scene)
        yield from cut_plans(db, scene)
        from .foreground_pixel_cut import matches as pixels
        for reason, groups, proof in chain(pixels(db, scene, a, b, remaining), across(scene),
                                           triads(scene), stationary(db, scene, a, b, remaining),
                                           extensions(db, scene, a, b, config, remaining)):
            if (plan := proposal(db, scene, reason, groups, proof)):
                yield plan

        # Opposite directions compete under the same plan/owner vetoes. No
        # evidence, timestamp or decision is carried from one to the other.
        directions = [context]
        if separate(a[0], b[0]):
            other = (second, first) if a is first[1] else (first, second)
            directions.append(pair(*other, settings, scores, guard, ordered=True))
        for index, (scene, a, b) in enumerate(directions):
            for reason, groups, proof in chain(returns(scene, a, b, db=db, room=remaining), partners(scene),
                                               crossings(db, scene, a, b, expected)):
                if index and (reason == 'mask_partner_return' or proof.get('order_independent')):
                    continue  # order independent
                if len(directions) > 1:
                    proof = dict(proof, independent_clocks=True)
                plan = None
                if reason == 'mask_fragment_return':
                    related = list(companions(scene, groups, proof))
                    if len(related) == 1:
                        group, evidence = related[0]
                        plan = proposal(db, scene, reason, groups + [group], dict(proof, companion=evidence))
                if not plan:
                    plan = proposal(db, scene, reason, groups, proof)
                if plan:
                    yield plan


def recover(db, scans, config, stamp, expected, settings, scores, guard, remaining, budget, available, *, history=None, direct=None, selected=None):
    if settings['min_support'] > 2 or settings['contact_birth_support'] > 2:
        return
    from .foreground_repetition import prior_view
    fragments = []
    for scan in reversed(scans):
        if not scan['selected'] and not fragments:
            return
        rows = snapshot(db, scan, stamp, expected, grouping=guard.grouping)
        if not rows or not any(quality(r).get('contact_review') or r['proof'].get('mask_cohort') for r in rows):
            continue
        if not any(r['status'] == 'provisional' or r['proof'].get('mask_cohort') or r['proof'].get('reason') in (
                'incomplete_mask_singleton', 'unresolved_mask_singleton', 'mask_global_confirmation',
                'mask_torso_support', 'mask_group_confirmed', 'unconfirmed_contact_face', 'body_anchor_keypoint_rules', 'body_scene_core') for r in rows):
            if not scan['selected'] or not any(prior_view(r) for r in rows):
                continue
            scan = dict(scan, repeat_only=True)
        remaining -= cost(rows)
        if remaining < 0:
            return
        for r in rows:
            r['selected'] = scan['selected']
            r['clock_origin'] = scan.get('clock_origin')
        fragments.append((scan, rows, reservations(db, scan['id'], expected)))
    plans = []
    for plan in proposals(db, scans, fragments, config, expected, settings, scores, guard, remaining):
        ids, owners, updates, _, proof = plan
        available -= len(owners)
        budget -= 1024 * (1 + len(ids)) + len(updates) * (2048 + len(encoded(proof).encode()))
        if budget < 0 or available < 0:
            return  # Never resolve ambiguity using just a prefix of proposals.
        plans.append(plan)
    from .foreground_assignment import BODY_ONLY
    # Changing a provisional owner advances its version. Preserve any already
    # valid consolidation nomination until the normal full replay consumes it.
    defer = False
    if selected and any(p[3] in BODY_ONLY for p in plans):
        from .consolidation_queue import expand
        defer = len(expand(db, selected, config)) > len(selected)
    used = Counter(oid for ids, _, _, _, _ in plans for oid in ids)
    claimed = Counter(owner for _, owners, _, _, _ in plans for owner in owners)
    changed = set()
    for ids, owners, updates, reason, proof in plans:
        if defer and reason in BODY_ONLY:
            continue
        if direct is not None:
            scans_used = {r['scan'] for _, rows, _ in fragments for r in rows if r['id'] in ids}
            if reason not in BODY_ONLY or not (scans_used & direct and scans_used - direct):
                continue
        if any(used[x] > 1 for x in ids) or any(claimed[x] > 1 for x in owners):
            continue
        if reason in ('mask_occlusion_return', 'mask_companion_return', 'mask_occupant_return'):
            from .database import read_installation
            import time
            key = proof['companion_id']
            db.execute("INSERT OR IGNORE INTO people VALUES (?,?,?,?,?,?)",
                       (key, scans[0]['scope'], scans[0]['namespace'], time.time(), None,
                        f'stash-ai-recognition:{read_installation(db)}:{key}'))
        label = None
        if reason == 'mask_stationary_return' and history:
            from .foreground_lineage import retain
            label = retain(db, history, ids, updates, stamp, {s['id'] for s in scans if s['selected']})
            if label:
                changed.add(label[1])
        for owner, r in updates:
            d = r['proof']
            if label:
                d['retained_body_label'] = True
                owner = label[0]
            companion = proof.get('companion')
            if reason == 'cohort_continuation':
                accept(d, owner, reason, mask_continuation=proof)
            elif companion and r['id'] in companion['witness_ids']:
                accept(d, owner, 'mask_face_consensus', mask_faces=companion, mask_fragment=proof)
            else:
                accept(d, owner, reason, mask_fragment=proof)
            d.pop('foreground_query', None)
            db.execute("UPDATE body_members SET person=?,status='accepted',role='auxiliary',proof=? "
                       "WHERE observation=? AND policy=?", (owner, encoded(d), r['id'], stamp))
            changed.add(r['scan'])
    from .assignment_delta import enqueue
    for scan in scans:
        if scan['id'] in changed:
            enqueue(db, scan['scope'], scan['namespace'], dict(scan=scan['id'], scene=scan['scene']),
                    config, True, 'mask_fragment_recovery')
    return changed
