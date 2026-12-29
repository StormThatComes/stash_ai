"""One-generation, scene-only recovery from a verified group layout."""
from collections import defaultdict

from .body_identity import independent
from .foreground_cohort import distinct, frames
from .foreground_motion import align, distinctive, frame_distance


def deferred_group(group, queries):
    """Both old competitors must have lost their claims in this scan."""
    old = {r['id']: r for r in queries}
    collision = False
    for row in group:
        if row['status'] != 'withheld':
            return False
        proof = row['proof']
        if proof.get('reason') == 'indistinguishable_bodies':
            evidence = proof.get('mask_cohort', {})
            if evidence.get('raw_collision_veto') or evidence.get('subjects'):
                return False
            collision |= evidence.get('collision_cues', 0) >= 2
            continue
        if proof.get('reason') != 'body_group_competing_identity':
            return False
        witnesses = proof.get('competing_witnesses') or ()
        if len(witnesses) != 2 or len(set(witnesses)) != 2:
            return False
        for key in witnesses:
            other = old.get(key)
            if (not other or other['status'] != 'withheld' or other['cue'] == row['cue']
                    or other['scan'] != row['scan'] or other['person'] or other.get('face_person')):
                return False
    return collision


def verified_alternatives(scene, layouts, proposals):
    """Compare every competing layout, including the runner in another view."""
    peers = [r for layout in layouts for r in layout]
    for source, query, proof in proposals.values():
        support = [r for r in peers if r['person'] == source['person']]
        if (len(independent(support, scene.settings)) < 2
                or len({r.get('seconds') for r in support if r.get('seconds') is not None}) < 2):
            return False
        rival = max(scene.score(r, query) for r in peers if r['person'] != source['person'])
        if proof['score'] - rival < scene.margin:
            return False
        proof['rival'] = max(proof['rival'], rival)
    return True


def matches(scene, sources, queries):
    # Only use a complete original layout or a fully verified motion step.
    # A recovered return must never establish the next one.
    reference = defaultdict(list)
    for r in sources:
        if (r['status'] == 'accepted' and r['role'] == 'auxiliary' and r['person']
                and r['proof'].get('reason') in ('distinct_visible_subject', 'cohort_motion')):
            reference[r['cue']].append(r)
    layouts = [g for g in reference.values() if 3 <= len(g) <= 12
               and len(g) == len(scene.by_cue[g[0]['cue']])
               and len({r['person'] for r in g}) == len(g)
               and all(r['proof'].get('mask_cohort', {}).get('subjects') == len(g) for r in g)]
    if not layouts or not queries or not queries[0]['selected']:
        return
    if any(r.get('face_person') or r.get('face_anchor')
           for r in queries):
        return
    cues = {r['cue'] for r in queries}
    if (len(cues) == 1 and all(r['status'] == 'provisional' and
            r['proof'].get('reason') == 'body_scene_core' for r in queries)):
        if not any(frames(scene, cues)):
            return
        plans = {}
        for layout in layouts:
            pairs = align(queries, layout, scene.settings, scene.score,
                          lambda a, b: scene.guard.allows(a, [b]) and scene.guard.allows(b, [a]))
            if pairs:
                plans[tuple(b['person'] for _, b, _ in pairs)] = pairs
        if len(plans) == 1:
            pairs = next(iter(plans.values()))
            yield ([(b['person'], [a]) for a, b, _ in pairs],
                   dict(witness_ids=[b['id'] for _, b, _ in pairs],
                        subjects=len(pairs), motion=max(p['motion'] for _, _, p in pairs)))
        return

    # A sparse return needs a second, simultaneous and independent match.
    # Each endpoint must beat the rivals in both frames. Abstain on any
    # disagreement between source views instead of voting by order.
    if any(r['person'] or r.get('_face_vector') is not None for r in queries):
        return
    for cue in sorted(cues):
        group = scene.by_cue[cue]
        if not 3 <= len(group) <= 12 or not distinct(group):
            continue
        deferred = not all(r['proof'].get('reason') == 'indistinguishable_bodies'
                           and r['status'] == 'withheld' for r in group)
        if deferred and not deferred_group(group, queries):
            continue
        proposals = {}
        for layout in layouts:
            if frame_distance(layout[0], group[0]) > 8:
                continue
            for source, query, proof in distinctive(scene, layout, group):
                key = source['person'], query['id']
                if key not in proposals or deferred and proof['score'] > proposals[key][2]['score']:
                    proposals[key] = (source, query, proof)
        if (len(proposals) < 2 or len({o for o, _ in proposals}) != len(proposals)
                or len({q for _, q in proposals}) != len(proposals)):
            continue
        if deferred and not verified_alternatives(scene, layouts, proposals):
            continue
        yield ([(a['person'], [b]) for a, b, _ in proposals.values()],
               dict(witness_ids=[a['id'] for a, _, _ in proposals.values()], subjects=len(proposals),
                    **({'deferred_competition': True} if deferred else {}),
                    minimum=min(p['score'] for _, _, p in proposals.values()),
                    margin=min(p['score'] - p['rival'] for _, _, p in proposals.values())))
