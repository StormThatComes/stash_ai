"""Contradictions between simultaneous anonymous bodies in permissive policies."""
from collections import defaultdict
from functools import lru_cache

from .body_identity import independent
from .body_numeric import body_similarity
from .foreground_identity import active, evidence
from .unopposed_claims import WEAK_COSINE


def permissive(settings):
    # The low-cosine diagnostic band is already used by the face/body bank.
    return (active(settings)
            and max(settings['match_threshold'], settings['cohesion_threshold']) < WEAK_COSINE)


def competition(rows, settings, scores):
    """Veto a seed edge only when the opposite pairing repeats in a third cue."""
    if not permissive(settings) or len(rows) < 6:
        return None
    by_cue = defaultdict(list)
    by_id = {}
    # Bound this additional comparison pass. All rows still enter the normal solver.
    if len(rows) > settings.get('contact_max_cues', 12):
        return None
    for row in rows:
        if not row.get('face_person') and row.get('_face_vector') is None and evidence(row):
            by_id[row['id']] = row
            by_cue[row['cue']].append(row['id'])
    if sum(len(ids) >= 2 for ids in by_cue.values()) < 3:
        return None
    # Same strict appearance standard as the masked torso pair check.
    gap = max(.2, 2 * settings['ambiguity_margin'])

    @lru_cache(maxsize=1024)
    def score(a, b):
        return body_similarity(scores, by_id[a], by_id[b])

    def witness(ids, own, rivals):
        found = False
        for oid in ids:
            direct = min(score(oid, ref) for ref in own)
            if (direct >= .7 and direct >= max(score(oid, ref) for ref in rivals) + gap
                    and len(independent([by_id[x] for x in (*own, oid)], settings)) == 3):
                if found:
                    return False
                found = True
        return found

    @lru_cache(maxsize=1024)
    def contradicted(left, right):
        i, j = by_id[left]['cue'], by_id[right]['cue']
        for a in by_cue[i]:
            if a == left:
                continue
            for b in by_cue[j]:
                if b == right:
                    continue
                direct = min(score(left, b), score(right, a))
                cross = max(score(left, right), score(a, b), score(left, a), score(right, b))
                if direct < max(.7, cross + gap):
                    continue
                for cue, peers in by_cue.items():
                    if (cue not in (i, j) and len(peers) >= 2
                            and witness(peers, (left, b), (a, right))
                            and witness(peers, (a, right), (left, b))):
                        return True
        return False

    def allows(row, group):
        return row['id'] not in by_id or not any(
            ref['id'] in by_id and contradicted(row['id'], ref['id']) for ref in group)
    return allows


def protect_occupied(proposals, by_cue, lookup, decisions, settings):
    """A weak roster claim must not evict an existing, strongly supported body."""
    if not permissive(settings):
        return
    gap = max(.2, 2 * settings['ambiguity_margin'])
    for oid, (mean, owner, *_) in list(proposals.items()):
        row = lookup[oid]
        if row.get('_face_vector') is not None:
            continue
        for peer in by_cue[row['cue']]:
            d = decisions[peer['id']]
            if (d.get('person') == owner and d.get('status') == 'accepted'
                    and d.get('reason') == 'body_core_attachment'
                    and d.get('reference_count', 0) >= 2
                    and d.get('minimum', -1.) >= max(.7, mean + gap)):
                proposals.pop(oid)
                break


def shared_core(group, decisions, lookup, settings, scores):
    """Keep an accepted scene query only if it beats a weak claim on every common anchor."""
    import json
    import math
    from .rf_instances import iou

    if len(group) != 2 or not permissive(settings):
        return
    by_reason = {decisions[row['id']]['reason']: row for row in group}
    query = by_reason.get('scene_body_attachment')
    peer = by_reason.get('body_core_attachment')
    if not query or not peer:
        return
    a, b = decisions[query['id']], decisions[peer['id']]
    gap = max(.2, 2 * settings['ambiguity_margin'])
    if (any(d.get('status') != 'accepted' or d.get('role') != 'auxiliary' for d in (a, b))
            or not a.get('score', -1.) >= max(.7, a.get('runner', 1.) + gap)
            or not b.get('minimum', 1.) < WEAK_COSINE):
        return
    ids = b.get('witness_ids') or ()
    subset = set(a.get('witness_ids') or ())
    if (not 3 <= len(ids) <= 8 or b.get('reference_count') != len(ids)
            or len(subset) < 2 or not subset.issubset(ids)):
        return
    refs = [lookup.get(k) for k in ids]
    if any(not r or r['scan'] != query['scan'] or r['cue'] == query['cue']
           or decisions[k].get('reason') != 'body_scene_core'
           or decisions[k].get('role') != 'anchor' or decisions[k].get('status') != 'accepted'
           or decisions[k].get('person') != a['person'] for k, r in zip(ids, refs)):
        return
    if any(r.get('_vector') is None or r.get('_face_vector') is not None
           or r.get('face_person') or not evidence(r) for r in [*group, *refs]):
        return
    if (iou(*(json.loads(r['geometry'])['bounds'] for r in group))
            or any(len(independent([r, *refs], settings)) != len(refs) + 1 for r in group)):
        return
    direct = [body_similarity(scores, query, ref) for ref in refs]
    rival = [body_similarity(scores, peer, ref) for ref in refs]
    if (not all(math.isfinite(x) for x in direct + rival)
            or min(direct) < max(.7, max(rival) + gap)):
        return
    return query['id'], dict(minimum=min(direct), maximum_rival=max(rival),
                             required_margin=gap, witness_ids=list(ids))


def torso_pairs(rows, remaining, settings, scores):
    """Keep a unique separated query available for the existing torso check.

    This is only a veto. The unassigned pair must independently pass the
    normal singleton, ownership and competing-evidence checks to get an ID.
    """
    from .body_identity import anchor, quality

    if (not active(settings) or settings['cohesion_threshold'] >= WEAK_COSINE
            or not settings.get('scene_match_bonus') or max(settings['min_support'],
            settings['contact_birth_support']) > 2 or not 3 <= len(rows) <= settings['contact_max_cues']):
        return {}
    masks = {}
    for r in remaining:
        if (r.get('face_person') or r.get('_face_vector') is not None
                or (r.get('face') and not r.get('face_rejected'))):
            continue
        m = evidence(r)
        if not m or not m['frame'] or m['torso'] < 3:
            continue
        q = quality(r)
        if (q.get('source_gap') is False and not (q.get('contact_review') or {}).get('signals')
                and (q.get('mask_overlap_peak') == 0 or (q.get('mask_overlap_peak') is None
                    and m['separated'] and sum(p['cue'] == r['cue'] for p in rows) == 1))):
            masks[r['id']] = m
    roots, queries = [], []
    for r in remaining:
        if m := masks.get(r['id']):
            if m['head'] and anchor(r, settings):
                roots.append(r)
            elif not m['head'] and m['separated'] and not anchor(r, settings):
                queries.append(r)
    floor = max(.5, max(settings['match_threshold'], settings['cohesion_threshold'])
                + max(.2, 2 * settings['ambiguity_margin']))
    pairs = {}
    if permissive(settings):
        # A separated headless query needs at least one convincing witness.
        # A tiny cosine floor with a lone, unrelated bank is not evidence.
        for b in queries:
            if not any(a['cue'] != b['cue'] and anchor(a, settings)
                       and body_similarity(scores, a, b) >= .5 for a in remaining):
                pairs[b['id']] = None
    for a in roots:
        for b in queries:
            x,y = masks[a['id']], masks[b['id']]
            if (a['scan'] != b['scan'] or abs(a['cue'] - b['cue']) != 1
                    or not 0 < abs(a['seconds'] - b['seconds']) <= 3 or x['frame'] != y['frame']
                    or max(x['pixels'],y['pixels']) > 1.6*min(x['pixels'],y['pixels'])
                    or len(independent([a,b], settings)) != 2):
                continue
            direct = body_similarity(scores, a,b)
            if not direct >= floor:
                continue
            rival = max(body_similarity(scores,ref,peer) for ref in (a,b) for peer in rows
                        if peer['id'] not in (a['id'],b['id']))
            if direct-rival >= max(.15, 2 * settings['ambiguity_margin']) and rival < .5:
                pairs[a['id']] = b['id']
                pairs[b['id']] = a['id']
    return pairs
