"""Resolve a change of view with two measured subjects, never a fixed cast size."""
from collections import Counter, defaultdict
import json

from .body_identity import independent, quality, turn_feature
from .foreground_identity import accept, evidence
from .contact_face_evidence import retained


def dominant(rows):
    """Consider only two dominant disjoint foregrounds. A tie is not a ranking."""
    if not 2 <= len(rows) <= 16:
        return
    def area(r):
        ref = json.loads(r.get('geometry') or '{}').get('pose_refinement') or {}
        return ref.get('mask_pixels') or 0
    a, b, *others = sorted(rows, key=area, reverse=True)
    if others and area(b) == area(others[0]):
        return
    return a, b


def leaders(scene, rows):
    pair = dominant(rows)
    if not pair:
        return
    a, b = pair
    for r in (a, b):
        mask = scene.mask(r)
        if not mask or not mask['frame'] or mask['head'] < 2:
            return
        w, h = mask['frame']
        if (mask['pixels'] < .05 * w * h or quality(r).get('mask_overlap_peak') != 0
                or scene.decisions[r['id']].get('view_exclusion')):
            return
    if not (scene.mask(a)['separated'] or scene.mask(b)['separated']):
        return
    return a, b


def local_peer(scene, row):
    """A second independent view must beat every alternative in both cues."""
    d = scene.decisions[row['id']]
    shot = scene.mask(row)['shot']
    if shot is None:
        return
    choices = []
    for offset in (-1, 1):
        peers = scene.by_cue.get(row['cue'] + offset, ())
        if len(peers) > 16:
            return
        for other in peers:
            p = scene.decisions[other['id']]
            if (not scene.eligible(other, allow_unbound=True) or scene.mask(other)['shot'] != shot
                    or not (p['person'] == d['person'] or
                            p['status'] == 'withheld' and p.get('reason') == 'body_anchor_keypoint_rules')
                    or scene.mask(other)['torso'] < 3 or not scene.guard.allows(other, [row])):
                continue
            value = scene.score(row, other)
            if (value >= scene.floor + scene.margin
                    and value - max(scene.rival(row, other), scene.rival(other, row)) >= scene.margin):
                choices.append((other, value))
    if len(choices) == 1:
        return choices[0]


def recurring_face(scene, left, right, owner):
    """Check for a third independent person across a truncated turn."""
    if left['cue'] != 0 or not 0 < right['seconds'] - left['seconds'] <= 6:
        return
    from .foreground_motion import frame_distance
    if frame_distance(left, right) > 16:
        return
    def faces(row):
        for other in scene.by_cue[row['cue']]:
            person = other.get('face_person')
            d = scene.decisions[other['id']]
            if (person and person != owner and person == d.get('person')
                    and d['status'] == 'accepted' and other.get('_face_vector') is not None
                    and retained(other, quality(other)).get('confirmed')):
                yield other
    for a in faces(left):
        for b in faces(right):
            if (a['face_person'] == b['face_person'] and len(independent([a, b], scene.settings)) == 2
                    and scene.scores.face_similarity(a['_face_vector'], b['_face_vector']) >= scene.guard.floor + .2
                    and scene.score(a, b) >= scene.floor + .15):
                return [a['id'], b['id']]


def turns(scene):
    """Resolve two strongly supported looks across a turn with a stable partner."""
    settings = scene.settings
    bonus = min(settings.get('scene_match_bonus') or 0., settings['match_threshold'] / 4)
    if (bonus <= 0 or not turn_feature(settings, 'turn_recovery')
            or settings['min_support'] > 4 or settings['contact_birth_support'] > 4
            or settings['contact_max_people'] < 2):
        return
    paired = defaultdict(list)
    for cue, rows in sorted(scene.by_cue.items()):
        if not any(scene.decisions[r['id']]['status'] == 'provisional' for r in rows):
            continue
        pair = leaders(scene, rows)
        if not pair:
            continue
        for row, partner in (pair, pair[::-1]):
            d, p = (scene.decisions[r['id']] for r in (row, partner))
            if (p['status'] == 'accepted' and p['person'] and d['status'] == 'provisional'
                    and p.get('reference_scope') != 'scene' and d['person'] and d['person'] != p['person']
                    and d.get('reason') in ('body_scene_core', 'contact_birth_pending')
                    and scene.eligible(row, allow_unbound=True)):
                paired[p['person']].append((row, partner))

    proposals = []
    for owner, sightings in paired.items():
        for (left, first), (right, second) in zip(sightings, sightings[1:]):
            if right['cue'] - left['cue'] > min(scene.window, settings.get('contact_max_hidden', 0) + 1):
                continue
            a, b = [scene.decisions[r['id']]['person'] for r in (left, right)]
            if (a == b or {a, b} & scene.protected or sorted([len(scene.groups[a]), len(scene.groups[b])]) != [1, 2]
                    or scene.mask(left)['shot'] == scene.mask(right)['shot']
                    or not any(r.get('face_person') for r in (first, second))
                    or len(independent([first, second], settings)) != 2):
                continue
            partner = scene.score(first, second)
            direct = scene.score(left, right)
            swap = [scene.score(left, second), scene.score(right, first)]
            if (partner < scene.floor + scene.margin or direct + bonus < settings['cohesion_threshold']
                    or direct <= max(swap) or partner + direct - sum(swap) < 2 * scene.margin):
                continue
            before, after = local_peer(scene, left), local_peer(scene, right)
            control = []
            if not after:
                continue
            if not before:
                if (settings['min_support'] > 3 or settings['contact_birth_support'] > 3
                        or len(scene.groups[a]) != 1 or after[1] < scene.floor + .15
                        or partner - max(scene.rival(first, second), scene.rival(second, first)) < 2 * scene.margin):
                    continue
                control = recurring_face(scene, left, right, owner)
                if not control:
                    continue
            members = ([before[0]] if before else []) + [left, right, after[0]]
            ids = {r['id'] for r in members}
            target = a if len(scene.groups[a]) > 1 else b
            if (len({r['cue'] for r in members}) != len(members) or len(independent(members, settings)) != len(members)
                    or not all(r['id'] in ids for k in (a, b) for r in scene.groups[k])
                    or any((r['cue'], k) in scene.reserved for k in (a, b) for r in members)
                    or any(not scene.guard.allows(r, [other for other in members if other is not r])
                           for r in members)):
                continue
            proof = dict(partner=owner, partner_score=partner, direct=direct, swap=swap,
                         local=([before[1]] if before else []) + [after[1]],
                         witness_ids=[first['id'], second['id'], *control])
            proposals.append((target, members, proof))
    # No order-dependent chaining through a shared sighting.
    used = Counter(r['id'] for _, members, _ in proposals for r in members)
    for target, members, proof in proposals:
        if all(used[r['id']] == 1 for r in members):
            for r in members:
                accept(scene.decisions[r['id']], target, 'mask_pair_turn', mask_turn=proof)


def edge_only(link):
    """The face may be ignored only for a tiny border touch outside all landmarks."""
    peers = link.get('peers', ())
    contacts = [p for p in peers if p.get('reason') == 'peer_mask_contact']
    return (link.get('reason') == 'peer_mask_contact' and len(contacts) == 1
            and not any(p.get('competing_head') for p in peers)
            and link.get('head_error', 1.) <= .15
            and contacts[0].get('face_edge_only') and contacts[0].get('landmark_contact') is False
            and contacts[0].get('pose_fraction') == 0 and contacts[0].get('face_fraction', 1.) < .01)


def complement(scene):
    """Use a repeated face AND body as a control for two unowned foregrounds.

    A cut need not preserve motion. Require the second subject to win both
    directions against every other observation, including the control.
    """
    settings = scene.settings
    bonus = min(settings.get('scene_match_bonus') or 0., settings['match_threshold'] / 4)
    if (bonus <= 0 or settings['contact_max_people'] < 2 or settings['contact_birth_support'] > 2
            or settings['min_support'] > 2 or not turn_feature(settings, 'turn_recovery')):
        return
    pending = defaultdict(list)
    for cue, rows in sorted(scene.by_cue.items()):
        if not any(scene.decisions[r['id']].get('reason') == 'contact_birth_pending' for r in rows):
            continue
        pair = dominant(rows)
        if not pair or any(not scene.unclaimed(r) or quality(r).get('mask_overlap_peak') != 0
                           for r in pair):
            continue
        owners = [scene.decisions[r['id']].get('person') for r in pair]
        if (not all(owners) or len(set(owners)) != 2 or set(owners) & scene.protected
                or any(scene.decisions[r['id']].get('status') != 'provisional'
                       or scene.decisions[r['id']].get('reason') != 'contact_birth_pending' for r in pair)):
            continue
        ranks = sorted((len(scene.groups[k]), k, r) for k, r in zip(owners, pair))
        (n, key, row), (m, owner, partner) = ranks
        if n != 1 or m != 2 or not retained(partner, quality(partner)).get('confirmed'):
            continue
        if partner.get('_face_vector') is None or not (
                scene.eligible(row, allow_unbound=True) or edge_only(retained(row, quality(row)))):
            continue
        masks = scene.mask(row), evidence(partner, paired_face=True)
        if any(not mask or mask['head'] < 4 or mask['torso'] < 4 or not mask['frame']
               or mask['pixels'] < .05 * mask['frame'][0] * mask['frame'][1] for mask in masks):
            continue
        pending[owner].append((key, row, partner))

    for owner, sightings in pending.items():
        if len(sightings) != 2:
            continue
        (target, left, first), (other, right, second) = sightings
        if (right['cue'] - left['cue'] > min(scene.window, settings['contact_max_hidden'] + 1)
                or any((r['cue'], k) in scene.reserved for r in (left, right) for k in (target, other, owner))
                or not any(scene.mask(r)['separated'] for r in (left, right))):
            continue
        pairs = [(left, right), (first, second)]
        proof = pair_evidence(scene, pairs, bonus)
        if not proof:
            continue
        for pair, key in zip(pairs, (target, owner)):
            for r in pair:
                accept(scene.decisions[r['id']], key, 'mask_pair_confirmed', mask_pair=proof)


def pair_evidence(scene, pairs, bonus):
    """Test both assignments and the swapped hypothesis in either context."""
    settings = scene.settings
    (left, right), (first, second) = pairs
    if any(len(independent([a, b], settings)) != 2 or not scene.guard.allows(a, [b])
           or not scene.guard.allows(b, [a]) for a, b in pairs):
        return
    face = scene.scores.face_similarity(first['_face_vector'], second['_face_vector'])
    if face < scene.guard.floor + scene.margin:
        return
    direct, control = [scene.score(a, b) for a, b in pairs]
    if (direct + bonus < settings['cohesion_threshold'] or control < scene.floor + scene.margin
            or (direct + control) / 2 < scene.floor + scene.margin):
        return
    margins = [score - max(scene.rival(a, b), scene.rival(b, a))
               for (a, b), score in zip(pairs, (direct, control))]
    if min(margins) < 2 * scene.margin:
        return
    proof = dict(face=face, control=control, direct=direct, margin=min(margins),
                 witness_ids=[left['id'], right['id'], first['id'], second['id']])
    return proof
