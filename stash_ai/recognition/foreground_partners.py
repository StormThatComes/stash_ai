"""Cross-scan pair assignments with separate controls for each change of view."""
from itertools import combinations

from .body_identity import independent, quality, turn_feature
from .contact_face_evidence import retained
from .foreground_fragments import target
from .foreground_identity import evidence
from .foreground_motion import frame_distance
from .foreground_pairs import dominant, edge_only, pair_evidence


def face_pairs(scene, sightings, bonus):
    """Use a recurring face and body to verify a second, separately visible person."""
    for (a, x), (b, y) in combinations(sightings, 2):
        if (a['scan'] == b['scan'] or any(r['proof'].get('reason') not in (
                'contact_birth_pending', 'mask_global_confirmation') for r in (a, b, x, y))
                or not all(r.get('_face_vector') is not None and
                           retained(r, quality(r)).get('confirmed') for r in (x, y))
                or not all(scene.eligible(r, allow_unbound=True) or
                           edge_only(retained(r, quality(r))) for r in (a, b))):
            continue
        masks = [scene.mask(a), scene.mask(b), evidence(x, paired_face=True), evidence(y, paired_face=True)]
        if (any(not m or m['head'] < 4 or m['torso'] < 4 or not m['frame']
                or m['pixels'] < .05 * m['frame'][0] * m['frame'][1] for m in masks)
                or not any(m['separated'] for m in masks[:2])):
            continue
        pairs = [(a, b), (x, y)]
        proof = pair_evidence(scene, pairs, bonus)
        if proof and proof['face'] >= scene.guard.floor + .1:
            yield 'mask_partner_return', [(target(pair), pair) for pair in pairs], proof


def adjacent(scene, row, cue):
    """Find a single corroborating view, with a large reciprocal margin."""
    choices = []
    for other in scene.by_cue.get(cue, ()):
        if (not scene.eligible(other, allow_unbound=True) or scene.mask(other)['torso'] < 3
                or other['proof'].get('reason') not in ('body_anchor_keypoint_rules', 'mask_torso_support',
                                                      'contact_birth_pending', 'unresolved_mask_singleton')
                or not 0 < abs(row['seconds'] - other['seconds']) <= 3
                or frame_distance(row, other) > 12 or not scene.guard.allows(row, [other])):
            continue
        value = scene.score(row, other)
        if (value >= scene.floor + max(.15, 2 * scene.margin)
                and value - max(scene.rival(row, other), scene.rival(other, row)) >= 2 * scene.margin):
            choices.append((other, value))
    if len(choices) == 1:
        return choices[0]


def turns(scene, sightings, bonus):
    """A turn needs two matched local looks and a separate, recurring partner."""
    for (a, x), (b, y) in combinations(sightings, 2):
        if (b['cue'] - a['cue'] < 2 or b['cue'] - a['cue'] > scene.settings['contact_max_hidden'] + 1
                or not 0 < b['seconds'] - a['seconds'] <= 6 or frame_distance(a, b) > 16
                or not any(r.get('_face_vector') is not None and retained(r, quality(r)).get('confirmed')
                           for r in (x, y))
                or not all(scene.eligible(r, allow_unbound=True) for r in (a, b))
                or any(r['proof'].get('reason') not in ('contact_birth_pending', 'unresolved_mask_singleton',
                        'body_scene_core', 'mask_torso_support', 'mask_pair_turn') for r in (a, b))):
            continue
        masks = [scene.mask(r) for r in (a, b, x, y)]
        if (any(not m or not m['frame'] or m['head'] < 2 or
                m['pixels'] < .05 * m['frame'][0] * m['frame'][1] for m in masks)
                or not all(scene.mask(r)['separated'] or scene.mask(p)['separated']
                           for r, p in ((a, x), (b, y)))):
            continue
        partner = scene.score(x, y)
        direct = scene.score(a, b)
        swap = [scene.score(a, y), scene.score(b, x)]
        if (direct + bonus < scene.settings['cohesion_threshold'] or direct <= max(swap)
                or partner < scene.floor + 2 * scene.margin
                or partner - max(scene.rival(x, y), scene.rival(y, x)) < 2 * scene.margin
                or partner + direct - sum(swap) < 2 * scene.margin):
            continue
        earlier, later = adjacent(scene, a, a['cue'] - 1), adjacent(scene, b, b['cue'] - 1)
        if not earlier or not later:
            continue
        actors = [earlier[0], a, later[0], b]
        if (len({r['scan'] for r in actors}) != 2 or len(independent(actors, scene.settings)) != 4
                or len(independent([x, y], scene.settings)) != 2
                or not all(scene.guard.allows(r, [v for v in group if v is not r])
                           for group in (actors, [x, y]) for r in group)):
            continue
        proof = dict(direct=direct, control=partner, swap=swap, local=[earlier[1], later[1]],
                     witness_ids=[r['id'] for r in actors + [x, y]])
        groups = [(target(actors), actors)]
        if (not y['selected'] and y.get('face_person') and y['face_person'] != y['person']
                and y['status'] == 'provisional' and not x['person']):
            # The frozen partner is a visual control only. Never transfer its
            # disputed identity to the selected, unowned observation.
            proof['control_only'] = True
        else:
            groups.append((target([x, y]), [x, y]))
        yield 'mask_partner_turn', groups, proof


def partners(scene):
    cfg = scene.settings
    bonus = min(cfg.get('scene_match_bonus') or 0., scene.floor / 4)
    if not bonus or not turn_feature(cfg, 'turn_recovery') or cfg['contact_max_people'] < 2:
        return
    sightings = []
    for cue, group in sorted(scene.by_cue.items()):
        pair = dominant(group)
        if pair and all(quality(r).get('mask_overlap_peak') == 0 for r in pair):
            sightings.extend((pair, pair[::-1]))
    yield from face_pairs(scene, sightings, bonus)
    yield from turns(scene, sightings, bonus)
