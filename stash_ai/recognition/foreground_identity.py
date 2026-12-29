"""Scene-only decisions from retained silhouette and identity evidence."""
from collections import defaultdict
from itertools import combinations
import json

from .body_attempts import transition
from .mask_usage import uses


def evidence(row, *, paired_face=False):
    """A quality mask is useful evidence of ownership, never a second embedding."""
    fields = json.loads(row['quality']).get('quality', {})
    review = fields.get('contact_review') or {}
    stages = review.get('stages') or {}
    if (row.get('rejected') or fields.get('query_only') or fields.get('collection_failures')
            or not stages.get('validated') or not stages.get('final_mask')
            or review.get('risk') == 'corroborated' or review.get('peer_head_hits', 0) >= 2
            or (review.get('peers') or {}).get('max_peer_core_hits', 0) >= 2
            or set(review.get('signals', ())) & {'foreign_torso', 'extra_head', 'converging_tracks',
                                                  'multiple_face_regions', 'extra_proposal'}):
        return None
    pose = json.loads(row['geometry'])
    ref = pose.get('pose_refinement') or {}
    if (not uses(pose, 'contact_confirmation') or not ref.get('mask_valid') or ref.get('mask_conflict') or (
            ref.get('foreign_prompt_hits') and not (paired_face and ref['foreign_prompt_hits'] == 1
            and (ref.get('mask_score') or 0.) >= .9))
            or not ref.get('mask_pixels') or not pose.get('bounds')
            or ref.get('bounds') != pose['bounds']):
        return None
    support = set(ref.get('support_indices', ())) - set(review.get('peer_only_joints', ()))
    torso = support & {5, 6, 11, 12}
    if not torso & {5, 6} or len(torso) < 2:
        return None
    return dict(torso=len(torso), head=len(support & set(range(5))),
                pixels=ref['mask_pixels'], separated=bool(ref.get('separated')),
                frame=fields.get('frame_size'), shot=fields.get('view_shot'))


class Scene:
    """All comparisons use one immutable snapshot and the normal witness budget."""

    def __init__(self, rows, decisions, settings, scores, guard, record):
        self.settings = settings
        self.scores = scores
        self.guard = guard
        self.floor = max(settings['match_threshold'], settings['cohesion_threshold'])
        self.margin = max(.03, settings['ambiguity_margin'])
        self.window = settings.get('contact_max_cues', 12)
        self.by_cue = defaultdict(list)
        self.groups = defaultdict(list)
        self.decisions = decisions
        self.reserved = {(cue, owner) for cue, owner, _ in (record.get('masked_face_claims') or ())}
        self.protected = set(record.get("protected_turn_owners") or ())
        self.masks = {}
        for row in rows:
            self.by_cue[row['cue']].append(row)
            d = decisions[row['id']]
            if d.get('person'):
                self.groups[d['person']].append(row)

    def mask(self, row):
        oid = row['id']
        if oid not in self.masks:
            self.masks[oid] = evidence(row)
        return self.masks[oid]

    def score(self, left, right):
        return float(self.scores.compare_query(left, [right])[0])

    def rival(self, query, target):
        return max((self.score(query, other) for other in self.by_cue[target['cue']]
                    if other['id'] != target['id']), default=-1.)

    def unclaimed(self, row):
        d = self.decisions[row['id']]
        return (not d.get('view_exclusion') and not d.get('query_only_reason')
                and not d.get('contact_correction') and not d.get('contested_by')
                and not row.get('face_person'))

    def eligible(self, row, *, allow_unbound=False):
        if row.get('_face_vector') is not None:
            from .contact_face_evidence import ownership_conflict
            link = json.loads(row['quality']).get('quality', {}).get('contact_face_evidence')
            if not allow_unbound or (link and ownership_conflict(link)):
                return False
        return self.unclaimed(row) and self.mask(row) is not None


def accept(decision, owner, reason, **proof):
    """Keep the original outcome and never give a recovered view a global vote."""
    change(decision, owner, reason, status='accepted', reference_scope='scene', **proof)


def change(decision, owner, reason, *, status, **proof):
    transition(decision, status=status, person=owner, role='auxiliary', reason=reason, **proof)
    if 'track_blocker' in decision:
        decision['previous_attempts'][-1]['track_blocker'] = decision.pop('track_blocker')
    decision.pop('retry_when', None)


def confirm(scene):
    """Require a complete clique, an uncrowded observation and reciprocal margins."""
    from .body_identity import independent, quality
    from .contact_anchors import crowded_link
    settings = scene.settings
    required_clean = max(1, settings.get('contact_birth_support', 2) - 1)
    required = max(3, settings['min_support'], required_clean + 2)
    for owner, group in scene.groups.items():
        if not required <= len(group) <= min(12, scene.window):
            continue
        proofs = [scene.decisions[r['id']] for r in group]
        if not all(d.get('reason') == 'contact_birth_pending' and d['status'] == 'provisional'
                   for d in proofs):
            continue
        cues = {r['cue'] for r in group}
        if (len(cues) != len(group) or max(cues) - min(cues) >= scene.window
                or any((cue, owner) in scene.reserved for cue in cues)
                or any(len(scene.by_cue[cue]) > 16 for cue in cues)
                or len(independent(group, settings)) != len(group)
                or not all(scene.eligible(r) and scene.mask(r)['head'] >= 2 for r in group)):
            continue
        clean = sum(not crowded_link(quality(r), r) for r in group)
        if clean < required_clean:
            continue
        weakest, margin = 1., 2.
        for left, right in combinations(group, 2):
            value = scene.score(left, right)
            weakest = min(weakest, value)
            if value < scene.floor + scene.margin:
                break
            margin = min(margin, value - max(scene.rival(left, right), scene.rival(right, left)))
            if margin < scene.margin:
                break
        else:
            proof = dict(minimum=weakest, margin=margin, clean=clean,
                         witness_ids=sorted(r['id'] for r in group))
            for d in proofs:
                accept(d, owner, 'mask_group_confirmed', mask_group=proof)


def active(settings):
    return (settings.get('defer_contact_births') and settings.get('tracklet_matching')
            and settings.get('body_first_matching') and settings.get('scene_bonus_mode') == 'evidence')


def reconcile(rows, decisions, settings, scores, guard, record, *, roots=None):
    if not active(settings):
        return
    from .foreground_occupancy import veto_splits, withhold
    scene = Scene(rows, decisions, settings, scores, guard, record)
    withhold(scene, record.get('unsupported_heads', {}))
    veto_splits(scene, record.get("split_masks", {}))
    from .foreground_cohort import resolve
    if resolve(scene, record):
        return
    confirm(scene)
    bridge(scene)
    continuity(scene)
    from .foreground_pairs import complement, turns
    turns(scene)
    complement(scene)
    from .foreground_crossing import separate
    separate(scene, record.get("face_regions", {}))
    suppress_partial(scene)
    from .foreground_contact import recover
    recover(scene, roots or {})
    from .foreground_occluded import companion, occluded
    occluded(scene, record)
    companion(scene, record)
    from .foreground_assignment import assignment
    assignment(scene)
    torso_support(scene)
    from .foreground_pair_pixels import confirm as confirm_pixels
    confirm_pixels(scene, record.get("pair_pixels"))
    from .foreground_torso_pixels import confirm as confirm_torsos
    confirm_torsos(scene, record.get("torso_pixels"))
    from .foreground_pending import defer, contest
    defer(scene)
    from .foreground_returns import nominate
    nominate(scene)
    from .foreground_pair_evidence import confirm as confirm_pair
    confirm_pair(scene)
    from .foreground_rear import confirm as confirm_rear
    confirm_rear(scene)
    from .foreground_cut_contact import confirm_separated
    confirm_separated(scene, record.get('separated_peers'))
    from .foreground_positions import occupants, veto
    veto(scene)
    occupants(scene, record)
    contest(scene)
    from .foreground_torso_pixels import confirm_partial
    confirm_partial(scene, record)
    from .foreground_shoulder import confirm as shoulder
    shoulder(scene, record.get("shoulder_pixels"))
    from .foreground_small_profile import confirm as profile
    profile(scene, record.get('profile_pixels'))
    from .foreground_contact_profile import confirm as side_views
    side_views(scene, record)
    from .foreground_counterpart import confirm as counterpart
    counterpart(scene, record.get('counterpart_pixels'))
    from .foreground_second_head import withdraw
    withdraw(scene, record.get('second_heads'))


def bridge(scene):
    """Repair one weak core inside independently confirmed foreground sightings.

    Only the original two endpoints get to vote. An attachment cannot be
    chained into a second attachment or replace an existing accepted owner.
    """
    from .body_identity import independent

    settings = scene.settings
    bonus = min(settings.get('scene_match_bonus') or 0., settings['match_threshold'] / 4)
    gap = min(3, settings.get('contact_max_hidden', 0) + 1)
    if bonus <= 0 or gap < 1:
        return
    spans = defaultdict(list)
    for owner, group in scene.groups.items():
        if not all(scene.decisions[r['id']].get('reason') == 'mask_group_confirmed' for r in group):
            continue
        ordered = sorted(group, key=lambda r: r['cue'])
        for left, right in zip(ordered, ordered[1:]):
            if 1 < right['cue'] - left['cue'] <= 2 * gap:
                for cue in range(left['cue'] + 1, right['cue']):
                    if max(cue - left['cue'], right['cue'] - cue) <= gap:
                        spans[cue].append((owner, left, right))
    for cue, candidates in spans.items():
        if len(candidates) != 1 or len(scene.by_cue[cue]) > 16:
            continue
        owner, left, right = candidates[0]
        if (cue, owner) in scene.reserved:
            continue
        for row in scene.by_cue[cue]:
            d = scene.decisions[row['id']]
            if (d.get('reason') != 'body_scene_core' or d.get('status') != 'provisional'
                    or d.get('independent_support') != 1 or len(scene.groups[d['person']]) != 1
                    or not scene.eligible(row, allow_unbound=True) or scene.mask(row)['torso'] < 3
                    or scene.mask(row)['head'] < 2 or not left['seconds'] < row['seconds'] < right['seconds']
                    or len(independent([left, row, right], settings)) != 3):
                continue
            endpoints = [left, right]
            masks = [scene.mask(r) for r in [left, row, right]]
            sizes = [m['pixels'] for m in masks]
            if (not masks[0]['frame'] or any(m['frame'] != masks[0]['frame'] for m in masks)
                    or max(sizes) > 2 * min(sizes) or not scene.guard.allows(row, endpoints, owner)):
                continue
            scores = [scene.score(row, r) for r in endpoints]
            if (min(scores) + bonus < settings['cohesion_threshold']
                    or sum(scores) / 2 + bonus < settings['match_threshold']):
                continue
            margins = [value - max(scene.rival(row, r), scene.rival(r, row))
                       for r, value in zip(endpoints, scores)]
            if min(margins) < scene.margin:
                continue
            accept(d, owner, 'mask_bracket_attachment', mask_bracket=dict(
                witness_ids=[r['id'] for r in endpoints], scores=scores, bonus=bonus, margin=min(margins)))
            break


def continuity(scene):
    """Verify an existing small-core claim using a separated, adjacent silhouette.

    The neighbour must itself clear both original anchor floors. It can only
    corroborate continuity, never replace either of the two frozen references.
    """
    from .body_identity import independent
    settings = scene.settings
    proposals = defaultdict(list)
    for cue, rows in scene.by_cue.items():
        for row in rows:
            d = scene.decisions[row['id']]
            if d.get('reason') != 'small_core_pending' or d.get('status') == 'accepted':
                continue
            owner = d.get('candidate_owner')
            check = d.get('small_core') or {}
            scores = check.get('scores', ())
            if (not owner or not check.get('continuous') or check.get('face_conflict', True)
                    or len(scores) != 2 or min(scores) < settings['cohesion_threshold']
                    or sum(scores) / 2 < scene.floor + scene.margin
                    or not d.get('two_anchor_review', {}).get('independent')
                    or not scene.eligible(row) or (cue, owner) in scene.reserved
                    or any(scene.decisions[r['id']].get('person') == owner for r in rows)):
                continue
            shot = scene.mask(row)['shot']
            if shot is None or len(rows) > 16:
                continue
            prior = next((p for p in reversed(d.get('previous_attempts', ()))
                          if p.get('reason') == 'body_core_attachment' and p.get('person') == owner), {})
            witnesses = set(prior.get('witness_ids', ()))
            group = scene.groups.get(owner, ())
            bank = [r for r in group if r['id'] in witnesses
                    and scene.decisions[r['id']].get('status') == 'accepted'
                    and scene.decisions[r['id']].get('role') == 'anchor']
            if len(bank) != 2 or not scene.guard.allows(row, bank, owner):
                continue
            for other in group:
                peer = scene.decisions[other['id']]
                if (abs(cue - other['cue']) != 1 or len(scene.by_cue[other['cue']]) > 16
                        or peer.get('reason') != 'body_core_attachment' or peer['status'] != 'accepted'
                        or set(peer.get('witness_ids', ())) != witnesses or not scene.eligible(other)):
                    continue
                mask = scene.mask(other)
                if (mask['shot'] != shot or not mask['separated'] or mask['torso'] < 3
                        or len(independent([row, other, *bank], settings)) != 4
                        or min(scene.score(other, ref) for ref in bank) < scene.floor):
                    continue
                link = scene.score(row, other)
                margin = link - max(scene.rival(row, other), scene.rival(other, row))
                if link >= scene.floor + scene.margin and margin >= scene.margin:
                    proposals[cue, owner].append((d, dict(adjacent=other['id'], score=link,
                        margin=margin, witness_ids=sorted(witnesses))))
                    break
    for (_, owner), choices in proposals.items():
        if len(choices) == 1:
            decision, proof = choices[0]
            accept(decision, owner, 'mask_core_continuity', mask_continuity=proof)


def suppress_partial(scene):
    """Do not publish an isolated close-up as a separate performer.

    Apply last so stronger independent evidence or a confirmed face can
    still disambiguate a crop. Keep the original scan for future rebuilds.
    """
    from .body_identity import quality

    for owner, group in scene.groups.items():
        if len(group) != 1 or owner in scene.protected:
            continue
        row, = group
        d = scene.decisions[row['id']]
        if (d.get('status') != 'provisional' or d.get('person') != owner
                or d.get('reason') not in ('body_scene_core', 'contact_birth_pending')
                or not scene.unclaimed(row) or row.get('_face_vector') is not None):
            continue
        q = quality(row)
        review = q.get('contact_review') or {}
        if 'incomplete_close_view' not in review.get('signals', ()):
            continue
        g = json.loads(row['geometry'])
        ref = g.get('pose_refinement') or {}
        if (not uses(g, 'contact_confirmation') or not ref.get('mask_valid')
                or ref.get('bounds') != g.get('bounds') or 'support_indices' not in ref):
            continue
        supported = set(ref['support_indices']) - set(review.get('peer_only_joints', ()))
        torso = sorted(supported & {5, 6, 11, 12})
        if len(torso) >= 3:
            continue
        change(d, None, 'incomplete_mask_singleton', status='withheld',
               partial_mask=dict(torso=torso, supported_head=len(supported & set(range(5)))))


def torso_support(scene):
    """Confirm a unique body singleton with an independent, separated torso."""
    from .body_identity import independent, quality

    cfg = scene.settings
    if cfg['min_support'] > 2 or cfg['contact_birth_support'] > 2 or scene.window < 2:
        return
    gap = max(.15, 2 * scene.margin)
    for owner, group in scene.groups.items():
        if len(group) != 1 or owner in scene.protected:
            continue
        root, = group
        d = scene.decisions[root['id']]
        if (d.get('reason') != 'body_scene_core' or d.get('status') != 'provisional'
                or d.get('role') != 'anchor' or d.get('independent_support') != 1
                or not scene.eligible(root) or scene.mask(root)['torso'] < 3 or not scene.mask(root)['head']
                or not scene.mask(root)['frame'] or (root['cue'], owner) in scene.reserved):
            continue
        cue = root['cue']
        neighbourhood = [scene.by_cue.get(i, ()) for i in range(cue-2, cue+3)]
        if any(len(part) > 16 for part in neighbourhood):
            continue
        for other in [*neighbourhood[1], *neighbourhood[3]]:
            p = scene.decisions[other['id']]
            if (p.get('reason') != 'body_anchor_keypoint_rules' or p['status'] != 'withheld'
                    or p.get('person') or not scene.eligible(other) or scene.mask(other)['torso'] < 3
                    or not scene.mask(other)['separated'] or scene.mask(other)['frame'] != scene.mask(root)['frame']
                    or not 0 < abs(root['seconds'] - other['seconds']) <= 3
                    or (other['cue'], owner) in scene.reserved
                    or any(scene.decisions[r['id']].get('person') == owner for r in scene.by_cue[other['cue']])):
                continue
            pair = root, other
            if (any(quality(r).get('source_gap') or (quality(r).get('contact_review') or {}).get('signals')
                    or (quality(r).get('mask_overlap_peak') or 0.) > 0 for r in pair)
                    or len(independent(pair, cfg)) != 2):
                continue
            sizes = [scene.mask(r)['pixels'] for r in pair]
            if max(sizes) > 1.6 * min(sizes):
                continue
            direct = scene.score(root, other)
            if direct < scene.floor + max(.2, 2 * scene.margin):
                continue
            rival = max((scene.score(query, r) for part in neighbourhood for r in part
                         if r is not root and r is not other for query in pair), default=-1.)
            if direct - rival >= gap:
                proof = dict(score=direct, margin=direct-rival, witness_ids=[r['id'] for r in pair])
                for r in pair:
                    accept(scene.decisions[r['id']], owner, 'mask_torso_support', mask_torso=proof)
                break
