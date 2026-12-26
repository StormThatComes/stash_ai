"""Scene-only decisions from retained silhouette and identity evidence."""
from collections import defaultdict
from itertools import combinations
import json

from .body_attempts import transition


def evidence(row):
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
    if (not ref.get('mask_valid') or ref.get('mask_conflict') or ref.get('foreign_prompt_hits')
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

    def eligible(self, row):
        d = self.decisions[row['id']]
        return (not d.get('view_exclusion') and not d.get('query_only_reason')
                and not d.get('contact_correction') and not d.get('contested_by')
                and not row.get('face_person') and row.get('_face_vector') is None
                and self.mask(row) is not None)


def accept(decision, owner, reason, **proof):
    """Keep the original outcome and never give a recovered view a global vote."""
    transition(decision, status='accepted', person=owner, role='auxiliary', reason=reason,
               reference_scope='scene', **proof)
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


def reconcile(rows, decisions, settings, scores, guard, record):
    if (not settings.get('defer_contact_births') or not settings.get('tracklet_matching')
            or not settings.get('body_first_matching') or settings.get('scene_bonus_mode') != 'evidence'):
        return
    scene = Scene(rows, decisions, settings, scores, guard, record)
    confirm(scene)
