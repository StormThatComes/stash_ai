"""Use independent strict face owners to settle limited peer-mask contact."""
from collections import defaultdict
from itertools import combinations
import json

from .body_identity import independent, quality
from .contact_face_evidence import retained
from .foreground_identity import accept
from .mask_usage import uses


def corroborated(scene, row, *, peer_owners=None):
    """Only unambiguous measured facial landmarks may overrule a halo overlap."""
    if not row.get('face_anchor') or row.get('_face_vector') is None or not row.get('face_person'):
        return
    q = quality(row)
    link = retained(row, q)
    upper = link.get('upper_body') or {}
    checks = upper.get('checks') or {}
    peers = upper.get('peers') or []
    if (link.get('reason') != 'peer_mask_contact' or link.get('competing_face')
            or upper.get('competing_face') or upper.get('disabled_mask_settings')
            or any(checks.get(key) != 'confirmed' for key in ('faces', 'head', 'shoulders', 'face_landmark_mask'))
            or upper.get('face_landmark_mask_support') != 1. or len(peers) != 1
            or set(link.get('head_points', ())) != {0, 1, 2} or link.get('head_error', 1.) > .1):
        return
    peer = peers[0]
    if (peer.get('reason') != 'peer_mask_contact' or peer.get('competing_head') is not False
            or peer.get('landmark_contact') is not False or peer.get('head_points')
            or peer.get('face_fraction', 1.) > .15 or peer.get('pose_fraction', 1.) > .35):
        return
    g = json.loads(row['geometry'])
    ref = g.get('pose_refinement') or {}
    review = q.get('contact_review') or {}
    stages = review.get('stages') or {}
    support = set(ref.get('support_indices', ())) - set(review.get('peer_only_joints', ()))
    if (not uses(g, 'contact_confirmation') or not ref.get('mask_valid') or ref.get('mask_conflict')
            or ref.get('bounds') != g.get('bounds') or (ref.get('mask_score') or 0.) < .75
            or ref.get('foreign_prompt_hits') or not {0, 1, 2} <= support or not support & {5, 6}
            or q.get('mask_overlap_peak') != 0 or q.get('collection_failures') or q.get('query_only')
            or not stages.get('validated') or not stages.get('final_mask') or review.get('peer_head_hits')
            or (review.get('peers') or {}).get('max_peer_core_hits', 0) or review.get('risk') == 'corroborated'):
        return
    oid = peer.get('observation')
    if not any(r['id'] == oid for r in scene.by_cue[row['cue']]):
        return
    if peer_owners is not None:
        # A proposed continuation may establish physical occupancy only.
        # Do not let a bracketed query or a prior recovery act as a peer.
        return peer_owners.get(oid)
    partner = scene.decisions.get(oid, {})
    if (partner.get('status') == 'accepted' and partner.get('person') != row['face_person']
            and partner.get('reference_scope') != 'scene'):
        return partner.get('person')


def consensus(scene, roots, *, peer_owners=None):
    groups = defaultdict(list)
    for cue, rows in scene.by_cue.items():
        if not 2 <= len(rows) <= scene.settings['contact_max_people']:
            continue
        for row in rows:
            d = scene.decisions[row['id']]
            if (d.get('reason') != 'unconfirmed_contact_face' or d.get('status') != 'withheld'
                    or d.get('view_exclusion') or d.get('query_only_reason')
                    or d.get('contact_correction') or d.get('contested_by')):
                continue
            partner = corroborated(scene, row, peer_owners=peer_owners)
            if not partner:
                continue
            owner = roots.get(row['face_person'], row['face_person'])
            if owner == partner:
                continue
            if ((cue, owner) in scene.reserved or any(other is not row and
                    (roots.get(other.get('face_person'), other.get('face_person')) == owner or scene.decisions[other['id']].get('person') == owner)
                    for other in rows)):
                continue
            groups[owner, partner].append(row)

    for (owner, partner), rows in groups.items():
        if (not max(2, scene.settings['contact_birth_support']) <= len(rows) <= min(12, scene.window)
                or max(r['cue'] for r in rows) - min(r['cue'] for r in rows) >= scene.window
                or len(independent(rows, scene.settings)) != len(rows)
                or len({r.get('face') for r in rows}) != len(rows)):
            continue
        minimum = min(scene.scores.face_similarity(a['_face_vector'], b['_face_vector'])
                      for a, b in combinations(rows, 2))
        if minimum < scene.guard.floor + max(.1, scene.margin):
            continue
        proof = dict(partner=partner, minimum=minimum, witness_ids=sorted(r['id'] for r in rows))
        yield owner, rows, proof


def recover(scene, roots):
    for owner, rows, proof in consensus(scene, roots):
        for row in rows:
            accept(scene.decisions[row['id']], owner, 'mask_face_consensus', mask_faces=proof)
