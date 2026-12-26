"""Recover a repeatedly occluded participant beside a corroborated face track."""
from itertools import combinations
import json
import uuid

from .body_identity import independent, quality
from .body_origins import physical_key
from .contact_face_evidence import retained
from .foreground_identity import accept
from .mask_usage import uses


def usable(row):
    q = quality(row)
    pose = json.loads(row['geometry'])
    ref = pose.get('pose_refinement') or {}
    review = q.get('contact_review') or {}
    stages = review.get('stages') or {}
    frame = q.get('frame_size')
    return (frame and not row.get('rejected') and not q.get('query_only') and not q.get('collection_failures')
            and uses(pose, 'contact_confirmation') and ref.get('mask_valid') and not ref.get('mask_conflict')
            and ref.get('bounds') == pose.get('bounds') and (ref.get('mask_score') or 0.) >= .85
            and (ref.get('mask_pixels') or 0) >= .08 * frame[0] * frame[1]
            and q.get('mask_overlap_peak') == 0 and not q.get('source_gap')
            and (ref.get('foreign_prompt_hits') or 0) <= 1
            and stages.get('validated') and stages.get('final_mask') and not review.get('signals')
            and not review.get('peer_head_hits') and not (review.get('peers') or {}).get('max_peer_core_hits', 0))


def measured(row):
    if row.get('_face_vector') is None or not usable(row):
        return False
    link = retained(row, quality(row))
    if (link.get('competing_face') or link.get('head_error', 1.) > .15
            or set(link.get('head_points', ())) != {0, 1, 2}):
        return False
    if link.get('confirmed'):
        return True
    peers = list(link.get('peers', ())) + list((link.get('upper_body') or {}).get('peers', ()))
    contacts = [p for p in peers if p.get('reason') == 'peer_mask_contact']
    return (link.get('reason') == 'peer_mask_contact' and len(contacts) == 1
            and not any(p.get('competing_head') or p.get('landmark_contact') for p in peers)
            and contacts[0].get('landmark_contact') is False and contacts[0].get('face_fraction', 1.) <= .15
            and contacts[0].get('pose_fraction', 1.) <= .30)


def prove(scene, group, *, faces):
    if len(independent(group, scene.settings)) != len(group):
        return
    subject = []
    for a, b in combinations(group, 2):
        score = scene.score(a, b)
        if (score < scene.floor + 3 * scene.margin
                or score - max(scene.rival(a, b), scene.rival(b, a)) < 2 * scene.margin):
            return
        if faces and scene.scores.face_similarity(a['_face_vector'], b['_face_vector']) < scene.guard.floor + .15:
            return
        subject.append(score)
    return min(subject)


def occluded(scene, record):
    """Two strong masks per person plus a third, independent corroborating cue."""
    cfg = scene.settings
    if (cfg['min_support'] > 2 or cfg['contact_birth_support'] > 2 or scene.window < 3
            or cfg['contact_max_people'] < 2 or not all(k in record for k in ('scope', 'namespace', 'scene', 'input_sha'))):
        return
    for owner, group in scene.groups.items():
        if len(group) != 2 or owner in scene.protected:
            continue
        if not all(scene.decisions[r['id']].get('reason') == 'contact_birth_pending'
                   and scene.decisions[r['id']]['status'] == 'provisional'
                   and scene.unclaimed(r) and measured(r) for r in group):
            continue
        first, last = sorted(group, key=lambda r: r['cue'])
        if last['cue'] - first['cue'] != 1 or not any(retained(r, quality(r)).get('confirmed') for r in group):
            continue
        shot = quality(first).get('view_shot')
        if shot is None or not quality(last).get('transition_verified'):
            continue
        paths = []
        for cue in [first['cue'] - 1, last['cue'] + 1]:
            cues = (first['cue'], last['cue'], cue)
            if any(not 2 <= len(scene.by_cue.get(i, ())) <= 16 for i in cues):
                continue
            def pending(r):
                d = scene.decisions[r['id']]
                return (d.get('reason') == 'body_anchor_keypoint_rules' and d['status'] == 'withheld'
                        and not d.get('person') and scene.unclaimed(r) and quality(r).get('view_shot') == shot)
            extra = [r for r in scene.by_cue[cue] if pending(r) and measured(r)]
            if len(extra) != 1:
                continue
            controls = [first, last, extra[0]]
            others = [[r for r in scene.by_cue[i] if pending(r) and r.get('_face_vector') is None
                       and usable(r)] for i in cues]
            if any(len(part) != 1 for part in others):
                continue
            path = [part[0] for part in others]
            if not all(scene.mask(r) and scene.mask(r)['torso'] >= 3 for r in path[:2]):
                continue
            if (any(quality(r).get('view_shot') != shot or quality(r).get('frame_size') !=
                    quality(first).get('frame_size') or (r['cue'] > min(cues) and
                    not quality(r).get('transition_verified')) for r in controls + path)
                    or max(r['seconds'] for r in path) - min(r['seconds'] for r in path) > 5
                    or any((i, owner) in scene.reserved for i in cues)):
                continue
            one = prove(scene, controls, faces=True)
            two = prove(scene, path, faces=False)
            if one is None or two is None or min(scene.score(first, last), scene.score(*path[:2])) < scene.floor + .2:
                continue
            paths.append((path, controls, dict(minimum=two, partner_minimum=one,
                         witness_ids=[r['id'] for r in controls + path])))
        if len(paths) != 1:
            continue
        path, controls, proof = paths[0]
        key = str(uuid.uuid5(uuid.NAMESPACE_URL, 'masked-track:' + physical_key(record, path[0])))
        if key in scene.groups or key in scene.protected or any((r['cue'], key) in scene.reserved for r in path):
            continue
        for r in controls[:2]:
            accept(scene.decisions[r['id']], owner, 'mask_repeated_pair', mask_repetition=proof)
        for r in path[:2]:
            accept(scene.decisions[r['id']], key, 'mask_occluded_torso', mask_repetition=proof)
