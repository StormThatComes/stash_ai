"""Two independent masked sightings without exposing a new global reference."""
import json

from .body_identity import independent, quality
from .contact_face_evidence import retained
from .foreground_identity import accept


def observed(scene, row, dual):
    q = quality(row)
    mask = scene.mask(row)
    review = q.get('contact_review') or {}
    if (not mask or not mask['frame'] or mask['head'] < 3 or mask['torso'] < 3
            or not scene.eligible(row, allow_unbound=True) or q.get('source_gap')
            or review.get('signals') or review.get('peer_only_joints') or review.get('peer_head_hits')
            or (review.get('peers') or {}).get('max_peer_core_hits')
            or (json.loads(row['geometry'])['pose_refinement'].get('mask_score') or 0.) < .85):
        return False
    # Without a pixel comparison, require disjoint boxes. Two independently
    # linked faces can additionally tolerate the small background-box allowance.
    box, peak = q.get('box_overlap'), q.get('mask_overlap_peak')
    allowance = .1 if dual else 0.
    if (box is None or q.get('overlap') is None or not 0 <= q['overlap'] <= allowance
            or (q.get('unverified_box_peak') or 0.) > allowance
            or (peak is None and not 0 <= box <= allowance) or peak not in (0., None)):
        return False
    if dual:
        link = retained(row, q)
        return bool(link.get('confirmed') and link.get('reason') == 'same_frame_head_torso')
    return not row.get('face') or bool(row.get('face_rejected'))


def proof(scene, a, b, *, controlled=False):
    cfg = scene.settings
    if (max(cfg['min_support'], cfg['contact_birth_support']) > 2 or not cfg.get('scene_match_bonus')
            or scene.window < 2 or len(independent([a, b], cfg)) != 2):
        return
    dual = all(r.get('_face_vector') is not None for r in (a, b))
    if not dual and ((not controlled and a['scan'] != b['scan']) or not 0 < b['seconds'] - a['seconds'] <= 3
                     or any(r.get('_face_vector') is not None for r in (a, b))):
        return
    reasons = ('contact_birth_pending','body_scene_core') if controlled else ('contact_birth_pending',)
    for r in (a, b):
        d = scene.decisions[r['id']]
        if (d.get('reason') not in reasons or d.get('status') != 'provisional'
                or not d.get('person') or d['person'] in scene.protected or d.get('reference_scope')
                or len(scene.by_cue[r['cue']]) > 16 or (r['cue'], d['person']) in scene.reserved
                or not observed(scene, r, dual)):
            return
    masks = [scene.mask(r) for r in (a, b)]
    areas = [m['pixels'] for m in masks]
    if (masks[0]['frame'] != masks[1]['frame'] or max(areas) > 1.6 * min(areas)
            or not any(m['separated'] for m in masks)):
        return
    score = scene.score(a, b)
    gap = score - max(scene.rival(a, b), scene.rival(b, a))
    if score < scene.floor + max(.1, 2 * scene.margin) or gap < max(.1, 2 * scene.margin):
        return
    result = dict(dual=dual, score=score, margin=gap, witness_ids=[a['id'], b['id']])
    if dual:
        if not scene.guard.allows(a, [b]) or not scene.guard.allows(b, [a]):
            return
        face = float(scene.scores.face_similarity(a['_face_vector'], b['_face_vector']))
        if face < scene.guard.floor + .1:
            return
        result.update(face_score=face)
    return result


def confirm(scene):
    for owner, rows in scene.groups.items():
        if len(rows) != 2 or any(scene.decisions[r['id']].get('person') != owner for r in rows):
            continue
        a, b = sorted(rows, key=lambda r: r['cue'])
        if b['cue'] != a['cue'] + 1:
            continue
        if result := proof(scene, a, b):
            pair = [scene.decisions[r['id']] for r in (a, b)]
            if all(d.get('foreground_query') for d in pair) and not a.get('face') and not b.get('face'):
                result['prior_query'] = True
            for d in pair:
                d.pop('foreground_query', None)
                accept(d, owner, 'mask_pair_evidence', mask_pair=result)


def pending(decisions):
    """Offer the original, independently nominated queries before the local fallback."""
    result = {}
    for oid, d in decisions.items():
        proof = d.get('mask_pair') or {}
        ids = proof.get('witness_ids', ())
        if (not proof.get('prior_query') or len(ids) != 2 or ids[0] != oid or ids[1] == oid
                or ids[1] not in decisions or not d.get('person')):
            continue
        rows = [decisions[k] for k in ids]
        staged = {}
        for key, row in zip(ids, rows):
            history = row.get('previous_attempts') or []
            if (row.get('mask_pair') != proof or row.get('person') != d['person']
                    or row.get('status') != 'accepted' or row.get('role') != 'auxiliary'
                    or row.get('reference_scope') != 'scene' or row.get('reason') != 'mask_pair_evidence'
                    or not history or history[-1].get('reason') != 'contact_birth_pending'
                    or history[-1].get('role') != 'auxiliary'
                    or history[-1].get('person') != d['person'] or history[-1].get('status') != 'provisional'):
                break
            original = dict(row, foreground_query=True)
            for field in ('mask_pair', 'reference_scope', 'previous_attempts'):
                original.pop(field)
            original.update(history[-1])
            if len(history) > 1:
                original['previous_attempts'] = history[:-1]
            staged[key] = original
        else:
            result.update(staged)
    return result


def finish(db, decisions):
    """Do not overwrite a successful global decision or restore only half a pair."""
    from .database import encoded
    candidates = pending(decisions)
    for oid in candidates:
        ids = decisions[oid]['mask_pair']['witness_ids']
        if oid != ids[0]:
            continue
        if all(db.execute("SELECT 1 FROM body_members WHERE observation=? AND person=? "
                          "AND status='provisional' AND proof=?",
                          (key, candidates[key]['person'], encoded(candidates[key]))).fetchone() for key in ids):
            db.executemany("UPDATE body_members SET status='accepted',proof=? WHERE observation=?",
                           [(encoded(decisions[k]), k) for k in ids])


def companions(db, rows, config, limits):
    """Nominate a frozen companion for replay, never a new reference or a merge."""
    from collections import defaultdict
    from .body_identity import Scores
    from .foreground_scenes import writable
    from .foreground_returns import blocker
    if not any((r['proof'].get('mask_pair') or {}).get('prior_query') for r in rows):
        return
    owners = defaultdict(list)
    for r in rows:
        if r['person']:
            owners[r['person']].append(r)
    pairs, singles = [], []
    for owner, group in owners.items():
        first = group[0]
        if (len(group) > 2 or any(r['face'] or r['role'] != 'auxiliary' or r['proof'].get('global_merge')
                                 or r['proof'].get('person') != owner
                                 or r['scan'] != first['scan'] for r in group)):
            continue
        if len(group) == 2:
            if (not all(r['status'] == 'accepted' for r in group)
                    or not pending({r['id']: r['proof'] for r in group})):
                continue
            target = pairs
        else:
            if (first['status'] != 'provisional' or not first['proof'].get('foreground_query')
                    or first['proof'].get('reference_scope') or first['proof'].get('reason') != 'contact_birth_pending'):
                continue
            target = singles
        if (writable(db, owner, first['scan']) and
                db.execute("SELECT COUNT(*) FROM body_members WHERE person=?", (owner,)).fetchone()[0] == len(group)):
            target.append(group)
    if not pairs or not singles:
        return
    scores = Scores(config)
    def bank(group):
        return dict(foreground_query=True, cues={(r['scan'], r['cue']) for r in group},
                    witnesses=group, support=len(group))
    for pair in pairs:
        for single in singles:
            r = single[0]
            if r['selected'] == pair[0]['selected']:
                continue
            mean, minimum = scores.compare_query(r, pair)
            if (mean >= limits['match_threshold'] and minimum >= limits['cohesion_threshold']
                    and not blocker(bank(single), bank(pair), config, mean, minimum, None)):
                yield pair[0]['scan'] if r['selected'] else r['scan']
