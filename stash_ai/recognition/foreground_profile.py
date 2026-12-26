"""One-way body attachments for a near-edge mouth landmark in profile."""
import json

from .body_identity import independent, quality
from .clustering import vector
from .contact_face_evidence import retained
from .foreground_identity import evidence
from .independent_evidence import unit
from .mask_usage import uses
from .pose_policy import anchor_sql


def profile(row):
    """Both eyes and the nose must be on the connected head/shoulder mask."""
    if (row['status'] != 'withheld' or row['proof'].get('reason') != 'body_anchor_keypoint_rules'
            or row.get('_face_vector') is None or row.get('face_person') or not row.get('linked_geometry')):
        return
    q = quality(row)
    link = retained(row, q)
    upper = link.get('upper_body') or {}
    path = upper.get('connected_path') or {}
    probes = upper.get('mask_probes') or {}
    checks = upper.get('checks') or {}
    review = q.get('contact_review') or {}
    stages = review.get('stages') or {}
    g = json.loads(row['geometry'])
    ref = g.get('pose_refinement') or {}
    if (q.get('collection_failures') or q.get('query_only') or not stages.get('validated')
            or not stages.get('final_mask') or not ref.get('mask_pixels') or (ref.get('mask_score') or 0.) < .75
            or link.get('reason') != 'face_landmarks_outside_mask' or link.get('competing_face')
            or link.get('head_error', 1.) > .1 or upper.get('disabled_mask_settings')
            or not uses(g, 'contact_confirmation') or not ref.get('mask_valid') or ref.get('mask_conflict')
            or ref.get('foreign_prompt_hits') or ref.get('bounds') != g.get('bounds')
            or upper.get('competing_face') or not (upper.get('mask') or {}).get('confirmed') or q.get('mask_overlap_peak')
            or any(checks.get(k) != 'confirmed' for k in ('head', 'shoulders', 'mask', 'faces'))
            or review.get('risk') == 'corroborated' or review.get('peer_head_hits')
            or (review.get('peers') or {}).get('max_peer_core_hits', 0)
            or set(review.get('signals', ())) - {'incomplete_close_view'}
            or any(p.get('competing_head') or p.get('landmark_contact') or p.get('head_points')
                   for p in upper.get('peers', ()))
            or path.get('reason') != 'landmark_far_from_mask_edge' or path.get('scope') != 'candidate_mask'
            or not probes.get('samples') or probes.get('hits') != probes['samples']):
        return
    inside = probes.get('inside') or []
    index = path.get('outside_landmark_index')
    if len(inside) != 5 or index not in (3, 4) or inside != [i != index for i in range(5)]:
        return
    width, height = json.loads(row['linked_geometry'])[2:4]
    distance = path.get('landmark_distance_pixels')
    if distance is not None and 0 < distance <= min(6., .025 * min(width, height)):
        return distance


def anchors(db, scans, config, seconds):
    """Use only temporally plausible faces. Never read a rejected body as a witness."""
    from .database import encoded
    cap = min(128, config.data['sapiensid']['global_matching']['max_references'])
    rows = db.execute("""SELECT f.id,f.scan,f.cue,f.seconds,f.geometry,f.quality,f.embedding,f.dimensions,m.person
        FROM observations f LEFT JOIN members m ON m.observation=f.id
        WHERE f.scan IN (SELECT value FROM json_each(?)) AND f.seconds BETWEEN ? AND ?
        AND f.rejected IS NULL AND f.embedding IS NOT NULL AND """
        + anchor_sql('f', config.data['clustering']) + ' LIMIT ?',
        (encoded([s['id'] for s in scans]), seconds - 10, seconds + 10, cap + 1)).fetchall()
    if len(rows) > cap:
        return {}
    return {r['id']: dict(r, _face_vector=vector(r), face_quality=r['quality'])
            for r in rows if not json.loads(r['quality']).get('query_only')}


def support(query, root, bank, settings, scores, guard, cfg):
    """The weak profile may query two compatible face views but never votes."""
    if (root['face'] not in bank or root['status'] not in ('accepted', 'provisional')
            or root['proof'].get('reason') not in ('measured_face_association', 'contact_birth_pending')
            or not root['person'] or not retained(root, quality(root)).get('confirmed')
            or not evidence(root, paired_face=True) or len(independent([query, root], settings)) != 2):
        return
    a = bank[root['face']]
    reset = (query['scan'] != a['scan'] and a.get('cue') == query.get('cue') == 0
             and a['seconds'] == query['seconds'] == 0)
    if a['person'] not in (None, root['person']) or not (reset or 0 < query['seconds'] - a['seconds'] <= 10):
        return
    match = cfg['recognition']
    floor = max(match['match_threshold'], cfg['clustering']['cohesion_threshold'])
    body = float(scores.compare_query(query, [root])[0])
    bonus = min(settings.get('scene_match_bonus') or 0., settings['match_threshold'] / 4)
    if body + bonus < max(settings['match_threshold'], settings['cohesion_threshold']):
        return
    face = scores.face_similarity
    view = query['_face_vector']
    first = face(view, a['_face_vector'])
    if first < floor:
        return
    for b in bank.values():
        if (b['id'] == a['id'] or (reset and (b['scan'] != query['scan'] or not b.get('cue')))
                or not 0 < b['seconds'] - query['seconds'] <= 10
                or b['person'] not in (None, root['person']) or b['person'] != a['person']
                or len({query['scan'], a['scan'], b['scan']}) > 2
                or len({unit(a), unit(b), unit(dict(query, quality=query['face_quality']))}) < 3):
            continue
        direct = face(a['_face_vector'], b['_face_vector'])
        second = face(view, b['_face_vector'])
        if (direct < max(floor, guard.floor + .03) or second < floor
                or (first + second) / 2 < max(guard.floor, floor + match['ambiguity_margin'])
                or not guard.allows(a, [b]) or not guard.allows(b, [a]) or not guard.allows(query, [a, b])):
            continue
        if any(face(view, r['_face_vector']) + match['ambiguity_margin'] >= min(first, second)
               for r in bank.values() if r['id'] not in (a['id'], b['id'], query['face'])
               and (not a['person'] or r['person'] != a['person'])):
            continue
        yield dict(face_scores=[first, second], control=direct, score=body,
                   witness_ids=[root['id']], face_witnesses=[a['id'], b['id']])


def proposals(db, scans, fragments, config, settings, scores, guard):
    from .foreground_fragments import pair, proposal
    from .foreground_identity import Scene
    cfg = config.data
    if (cfg['clustering']['auxiliary_min_support'] > 2 or cfg['recognition']['min_identity_support'] > 2
            or not settings.get('scene_match_bonus')):
        return
    for current in fragments:
        scan, rows, reservations = current
        if not scan['selected']:
            continue
        for query in rows:
            distance = profile(query)
            if distance is None:
                continue
            bank = anchors(db, scans, config, query['seconds'])
            if not bank:
                continue
            for other in fragments:
                for root in other[1]:
                    if not root['face'] or not root['person']:
                        continue
                    for proof in support(query, root, bank, settings, scores, guard, cfg):
                        if other is current:
                            scene = Scene(rows, {r['id']: r['proof'] for r in rows}, settings, scores,
                                          guard, dict(masked_face_claims=reservations))
                            group = [root, query]
                        else:
                            context = pair(current, other, settings, scores, guard)
                            if not context:
                                continue
                            scene, left, right = context
                            group = [r for r in left + right if r['id'] in {root['id'], query['id']}]
                        proof.update(mouth_distance=distance)
                        plan = proposal(db, scene, 'mask_profile_support', [(root['person'], group)], proof)
                        if plan:
                            yield plan
