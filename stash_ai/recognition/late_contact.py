"""Re-evaluate late face links on retained observations, without mutating raw evidence."""
from collections import defaultdict
import json
import zlib

from .contact_face_evidence import measure
from .database import encoded
from .models import checked_detection
from .retained_body_masks import mask_pixels
from .mask_usage import uses


def _inputs(db, scan, contract, cue):
    # Rejected/maskless poses are still competitors. Never limit this to bank candidates.
    ids, people, masks = [], [], {}
    for oid, geometry, payload in db.execute(
            'SELECT b.id,b.geometry,m.mask FROM body_observations b '
            'LEFT JOIN body_quality_masks m ON m.observation=b.id '
            'WHERE b.scan=? AND b.contract=? AND b.cue=? ORDER BY b.id', (scan, contract, cue)):
        pose = json.loads(geometry)
        if not isinstance(pose, dict) or len(pose.get('bounds', ())) != 4:
            raise ValueError('missing retained bounds')
        ids.append(oid)
        people.append(pose)
        masks[id(pose)] = None
        details = pose.get('pose_refinement', {})
        if (payload and uses(pose, 'contact_confirmation') and not details.get('mask_conflict')
                and details.get('bounds') == pose['bounds'] and details.get('mask_valid', True)):
            x, y, right, bottom = pose['bounds']
            bits = mask_pixels(payload, right-x, bottom-y)
            area = int(bits.sum())
            if area:
                masks[id(pose)] = bits, area
    faces = {oid:checked_detection(json.loads(value)) for oid, value in db.execute(
        'SELECT id,geometry FROM observations WHERE scan=? AND cue=? ORDER BY id', (scan, cue))}
    return ids, people, masks, faces


def refresh(db, rows, limit):
    pending = defaultdict(list)
    for row in rows:
        if not row.get('face_person') or not row.get('face') or row.get('face_rejected'):
            continue
        face_raw = row.get('face_quality') or '{}'
        if 'contact_head_source' not in face_raw and 'rotated_head_source' not in face_raw:
            continue
        meta = json.loads(row['quality'])
        q = meta.get('quality', {})
        if q.get('query_only') or q.get('detected_people', 1) < 2:
            continue
        face_meta = json.loads(face_raw)
        source = next((name for name in ('contact_head_source','rotated_head_source')
                       if face_meta.get(name) == row['id']), None)
        proof = q.get('contact_face_evidence')
        # Don't reinterpret an existing historical measurement on an unrelated policy change.
        if not source or (isinstance(proof, dict) and proof.get('face') == row['face']):
            continue
        pending[row['scan'],row['contract'],row['cue']].append((row, meta, source))

    for address, items in pending.items():
        try:
            ids, people, masks, faces = _inputs(db, *address)
        except (ValueError, TypeError, zlib.error):
            ids = []
        for row, meta, source in items:
            q = meta['quality']
            q.pop('contact_face_evidence', None)
            q['contact_link_source'] = source
            if len(ids) != q['detected_people'] or row['id'] not in ids or row['face'] not in faces:
                q['contact_evidence_gap'] = 'incomplete_cue'
            else:
                pose = people[ids.index(row['id'])]
                proof = measure(faces[row['face']], pose, people, face_id=row['face'],
                                faces=list(faces.values()), mask_cache=masks, head_error=limit)
                for stage in (proof, proof.get('upper_body', {})):
                    for peer in stage.get('peers', ()):
                        peer['observation'] = ids[peer['person_index']]
                proof.update(link_source=source, measurement_stage='retained_cue')
                q['contact_face_evidence'] = proof
            row['quality'] = encoded(meta)


def arbitrate(rows, decisions, checks, roots, graph, starts, frozen, settings):
    """Only veto an inferred rival. Neither a missing measurement nor a vote grants a link."""
    from .body_identity import independent
    from .fragment_claim_review import _withdraw
    from .sparse_claims import defended
    if frozen is None:
        return
    claims = defaultdict(list)
    for row in rows:
        check = checks.get(row['id'], {})
        local = check.get('same_frame', {})
        if (decisions[row['id']]['reason'] == 'unconfirmed_contact_face'
                and row.get('face_person') and not row.get('face_rejected')
                and local.get('full_body_reason') not in ('mask_conflict','head_landmark_mismatch',
                     'head_torso_mismatch','competing_pose_head','competing_face_claim')
                and (local.get('measurement_stage') == 'retained_cue'
                or local.get('reason') == 'same_frame_evidence_unavailable')
                and check.get('temporal', {}).get('reason') != 'temporal_identity_conflict'
                and not any(stage.get('competing_face') or any(p.get('competing_head') for p in stage.get('peers', ()))
                            for stage in (local, local.get('upper_body', {})))):
            claims[row['cue'], roots[row['face_person']]].append(row)
    if not claims:
        return
    protected = set(defended(graph, decisions, settings, set(starts)))
    for row in rows:
        key = row['id']
        d = decisions[key]
        owner = d.get('person')
        candidates = claims.get((row['cue'], owner), ())
        if (len(candidates) != 1 or key in protected or row.get('face_person')
                or d.get('status') != 'accepted' or d.get('role') != 'auxiliary'
                or d['reason'] not in ('fragment_body_attachment', 'frozen_face_body_bank',
                                       'scene_body_attachment', 'body_core_attachment')):
            continue
        linked = candidates[0]
        # Compare both bodies with exactly the same owner references even without audit vectors.
        comparisons, rivals, modes = [], [], []
        for mode in frozen.modes.get(owner, ()):
            refs = [r for r in mode if r['cue'] != row['cue']]
            if not refs:
                continue
            modes.append(refs)
            # A stronger mode of the incumbent can veto a change, even with one witness.
            rivals.append(frozen.scores.compare([row], refs)[0])
            if len(independent(refs, settings)) >= settings['attach_min_support']:
                comparisons.append(frozen.scores.compare([linked], refs))
        if not comparisons:
            continue
        left, floor = max(comparisons)
        right = max(rivals)
        from .contact_inputs import compare
        check = checks[linked['id']]
        check.update(linked_score=left, inferred_score=right, compared_body=key,
                     input_comparison=compare(linked,row,modes,settings.get('mixed_mask_score_penalty',0.)))
        if (left >= settings['match_threshold'] and floor >= settings['cohesion_threshold']
                and left > right + settings['ambiguity_margin']):
            _withdraw(d, 'stronger_linked_body')
            d['contested_by'] = linked['id']
            check['competing_body'] = key
