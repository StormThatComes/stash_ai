"""Cross-scene queries for independently supported but unowned masks."""
from itertools import combinations

from .body_identity import independent, quality
from .contact_face_evidence import retained
from .foreground_identity import evidence


def nominate(scene):
    """Delay acceptance. Expose bounded, complete query groups to global vetoes."""
    for owner, original in scene.groups.items():
        if owner in scene.protected or len(original) > 4:
            continue
        rows = [r for r in original if scene.decisions[r['id']].get('person') == owner]
        if not rows or any(len(scene.by_cue[r['cue']]) > 16 or (r['cue'], owner) in scene.reserved
                           for r in rows):
            continue
        if not all(scene.decisions[r['id']].get('status') == 'provisional'
                   and scene.decisions[r['id']].get('role') == 'auxiliary'
                   and scene.decisions[r['id']].get('reason') in ('contact_birth_pending', 'anonymous_body_track')
                   and not scene.decisions[r['id']].get('reference_scope') and scene.unclaimed(r)
                   for r in rows):
            continue
        if len(independent(rows, scene.settings)) != len(rows):
            continue
        for row in rows:
            q = quality(row)
            face = row.get('_face_vector') is not None
            if face and not retained(row, q).get('confirmed'):
                break
            mask = evidence(row, paired_face=face)
            if (not mask or (q.get('mask_overlap_peak') or 0.) > 0
                    or mask['head'] < 2 and mask['torso'] < 4
                    or len(rows) == 1 and (mask['torso'] < 3 or mask['head'] < 3)):
                break
        else:
            for a, b in combinations(rows, 2):
                score = scene.score(a, b)
                if (score < scene.floor + scene.margin
                        or score - max(scene.rival(a, b), scene.rival(b, a)) < scene.margin):
                    break
            else:
                for r in rows:
                    scene.decisions[r['id']]['foreground_query'] = True


def blocker(first, second, config, mean, minimum, face_min):
    """Require two independent modalities or a complete, multi-view body match."""
    if not first.get('foreground_query') and not second.get('foreground_query'):
        return
    if mean is None:
        return  # The compact planner checks metadata before reading vectors.
    data = config.data['sapiensid']
    local = data['identities']
    gap = max(.03, local['ambiguity_margin'])
    if face_min is not None:
        if (face_min < data['matching']['face_floor'] + .1 or mean < local['match_threshold'] + 2 * gap
                or minimum < local['cohesion_threshold'] + gap):
            return 'foreground_dual_support'
    else:
        support = min(first['support'], second['support'])
        # A cropped torso can match another person's clothes particularly
        # well. Do not convert a singleton and such a query into a permanent
        # alias. A separate bounded mask pass can still verify the context.
        if support == 1 and any('incomplete_close_view' in
                (quality(row).get('contact_review') or {}).get('signals', ())
                for bank in (first, second) if bank.get('foreground_query')
                for row in bank.get('witnesses', ())):
            return 'foreground_incomplete_singleton'
        if (first['support'] + second['support'] < max(3, local['contact_birth_support'])
                or mean < local['match_threshold'] + (.15 if support == 1 else .09)
                or minimum < local['cohesion_threshold'] + (.15 if support == 1 else gap)):
            return 'foreground_cross_support'
    # Only materialize the smaller scan set, and only for a plausible pair.
    a, b = sorted((first['cues'], second['cues']), key=len)
    if not {s for s, _ in a}.isdisjoint(s for s, _ in b):
        return 'foreground_same_scan'


def record_confirmation(db, target):
    """Explain a terminal alias without promoting a query to a future anchor."""
    import json
    from .database import encoded
    from .foreground_identity import change
    entries = db.execute("SELECT observation,proof FROM body_members WHERE person=? "
                         "AND status='provisional' AND role='auxiliary' "
                         "AND json_extract(proof,'$.foreground_query')=1", (target,)).fetchall()
    for oid, raw in entries:
        d = json.loads(raw)
        change(d, target, 'mask_global_confirmation', status='accepted')
        db.execute("UPDATE body_members SET proof=? WHERE observation=?", (encoded(d), oid))
