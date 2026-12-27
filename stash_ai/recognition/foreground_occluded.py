"""Recover a repeatedly occluded participant beside a corroborated face track."""
from itertools import combinations
import json
import uuid

from .body_identity import independent, quality
from .body_origins import physical_key
from .contact_face_evidence import ownership_conflict, retained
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


def _continuous(rows):
    from .foreground_clock import separate
    from .foreground_motion import frame_distance
    ordered = sorted(rows, key=lambda r:r['cue'])
    for a,b in zip(ordered, ordered[1:]):
        if a['scan'] == b['scan']:
            if not quality(b).get('transition_verified'):
                return False
        elif (separate(a,b) or not 0 < b['seconds'] - a['seconds'] <= 3
              or frame_distance(a,b) > 8):
            return False
    return True


def _paths(scene, pairs):
    cfg = scene.settings
    if (cfg['min_support'] > 2 or cfg['contact_birth_support'] > 2 or scene.window < 3
            or cfg['contact_max_people'] < 2):
        return
    for owner, group in pairs:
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
        if shot is None:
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
                    quality(first).get('frame_size') for r in controls + path)
                    or not _continuous(controls) or not _continuous(path)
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
        yield owner, path, controls, proof


def occluded(scene, record):
    """Two strong masks per person plus a third, independent corroborating cue."""
    if not all(k in record for k in ('scope', 'namespace', 'scene', 'input_sha')):
        return
    for owner, path, controls, proof in _paths(scene, scene.groups.items()):
        key = str(uuid.uuid5(uuid.NAMESPACE_URL, 'masked-track:' + physical_key(record, path[0])))
        if key in scene.groups or key in scene.protected or any((r['cue'], key) in scene.reserved for r in path):
            continue
        for r in controls[:2]:
            accept(scene.decisions[r['id']], owner, 'mask_repeated_pair', mask_repetition=proof)
        for r in path[:2]:
            accept(scene.decisions[r['id']], key, 'mask_occluded_torso', mask_repetition=proof)


def companion(scene, record):
    """Two returning head views can corroborate an independent three-torso track."""
    if not all(k in record for k in ('scope', 'namespace', 'scene', 'input_sha')):
        return
    for owner, group, path, members, proof in _companions(scene, scene.groups.items()):
        key = str(uuid.uuid5(uuid.NAMESPACE_URL, 'masked-track:' + physical_key(record, path[1])))
        if key in scene.groups or key in scene.protected or any((r['cue'], key) in scene.reserved for r in path):
            continue
        for r in group:
            accept(scene.decisions[r['id']], owner, 'mask_companion_endpoints', mask_companion=proof)
        for r in members:
            accept(scene.decisions[r['id']], key, 'mask_companion_torso', mask_companion=proof)


def _companions(scene, pairs):
    cfg = scene.settings
    if cfg['min_support'] > 2 or cfg['contact_birth_support'] > 2 or cfg['contact_max_people'] < 2:
        return
    for owner, group in pairs:
        if len(group) != 2 or owner in scene.protected:
            continue
        a, b = sorted(group, key=lambda r: r['cue'])
        if (not 2 <= b['cue'] - a['cue'] <= min(4, scene.window - 1, cfg['contact_max_hidden'] + 1)
                or not 0 < b['seconds'] - a['seconds'] <= 5 or len(independent(group, cfg)) != 2
                or not quality(a).get('frame_size') or quality(a)['frame_size'] != quality(b).get('frame_size')
                or any(quality(r).get('source_gap') or scene.decisions[r['id']].get('reason') != 'contact_birth_pending'
                       or scene.decisions[r['id']]['status'] != 'provisional'
                       or not scene.unclaimed(r) or not scene.mask(r) or scene.mask(r)['head'] < 3
                       or (r['cue'], owner) in scene.reserved or len(scene.by_cue[r['cue']]) != 2 for r in group)):
            continue
        if any(quality(r).get('mask_overlap_peak') != 0
               or (quality(r).get('contact_review') or {}).get('unresolved_peer_overlap')
               for end in (a, b) for r in scene.by_cue[end['cue']]):
            continue
        # A contact border can be ignored for a body comparison only. Face
        # landmarks and competing heads remain absolute blockers.
        def allowed(row):
            proof = quality(row).get('contact_face_evidence') or {}
            if not ownership_conflict(proof) and scene.eligible(row, allow_unbound=True):
                return True
            link = retained(row, quality(row))
            peers = list(link.get('peers', ())) + list((link.get('upper_body') or {}).get('peers', ()))
            touched = [p for p in peers if p.get('reason') == 'peer_mask_contact']
            return (link.get('reason') == 'peer_mask_contact' and len(touched) == 1
                    and not any(p.get('competing_head') or p.get('landmark_contact') for p in peers)
                    and not link.get('competing_face') and touched[0].get('competing_head') is False
                    and touched[0].get('mask_available') and set(link.get('head_points', ())) == {0, 1, 2}
                    and link.get('head_error') is not None and link['head_error'] <= .1
                    and touched[0].get('landmark_contact') is False
                    and touched[0].get('face_fraction', 1.) < .2 and touched[0].get('pose_fraction', 1.) < .2)
        if not (allowed(a) and allowed(b) and scene.guard.allows(a, [b]) and scene.guard.allows(b, [a])):
            continue
        left, right = [next(p for p in scene.by_cue[r['cue']] if p is not r) for r in (a, b)]

        def partial(row):
            d = scene.decisions[row['id']]
            return (d.get('reason') == 'body_anchor_keypoint_rules' and d['status'] == 'withheld'
                    and not d.get('person') and row.get('_face_vector') is None and scene.unclaimed(row)
                    and not quality(row).get('source_gap')
                    and quality(row).get('frame_size') == quality(a)['frame_size'])

        def clean(row):
            return (partial(row) and scene.mask(row) and scene.mask(row)['torso'] >= 3
                    and not quality(row).get('mask_overlap_peak')
                    and not (quality(row).get('contact_review') or {}).get('unresolved_peer_overlap'))

        if not partial(left) or not partial(right) or not (clean(left) or clean(right)):
            continue
        if not all(clean(r) or limited_contact(r) for r in (left, right)):
            continue
        direct = scene.score(a, b)
        if (direct < scene.floor + 2 * scene.margin
                or direct - max(scene.rival(a, b), scene.rival(b, a)) < .15):
            continue
        choices = []
        for cue in range(a['cue'] + 1, b['cue']):
            visible = scene.by_cue.get(cue, ())
            if len(visible) > 16:
                continue
            for row in visible:
                if not a['seconds'] < row['seconds'] < b['seconds'] or not clean(row) or scene.mask(row)['torso'] != 4:
                    continue
                path = [left, row, right]
                low = prove(scene, path, faces=False)
                if low is not None and low >= scene.floor + .12:
                    choices.append((path, low))
        if len(choices) != 1:
            continue
        path, low = choices[0]
        proof = dict(minimum=low, score=direct, witness_ids=[r['id'] for r in [a, b, *path]])
        yield owner, [a, b], path, [r for r in path if clean(r)], proof


def _split_companions(scene):
    """Propose two singletons only on an ordered clock, never by elimination."""
    from .foreground_clock import separate
    from .foreground_motion import frame_distance
    if not 3 <= len(scene.by_cue) <= 8:
        return
    singletons = [g[0] for p, g in scene.groups.items() if p not in scene.protected and len(g) == 1
                  and g[0]['selected'] and g[0]['proof'].get('reason') == 'contact_birth_pending']
    def pairs():
        for a, b in combinations(sorted(singletons, key=lambda x: x['cue']), 2):
            if (a['scan'] != b['scan'] and not separate(a, b) and frame_distance(a, b) <= 16
                    and a['person'] and b['person']):
                yield a['person'], [a, b]
    for owner, group, path, members, proof in _companions(scene, pairs()):
        rows = group + path
        scans = {r['scan'] for r in rows}
        if (len(scans) not in (2, 3) or not all(r['selected'] for r in rows)
                or len(members) < 2 or any(separate(x, y) for x, y in combinations(rows, 2))
                or any(x['seconds'] != y['seconds'] for x, y in zip(group, path[::2]))):
            continue
        yield owner, group, path, members, dict(proof, scans=len(scans))


def limited_contact(row):
    """A partial silhouette may corroborate motion but cannot become a member."""
    q = quality(row)
    pose = json.loads(row['geometry'])
    ref = pose.get('pose_refinement') or {}
    review = q.get('contact_review') or {}
    stages = review.get('stages') or {}
    ids = set(ref.get('support_indices', ())) - set(review.get('peer_only_joints', ()))
    return (uses(pose, 'contact_confirmation') and not row.get('rejected') and not q.get('query_only')
            and not q.get('collection_failures') and ref.get('mask_valid') and not ref.get('mask_conflict')
            and pose.get('bounds') and ref.get('mask_pixels')
            and ref.get('bounds') == pose.get('bounds') and (ref.get('mask_score') or 0.) >= .85
            and ref.get('foreign_prompt_hits') == 1 and len(ids & {5, 6, 11, 12}) >= 3
            and stages.get('validated') and stages.get('final_mask') and q.get('mask_overlap_peak') == 0
            and not review.get('unresolved_peer_overlap') and not review.get('peer_head_hits')
            and (review.get('peers') or {}).get('complete') == 1
            and (review.get('peers') or {}).get('max_peer_core_hits', 0) <= 1
            and set(review.get('signals', ())) == {'joints_in_peer_mask'} and review.get('risk') != 'corroborated')

def cut_paths(scene):
    """The third cue must independently corroborate both people across a cut."""
    if not 3 <= len(scene.by_cue) <= 8:
        return
    singles = [g[0] for p,g in scene.groups.items() if len(g) == 1 and p not in scene.protected
               and scene.decisions[g[0]['id']].get('reason') == 'contact_birth_pending']
    def pairs():
        yield from scene.groups.items()
        for a,b in combinations(sorted(singles, key=lambda r:r['cue']), 2):
            if a['scan'] != b['scan'] and a['cue'] + 1 == b['cue']:
                yield a['person'], [a,b]
    for owner, path, controls, proof in _paths(scene, pairs()):
        scans = {r['scan'] for r in controls}
        if (len(scans) not in (2,3) or not all(r['selected'] for r in controls + path)
                or not all(scene.guard.allows(r, [s for s in controls if s is not r]) for r in controls)):
            continue
        yield owner, path, controls, dict(proof, scans=len(scans))


def cut_plans(db, scene):
    """Reserve a stable label for the masked companion, without writing it yet."""
    from .foreground_fragments import proposal
    from .foreground_scenes import writable
    def candidates():
        for owner, path, controls, proof in cut_paths(scene):
            yield 'mask_occlusion_return', owner, controls[:2], path, path[:2], path[0], proof
        for owner, group, path, members, proof in _split_companions(scene):
            yield 'mask_companion_return', owner, group, path, members, path[1], proof

    for reason, owner, controls, path, members, first, proof in candidates():
        record = db.execute('SELECT * FROM scans WHERE id=?', (first['scan'],)).fetchone()
        local = dict(first, cue=first['cue'] - first.get('scene_offset', 0))
        key = str(uuid.uuid5(uuid.NAMESPACE_URL, 'masked-track:' + physical_key(record, local)))
        if (key in scene.groups or key in scene.protected or any((r['cue'],key) in scene.reserved for r in path)
                or not writable(db, owner, controls[0]['scan'])):
            continue
        if db.execute('SELECT 1 FROM people WHERE id=?', (key,)).fetchone() and (
                not writable(db, key, first['scan']) or
                db.execute('SELECT 1 FROM body_members WHERE person=?', (key,)).fetchone()):
            continue
        groups = [(owner, controls), (key, members)]
        plan = proposal(db, scene, reason, groups, dict(proof, companion_id=key))
        if plan:
            # Reserve corroborating views even when they receive no membership.
            yield (set(proof['witness_ids']), *plan[1:])
