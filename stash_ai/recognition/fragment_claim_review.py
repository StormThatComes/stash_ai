"""Recheck only affected inferred claims after same-cue ownership is settled."""
from collections import defaultdict
from itertools import groupby
import json

from .body_attempts import transition
from .body_tracklets import claim_fragments
from .face_pose_points import head_pairs, pose_points


def unlinked_faces(db, scan, rows):
    from .identity_merges import canonical
    from .models import checked_detection
    linked = {r.get('face') for r in rows}
    cues = {r['cue'] for r in rows if not r.get('face_person')}
    owners, result = {}, []
    if not cues:
        return result
    for oid, owner, cue, geometry in db.execute(
            'SELECT o.id,m.person,o.cue,o.geometry FROM observations o JOIN members m ON m.observation=o.id '
            'WHERE o.scan=? AND o.rejected IS NULL ORDER BY o.cue,o.id', (scan,)):
        if oid in linked or cue not in cues:
            continue
        try:
            face = checked_detection(json.loads(geometry))
        except (ValueError, TypeError):
            continue  # Historical observations may only have a bounding box.
        if owner not in owners:
            owners[owner] = canonical(db, owner)
        result.append((cue, owners[owner], face))
    return result


def contradicts(row, faces, limit):
    """Require two distinct measured head points contradicting every same-owner face."""
    if not faces:
        return False
    import math
    pose = json.loads(row['geometry'])
    if not isinstance(pose, dict) or not pose.get('bounds'):
        return False
    points = pose_points(pose, count=3)
    for face in faces:
        pairs = list(head_pairs(face, points))
        if (any(error <= limit for _, _, _, error in pairs)
                or not any(math.dist(a[1], b[1]) >= 1 and math.dist(a[2], b[2]) >= 1
                           for i, a in enumerate(pairs) for b in pairs[i+1:])):
            return False
    return True


def _withdraw(d, reason):
    transition(d, person=None, status='withheld', reason='body_copresence_conflict',
               claim_review=reason, track_blocker=dict(reason='competing_transition'))
    for field in ('rooted_view', 'rooted_track', 'fragment_support'):
        d.pop(field, None)


def _review_bank_segments(path, fragment, decisions, frozen, guard, settings, cuts):
    """A large remote bank cannot establish continuity across a local veto."""
    # Freeze the original conflicts. A withdrawal in this pass cannot cascade.
    conflicts = set()
    for row in path:
        d = decisions[row['id']]
        if d['reason'] != 'body_copresence_conflict':
            continue
        prior = (d.get('previous_attempts') or [{}])[-1]
        owner = prior.get('person') or prior.get('query_owner')
        if owner and prior.get('reason') in ('frozen_face_body_bank', 'fragment_body_attachment'):
            conflicts.add((row['cue'], owner))
    if not conflicts:
        return

    def direct_owner(row):
        d = decisions[row['id']]
        if (d.get('anonymous_fragment') == fragment and d['reason'] == 'frozen_face_body_bank'
                and d.get('status') == 'accepted' and d.get('role') == 'auxiliary'
                and not row.get('face_person') and d.get('claim_review') != 'supported_by_both_endpoints'):
            return d.get('person')

    def check(part, owner):
        first, last = part[0]['cue'], part[-1]['cue']
        if not ((first not in cuts and (first - 1, owner) in conflicts)
                or (last + 1 not in cuts and (last + 1, owner) in conflicts)):
            return
        fresh = {}
        claim_fragments(part, {r['id']: fragment for r in part}, fresh, frozen, guard, settings)
        for row in part:
            d = decisions[row['id']]
            outcome = fresh.get(row['id'])
            if outcome and outcome['person'] == owner:
                # The original bank score, witnesses and route remain authoritative.
                d.update(claim_review='bank_rechecked', fragment_support=outcome['fragment_support'])
            else:
                _withdraw(d, 'bank_lost_local_support')
                d.pop('retry_when', None)

    for owner, segment in groupby(path, direct_owner):
        if not owner:
            continue
        part = []
        for row in segment:
            if part and (row['cue'] in cuts or row['cue'] != part[-1]['cue'] + 1):
                check(part, owner)
                part = []
            part.append(row)
        check(part, owner)


def recheck(rows, decisions, checks, roots, frozen, guard, settings, faces, limit, *, cuts=()):
    by_owner = defaultdict(list)
    for cue, person, face in faces:
        by_owner[cue, person].append(face)
    paths = defaultdict(list)
    contested = set()
    for row in rows:
        key = row['id']
        d = decisions[key]
        if (d['reason'] in ('frozen_face_body_bank', 'fragment_body_attachment')
                and d.get('person') and not row.get('face_person')
                and contradicts(row, by_owner.get((row['cue'], d['person'])), limit)):
            _withdraw(d, 'unlinked_face_head_mismatch')
        fragment = d.get('anonymous_fragment') or d.get('fragment')
        if fragment:
            paths[fragment].append(row)
        if d['reason'] == 'unconfirmed_contact_face':
            upper = checks.get(key, {}).get('same_frame', {}).get('upper_body', {})
            tests = upper.get('checks', {})
            error = upper.get('head_error')
            if (tests.get('head') == tests.get('faces') == 'confirmed'
                    and len(set(upper.get('head_points', ()))) >= 2
                    and error is not None and 0 <= error <= limit):
                contested.add((row['cue'], roots[row['face_person']]))

    cuts = set(cuts)
    for fragment, path in paths.items():
        if not any(decisions[r['id']]['reason'] == 'body_copresence_conflict' for r in path):
            continue

        path.sort(key=lambda r: (r['cue'], r['id']))
        _review_bank_segments(path, fragment, decisions, frozen, guard, settings, cuts)

        def surviving_owner(row):
            d = decisions[row['id']]
            if d['reason'] != 'fragment_body_attachment':
                return None
            if (row['cue'], d['person']) in contested:
                _withdraw(d, 'disputed_fragment_head')
                return None
            return d['person']

        for owner, segment in groupby(path, surviving_owner):
            if owner is None:
                continue
            # Reuse the complete claim test. Never switch an owner, restore a vetoed
            # observation or pool independent votes across a removed observation.
            part = list(segment)
            fresh = {}
            claim_fragments(part, {r['id']: fragment for r in part}, fresh, frozen, guard, settings)
            for row in part:
                d = decisions[row['id']]
                outcome = fresh.get(row['id'])
                if not outcome or outcome['person'] != owner:
                    _withdraw(d, 'fragment_lost_support')
                else:
                    d.update(outcome, claim_review='fragment_rechecked')
