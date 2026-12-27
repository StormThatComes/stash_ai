"""Recheck one crowded view against independent clean bodies across a short cut."""
from itertools import combinations
import json

from .body_identity import independent, quality
from .contact_anchors import crowded_link
from .foreground_clock import ordered
from .foreground_occupancy import _intersection, _measured_crop, _read_mask


def separated(db, contact, peer, room):
    from .foreground_body_pair import _head
    masks = []
    for r in (contact, peer):
        pose = json.loads(r['geometry'])
        ref = pose.get('pose_refinement') or {}
        if not _measured_crop(pose, ref) or ref.get('mask_conflict') or ref.get('foreign_prompt_hits'):
            return False
        x,y,u,v = ref['bounds']
        room -= 2048 + 3 * (u-x) * (v-y)
        if room < 0:
            return False
        bits = _read_mask(db, (r, ref, None))
        # Face boxes only veto ownership. Rejected faces supply no similarity.
        if bits is None or _head(db, r, pose, ref, bits[1]) is None:
            return False
        masks.append(bits)
    return _intersection(*masks) == 0


def cut_contact(db, scene, group, room):
    if (db is None or not 3 <= len(group) <= min(8,scene.window)
            or len({r['scan'] for r in group}) != 2 or len({r['cue'] for r in group}) != len(group)
            or any(not r.get('selected') or r['status'] != 'provisional' or not r.get('person')
                   or r['proof'].get('reason') not in ('contact_birth_pending','body_scene_core')
                   or r.get('face_person') or r.get('_face_vector') is not None
                   or (r.get('face') and not r.get('face_rejected'))
                   or not scene.eligible(r) for r in group)):
        return
    by_time = sorted(group,key=lambda r:r['seconds'])
    frame = scene.mask(by_time[0])['frame']
    if (not frame or any(not ordered(a,b) or b['seconds'] <= a['seconds']
                         for a,b in zip(by_time,by_time[1:]))
            or len(independent(group,scene.settings)) != len(group)):
        return
    crowded = []
    for r in group:
        m, q = scene.mask(r), quality(r)
        review = q.get('contact_review') or {}
        if (m['head'] < 4 or m['torso'] < 3 or m['frame'] != frame or q.get('source_gap')
                or q.get('mask_overlap_peak') != 0 or review.get('peer_head_hits')
                or set(review.get('peer_only_joints') or ()) & {0,1,2,3,4,5,6,11,12}):
            return
        if crowded_link(q,r):
            crowded.append(r)
    if (len(crowded) != 1 or len(group)-1 < max(2, scene.settings['contact_birth_support'])):
        return
    contact, = crowded
    if not scene.mask(contact)['separated'] or contact['proof'].get('reason') != 'contact_birth_pending':
        return
    peers = [r for r in scene.by_cue[contact['cue']]
             if quality(r).get('query_only_reason') == 'contact_pose_recovered']
    if (len(peers) != 1 or peers[0].get('person') or peers[0].get('face_person')
            or peers[0]['status'] != 'withheld' or not quality(peers[0]).get('query_only')):
        return
    values, gaps = [], []
    for a,b in combinations(group,2):
        value = scene.score(a,b)
        threshold = (scene.floor + scene.margin if a is contact or b is contact
                     else scene.settings['cohesion_threshold'])
        gap = value - max(scene.rival(a,b),scene.rival(b,a))
        if not (value >= threshold and gap >= 2 * scene.margin):
            return
        values.append(value)
        gaps.append(gap)
    mean = sum(values)/len(values)
    if mean >= scene.floor + scene.margin and separated(db, contact, peers[0], room):
        return dict(witness_ids=sorted(r['id'] for r in group), excluded_peer=peers[0]['id'],
                    minimum=min(values), mean=mean, margin=min(gaps), clean=len(group)-1)


def pending_splits(scene, first, second):
    """Only original singletons. A recovered pair can never seed a third match."""
    def singles(rows, reason):
        return [r for r in rows if r['person'] and len(scene.groups[r['person']]) == 1
                and r['status'] == 'provisional' and r['proof'].get('reason') == reason
                and r.get('selected') and scene.eligible(r)]
    for left,right in ((first,second),(second,first)):
        if not any(r['status']=='withheld' and quality(r).get('query_only_reason')=='contact_pose_recovered'
                   for r in left):
            continue
        contacts = singles(left,'contact_birth_pending')
        if not contacts:
            continue
        clean = singles(right,'body_scene_core')
        if len(contacts) + len(clean) > scene.window:
            continue
        for r in contacts:
            for a,b in combinations(clean,2):
                if a['cue'] != b['cue']:
                    yield [r,a,b]
