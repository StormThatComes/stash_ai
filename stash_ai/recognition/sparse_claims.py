"""A disputed head may withhold a competing claim without granting ownership."""
import json
from .body_claim_review import alignment_failure
from .face_pose_points import pose_points
from .fragment_claim_review import _withdraw


def unsupported(row):
    if row.get('face') or row.get('face_person'):
        return False
    pose = json.loads(row.get('geometry') or '{}')
    return (isinstance(pose, dict) and bool(pose.get('bounds')) and bool(pose.get('keypoints'))
            and not pose_points(pose, count=3) and bool(pose_points(pose)))


def defended(graph, decisions, settings, cuts):
    from .body_identity import independent
    for chain, _ in graph or ():
        for left, mid, right in zip(chain, chain[1:], chain[2:]):
            if (left['cue']+1 != mid['cue'] or mid['cue']+1 != right['cue']
                    or mid['cue'] in cuts or right['cue'] in cuts):
                continue
            owner = decisions[mid['id']].get('person')
            if owner and all((d:=decisions[r['id']]).get('person')==owner and
                    d['reason']=='measured_face_association' and d['role']=='anchor' and
                    d['status']=='accepted' for r in (left,right)):
                if len(independent([left,right],settings))==2:
                    yield mid['id']


def review(rows, decisions, checks, roots, graph, faces, settings, limit, cuts):
    reserved = {}
    for cue, person, face in faces:
        x,y,w,h = face.box
        if len({(a,b) for a,b in face.landmarks[:3] if x<=a<=x+w and y<=b<=y+h}) >= 2:
            reserved[cue,person] = None
    for row in rows:
        key = row['id']
        if decisions[key]['reason'] != 'unconfirmed_contact_face':
            continue
        check = checks.get(key,{})
        head = check.get('same_frame',{}).get('upper_body',{})
        error = head.get('head_error')
        if (error is not None and 0<=error<=limit and
                alignment_failure(check) in (None,'head_error_limit')):
            reserved[row['cue'],roots[row['face_person']]] = key
    if not reserved:
        return
    protected = set(defended(graph,decisions,settings,set(cuts)))
    for row in rows:
        key = row['id']
        d = decisions[key]
        owner = row['cue'], d.get('person')
        if (owner not in reserved or d.get('status')!='accepted' or d.get('role')!='auxiliary'
                or d['reason'] not in ('frozen_face_body_bank','fragment_body_attachment')
                or key in protected or not unsupported(row)):
            continue
        peer = reserved[owner]
        if peer is not None:
            d['contested_by'] = peer
            checks[peer]['competing_body'] = key
        _withdraw(d,'reserved_peer_head' if peer is not None else 'unlinked_face_missing_head')
