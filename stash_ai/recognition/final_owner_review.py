"""Read-only final membership checks. A shared cue is never an ownership vote."""
from collections import defaultdict
import json

from .face_pose_points import head_match, pose_points
from .models import checked_detection
from .person_association import DEFAULT_HEAD_ERROR

ROUTES = ('body_scene_core', 'body_core_attachment', 'joint_body_claim')


def index(db, scan):
    """Bound memory to one scan and count distinct cues, including non-core support."""
    faces, seen = defaultdict(list), defaultdict(set)
    for cue, owner, raw in db.execute(
            'SELECT o.cue,m.person,o.geometry FROM observations o '
            'JOIN members m ON m.observation=o.id WHERE o.scan=? AND m.person IS NOT NULL', (scan,)):
        try:
            face = checked_detection(json.loads(raw))
        except (ValueError, TypeError):
            face = None
        faces[cue].append((owner, face))
    for cue, owner in db.execute(
            "SELECT b.cue,m.person FROM body_observations b JOIN body_members m ON m.observation=b.id "
            "WHERE b.scan=? AND m.status='accepted' AND m.person IS NOT NULL", (scan,)):
        for peer, _ in faces.get(cue, ()):
            if peer != owner:
                seen[owner, peer].add(cue)
    return faces, seen


def spatial(face, pose):
    if face is None or not pose.get('bounds'):
        return 'unknown'
    x, y, w, h = face.box
    l, t, r, b = pose['bounds']
    if x+w <= l or y+h <= t or x >= r or y >= b:
        return 'separate'
    _, error, aligned = head_match(face, pose_points(pose, count=3), DEFAULT_HEAD_ERROR)
    if aligned and error <= DEFAULT_HEAD_ERROR:
        return 'aligned'
    return 'mismatch' if error is not None and error > DEFAULT_HEAD_ERROR else 'unknown'


def assess(data, cue, owner, pose):
    faces, seen = data
    peers = [(p, f) for p, f in faces.get(cue, ()) if p != owner and len(seen.get((owner,p), ())) >= 2]
    if peers:
        levels = ('separate', 'mismatch', 'unknown', 'aligned')
        level, count = max((levels.index(spatial(f, pose)), len(seen[owner,p])) for p,f in peers)
        result = dict(repeated=len({p for p, _ in peers}), cues=count,
                      spatial=levels[level], diagnostic_only=True)
        if result['repeated']>1:
            result['max_peer_cues'] = max(len(seen[owner,p]) for p,_ in peers)
        return result


def joint_warning(reason, probe, paired):
    if reason != 'joint_body_claim' or any(v.get('resolved_status',v.get('status')) != 'changed' for v in (probe, paired)):
        return
    def describe(v):
        def side(key):
            row = v.get(key) or {}
            score = row.get('score')
            return str(row.get('owner') or '?')[:10] + (f' ({score:.3f})' if isinstance(score,(float,int)) else '')
        return side('full')+' → '+side('masked')
    return f"Review joint claim (shared query) · probe {describe(probe)} · banks {describe(paired)}"


def contact_geometry(face, pose):
    """Test landmark quantization on a 112 px face box without exporting coordinates."""
    import math
    from .face_pose_points import head_pairs
    points = pose_points(pose)
    x, y, w, h = face.box
    def grid(p):
        return round((p[0]-x)*112/w)*w/112, round((p[1]-y)*112/h)*h/112
    errors = [(err, math.dist(grid(a),grid(b))/min(w,h)) for _, a, b, err in head_pairs(face, points)]
    return dict(pairs=len(errors), shoulders=sum(k in points for k in (5,6)),
                original=max((e[0] for e in errors), default=None),
                grid112=max((e[1] for e in errors), default=None))
