"""Measure other detected faces inside a candidate's final source-space crop."""
import json


def measure(crop, other_boxes):
    left, top, right, bottom = crop
    count, coverage = 0, 0.
    for x, y, width, height in other_boxes:
        overlap_width = min(right, x + width) - max(left, x)
        overlap_height = min(bottom, y + height) - max(top, y)
        if overlap_width > 0 and overlap_height > 0:
            coverage += (overlap_width / width) * (overlap_height / height)
            count += 1
    return {'other_faces_in_crop': count, 'face_isolation': 1 / (1 + coverage)}


def cue_measure(db, scan, cue, own_face, crop):
    # Rejected and unassigned observations still depict a face in the image.
    rows = db.execute('SELECT geometry FROM observations WHERE scan=? AND cue=? AND id IS NOT ?',
                      (scan, cue, own_face))
    return measure(crop, (json.loads(row[0])[:4] for row in rows))


def body_measure(db, row, person, crop):
    own = row['own_face']
    if own is None:
        # A face can have a known owner even when this pose has no detector link.
        matches = db.execute('SELECT o.id FROM observations o JOIN members m ON m.observation=o.id '
                             'WHERE o.scan=? AND o.cue=? AND m.person=? LIMIT 2',
                             (row['scan'], row['cue'], person)).fetchall()
        if len(matches) == 1:
            own = matches[0][0]
    result = cue_measure(db, row['scan'], row['cue'], own, crop)
    result.update(partner_measure(db,row,person,crop))
    return result


def partner_measure(db, row, person, crop):
    """Use a different accepted owner in this cue. Never infer ownership from a box."""
    from .retained_body_masks import mask_pixels
    from .face_pose_points import pose_points
    from math import ceil, floor
    from zlib import error as ZlibError
    left,top,right,bottom = crop
    worst, method, count = 0., None, 0
    table = db.execute("SELECT 1 FROM sqlite_master WHERE name='body_quality_masks'").fetchone()
    mask = '(SELECT mask FROM body_quality_masks WHERE observation=b.id)' if table else 'NULL'
    for geometry,payload in db.execute(
            'SELECT b.geometry,'+mask+' FROM body_observations b JOIN body_members m ON m.observation=b.id '
            'JOIN body_observations own ON own.id=? AND own.contract=b.contract '
            "WHERE b.scan=? AND b.cue=? AND m.status='accepted' AND m.person<>? AND b.id<>own.id",
            (row['id'],row['scan'],row['cue'],person)):
        peer = json.loads(geometry)
        if len(peer.get('bounds', ()))!=4:
            continue
        x,y,u,v = peer['bounds']
        a,b,c,d = max(x,floor(left)), max(y,floor(top)), min(u,ceil(right)), min(v,ceil(bottom))
        if a>=c or b>=d:
            continue
        share = None
        if payload:
            try:
                pixels=mask_pixels(payload,u-x,v-y)
                area=int(pixels.sum())
                if area:
                    share=float(pixels[b-y:d-y,a-x:c-x].sum())/area
                    source='retained_mask'
            except (ValueError,ZlibError):
                pass
        if share is None:
            joints=pose_points(peer)
            valid=[i for i in (5,6,11,12) if i in joints]
            if not (any(i<7 for i in valid) and any(i>10 for i in valid)):
                continue
            share=sum(int(left<=joints[i][0]<right and top<=joints[i][1]<bottom) for i in valid)/len(valid)
            source='visible_torso'
        count+=1
        if share>worst or method is None:
            worst,method=share,source
    return dict(other_body_fraction=worst,other_body_basis=method,other_body_candidates=count,
                body_isolation=1/(1+worst))


def source_bounds(crop, size, source):
    """Project a retained (possibly downscaled) crop back onto the VTT cue."""
    left, top, right, bottom = map(round, source)  # PIL rounds the source edges when cropping.
    sx, sy = (right - left) / size[0], (bottom - top) / size[1]
    return (left + crop[0] * sx, top + crop[1] * sy,
            left + crop[2] * sx, top + crop[3] * sy)
