"""Local subtraction backed by two RTMO orientations and two SAM prompt pairs."""
import hashlib
import numpy as np

from .mask_cleanup import inside
from .rf_pose_risk import BONES


def views(ranked, distance):
    if len(ranked)<2:
        return
    _, angle, rival = ranked[0]
    for _, other, points in ranked[1:]:
        if angle==other or np.array_equal(points,rival):
            continue
        d = np.linalg.norm(rival[:,None]-points,axis=2)
        if min((d.min(axis=a)<3*distance).sum() for a in (0,1))>=2:
            return [dict(angle=k,rival=p.tolist()) for k,p in ((angle,rival),(other,points))]


def skeleton(raw, xy, valid):
    import cv2
    trusted = valid & inside(raw,xy)
    torso = [i for i in (5,6,11,12) if trusted[i]]
    if trusted.sum()<5 or len(torso)<2:
        return
    points = np.floor(xy).astype(np.int32)
    span = float(np.ptp(points[trusted],axis=0).max())
    if span<12:
        return
    plane = np.ones_like(raw,dtype=np.uint8)
    plane[tuple(points[trusted,::-1].T)] = 0
    for a,b in BONES:
        if trusted[a] and trusted[b]:
            cv2.line(plane,tuple(points[a]),tuple(points[b]),0)
    if len(torso)>=3:
        cv2.fillConvexPoly(plane,cv2.convexHull(points[torso]),0)
    return cv2.distanceTransform(plane,cv2.DIST_L2,3) <= .08*span


def subtract(raw, votes, xy, valid, maximum):
    import cv2
    x,y,w,h = cv2.boundingRect(raw.view(np.uint8))
    if not w or not h:
        return
    region = np.s_[y:y+h,x:x+w]
    roi = raw[region]
    guard = skeleton(roi,xy-(x,y),valid)
    if guard is None:
        return
    removed = roi & votes[0][region] & votes[1][region] & ~guard
    if 0 < np.count_nonzero(removed) <= min(maximum,.30)*np.count_nonzero(roi):
        result = raw.copy()
        result[region] &= ~removed
        return result


def decode(workflow, image, raw, report):
    alternatives = report['island_views']
    if len(alternatives)!=2 or alternatives[0]['angle']==alternatives[1]['angle']:
        return
    xy = np.full((17,2),-1.,dtype=float)
    for k,p in report['consensus_pose']:
        xy[k]=p
    own = np.asarray(report['own'],np.float32)
    votes = []
    report.update(scores=[],decoder_calls=0)
    for view in alternatives:
        rival = np.asarray(view['rival'],np.float32)
        keep,a = workflow.prompted(image,own,rival)
        other,b = workflow.prompted(image,rival,own)
        report['decoder_calls'] += 2
        report['scores'].extend([float(a),float(b)])
        if any(m.dtype!=bool or m.shape!=raw.shape for m in (keep,other)):
            raise ValueError('Contact consensus requires two full-size boolean predictions.')
        if not all(workflow.settings['rf_negative_min_mask_score']<=score<=1 for score in (a,b)):
            report['result']='low_sam_score'
            return
        vote = other & ~keep
        if not inside(keep,own).all() or not inside(vote,rival).all():
            report['result']='ambiguous_ownership'
            return
        votes.append(vote)
    result = subtract(raw,votes,xy,(xy>=0).all(axis=1),workflow.settings['rf_negative_max_removed_fraction'])
    if result is None or any(inside(result,v['rival']).any() for v in alternatives):
        report['result']='no_safe_consensus'
        return
    report['removed_pixels'] = int(raw.sum()-result.sum())
    report['removed_fraction'] = report['removed_pixels']/int(raw.sum())
    report['digest'] = hashlib.sha256(np.packbits(result)).hexdigest()
    return result


def preserved(before, after, xy, valid):
    """Also check the interiors of measured limb segments after component cleanup."""
    for a,b in BONES:
        if valid[a] and valid[b]:
            sample = np.linspace(xy[a],xy[b],13)
            if (inside(before,sample) & ~inside(after,sample)).any():
                return False
    return True
