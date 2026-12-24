"""Local subtraction backed by two RTMO orientations and two SAM prompt pairs."""
import hashlib
import numpy as np

from .mask_cleanup import inside
from .rf_pose_risk import BONES


def distinct(a, b):
    left, right = (set(map(tuple, p)) for p in (a, b))
    return min(len(left), len(right)) >= 2 and left != right


def views(ranked, distance, *, trial=None, explore=False):
    """Check up to six pairs. Lower-only agreement stays in the trial channel."""
    from itertools import combinations
    options = ranked[:4]
    pairs = []
    for i, j in combinations(range(len(options)), 2):
        _, angle, a = options[i]
        _, other, b = options[j]
        if angle == other or not distinct(a, b):
            continue
        x, y = (np.unique(p, axis=0) for p in (a, b))
        d = np.linalg.norm(x[:, None] - y, axis=2)
        if min((d.min(axis=k) < 3*distance).sum() for k in (0, 1)) >= 2:
            pairs.append((i, j))
    if not pairs:
        return
    chosen = pairs[0]
    # Two disjoint confirmations need at least one cross-link.
    if any(set(chosen).isdisjoint(pair) for pair in pairs) and len(pairs) == 2:
        if trial is not None:
            trial['rtmo_consensus_trial'] = dict(status='conflicting_clusters')
        return
    result = [dict(angle=options[i][1], rival=options[i][2].tolist()) for i in chosen]
    if trial is not None:
        trial['rtmo_consensus_trial'] = dict(status='leader' if 0 in chosen else 'alternative',
                                             angles=[v['angle'] for v in result])
    if 0 in chosen or explore:
        return result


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


def connected(raw, result, alternatives, xy, trusted, report):
    """Keep only cuts with independent prompts in the same component."""
    import cv2
    from .mask_cleanup import _labels_at
    removed = raw & ~result
    shoulders, hips = trusted[5:7].any(), trusted[11:13].any()
    report['torso_coverage'] = 'both' if shoulders and hips else 'shoulders' if shoulders else 'hips'
    if not (shoulders and hips):
        # Bound extrapolation in any orientation, including cropped people.
        hull = cv2.convexHull(np.floor(xy[trusted]).astype(np.int32))
        region = np.zeros_like(raw, dtype=np.uint8)
        cv2.fillConvexPoly(region, hull, 1)
        pad = max(1, round(.12 * float(np.ptp(xy[trusted], axis=0).max())))
        removed &= cv2.dilate(region, np.ones((2*pad+1, 2*pad+1), np.uint8)).astype(bool)
    x, y, w, h = cv2.boundingRect(removed.view(np.uint8))
    if not w or not h:
        return
    crop = np.s_[y:y+h, x:x+w]
    _, labels = cv2.connectedComponents(removed[crop].astype(np.uint8))
    ids = set.intersection(*(set(_labels_at(labels, np.asarray(v['rival']) - (x,y)))
                             for v in alternatives)) - {0}
    if ids:
        out = raw.copy()
        out[crop] &= ~np.isin(labels, list(ids))
        return out


def decode(workflow, image, raw, report):
    alternatives = report['island_views']
    if len(alternatives)!=2 or alternatives[0]['angle']==alternatives[1]['angle']:
        return
    if not distinct(*(view['rival'] for view in alternatives)):
        report['result'] = 'repeated_prompts'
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
    if result is not None:
        trusted = (xy >= 0).all(axis=1) & inside(raw, xy)
        result = connected(raw, result, alternatives, xy, trusted, report)
    if (result is None or not inside(result, own).all() or not preserved(raw, result, xy, trusted)
            or any(inside(result,v['rival']).any() for v in alternatives)):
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
            span = float(np.max(np.abs(np.subtract(xy[a], xy[b], dtype=float))))
            if not np.isfinite(span) or span > max(before.shape):
                return False
            sample = np.linspace(xy[a], xy[b], max(2, int(np.ceil(span))+1))
            if (inside(before,sample) & ~inside(after,sample)).any():
                return False
    return True
