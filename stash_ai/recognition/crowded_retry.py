"""A bounded second person-detector pass for two heads in one source box."""
import math
import numpy as np


def _regions(image, faces, heads, box):
    left,top,right,bottom = box
    pad = max(2, round(.05 * max(right-left, bottom-top)))
    padded = (max(0,left-pad),max(0,top-pad),min(image.width,right+pad),min(image.height,bottom+pad))
    full = (0,0,*image.size)
    if padded != full or tuple(box) != full:
        return [(padded if padded != full else box, heads)]

    # The same image would reproduce the same detector result. Use overlapping
    # head-conditioned tiles instead, preserving each complete target face.
    axis = 0 if abs(heads[0][0]-heads[1][0]) >= abs(heads[0][1]-heads[1][1]) else 1
    middle = sum(h[axis] for h in heads)/2
    regions = []
    for face,head in zip(faces,heads):
        region = list(full)
        begin, extent = face.box[axis], face.box[axis+2]
        if head[axis] < middle:
            region[axis+2] = min(full[axis+2], math.ceil(max(begin+extent, middle+.25*extent)))
        else:
            region[axis] = max(0, math.floor(min(begin,middle-.25*extent)))
        if tuple(region)==full:
            return []
        regions.append((region,[head]))
    return regions


def retry_people(model, image, faces, people):
    from .person_association import head_error_limit
    from .sapiensid_backend import associate
    if len(faces) > 2 or len(people) != 1 or getattr(model, 'pose_refiner', None) is None:
        return people
    settings = model.config.data['sapiensid']['pose']
    # The one-stage graph has no independent top-down crop estimator.
    if settings.get('backend','yolo')=='rtmo':return people
    if settings['max_people_per_frame'] < 2:
        return people
    left, top, right, bottom = people[0]['bounds']
    context = getattr(image,'_recognition_crowd',None)
    temporal = len(faces)<2
    if temporal:
        if context is None or context[4] is None:
            return people
        centres,scale = context[4]
        heads = centres
        separation = .12*scale
    else:
        heads = [(x+w/2, y+h/2) for x,y,w,h in (f.box for f in faces)]
        separation = .7 * max(min(f.box[2:]) for f in faces)
    if (not all(left <= x < right and top <= y < bottom for x,y in heads)
            or math.dist(*heads) < max(4., separation)):
        return people

    # The ordered collection pass also sees the two previous torsos when
    # temporal limb recovery is disabled. A failed split leaves the original
    # crop disputed. Do not mutate the cached, frame-local pose.
    mask = settings.get('refinement',{})
    if temporal and mask.get('enabled') and mask.get('rf_mask_first') and mask.get('rf_local_retry'):
        from .profiling import pipeline_count
        pipeline_count('rf_single_box_temporal_jobs')
        details = people[0].get('pose_refinement',{})
        trace = dict(details.get('rf_pose',{}))
        trace.setdefault('merged_signal','converging_tracks')
        trace.setdefault('local_retry',dict(kind='temporal_split',result='unresolved'))
        people = [dict(people[0],pose_refinement=dict(details,rf_pose=trace))]

    # A padded crop changes detector scale while preserving both heads. Only
    # replace the original after two independent poses confirm the two faces.
    candidates = []
    if temporal:
        # Overlapping tiles around each previously visible torso alter the detector scale.
        axis = int(abs(heads[0][1]-heads[1][1]) > abs(heads[0][0]-heads[1][0]))
        mid = (heads[0][axis]+heads[1][axis])/2
        pad = .2*abs(heads[0][axis]-heads[1][axis])
        regions = []
        for centre in heads:
            tile = [left,top,right,bottom]
            if centre[axis]<mid:
                tile[axis+2] = min(tile[axis+2],math.ceil(mid+pad))
            else:
                tile[axis] = max(tile[axis],math.floor(mid-pad))
            regions.append((tile,[centre]))
    else:
        regions = _regions(image,faces,heads,(left,top,right,bottom))
    if temporal and mask.get('enabled') and mask.get('rf_mask_first') and mask.get('rf_local_retry'):
        from .refinement_budget import budget
        from .profiling import pipeline_count
        if not budget(image, mask).admit('two_torso_tiles', len(regions)):
            pipeline_count('two_torso_skip_budget')
            return people
        pipeline_count('two_torso_tiles', len(regions))
    for region, required_heads in regions:
        x0,y0,x1,y1 = region
        with image.crop(region) as crop:
            [raw] = model._predict_pose(crop)
            boxes = raw.boxes.xyxy.detach().cpu().numpy()
            scores = raw.boxes.conf.detach().cpu().numpy()
        if (scores.ndim != 1 or boxes.shape != (len(scores),4) or not np.isfinite(boxes).all()
                or not np.isfinite(scores).all() or np.any((scores<0)|(scores>1))):
            raise ValueError('Invalid local person detector output.')
        admitted = []
        for box, score in zip(boxes, scores):
            if score <= settings['score_threshold']:
                continue
            bounds = [max(x0, x0+math.floor(box[0])), max(y0,y0+math.floor(box[1])),
                      min(x1,x0+math.ceil(box[2])), min(y1,y0+math.ceil(box[3]))]
            if any(bounds[0]<=x<bounds[2] and bounds[1]<=y<bounds[3] for x,y in required_heads):
                admitted.append((bounds, float(score)))
        if len(admitted)!=len(required_heads):
            return people
        candidates.extend(admitted)
    if len(candidates) != 2:
        return people
    bounds, scores = zip(*candidates)
    found = model._people(list(bounds), list(scores), *model.pose_refiner.predict(image, list(bounds)))
    matches = associate(faces, found, head_error_limit(model.config))
    if temporal:
        from .profiling import pipeline_count
        from .crowd_context import follows, pair
        if len(found) != 2 or not follows(context[4],pair(found)):
            pipeline_count('two_torso_unconfirmed_or_duplicate')
            return people
        pipeline_count('two_torso_confirmed')
    if None in matches or len(set(matches)) != len(faces):
        return people
    for person in found:
        person['crowded_box_retry'] = True
    return found
