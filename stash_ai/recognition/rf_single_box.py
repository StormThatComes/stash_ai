"""One retry for several independent subjects inside a single detector box."""
import numpy as np

from . import rf_instances as rf
from .mask_cleanup import inside
from .profiling import pipeline_count
from .prompt_recovery import eligible, faces_for
from .refinement_budget import budget


def converging(neighbours, current, box):
    from .temporal_prompts import adjacent
    l,t,r,b = box
    for previous in neighbours:
        if not adjacent(previous,current):
            continue
        centers = []
        for _,points in previous[1]:
            core = [points[k] for k in (5,6,11,12) if k in points]
            if len(core)>=2:
                x,y = np.mean(core,axis=0)
                if l<=x<r and t<=y<b:
                    centers.append((x,y))
        if any(np.hypot(x-u,y-v)>.2*min(r-l,b-t)
               for i,(x,y) in enumerate(centers) for u,v in centers[:i]):
            return True
    return False


def signals(state, box):
    l,t,r,b = box
    heads = []
    for face in faces_for(state.image):
        x,y,w,h = face.box
        x,y = int(x+w/2),int(y+h/2)
        if l<=x<r and t<=y<b and all(np.hypot(x-u,y-v)>=max(4,.7*max(size,min(w,h)))
                                     for u,v,size in heads):
            heads.append((x,y,min(w,h)))
    if len(heads)>1:
        return 'extra_head',heads
    if getattr(state,'converging',False):
        return 'converging_tracks',heads
    proposals = [p for p in state.pool if p.score>=state.settings['min_mask_score']
                 and p.mask[t:b,l:r].sum()>=max(state.settings['min_island_pixels'],.1*(r-l)*(b-t),
                                                 state.settings['rf_min_coverage']*p.mask.sum())]
    if any(rf.shared(p,q)<=.15 for i,p in enumerate(proposals) for q in proposals[:i]):
        return 'extra_proposal',heads
    return None,heads


def retry(state, prediction):
    from .rf_workflow import extract
    if len(state.bounds)!=1 or 0 not in state.active or not state.settings['rf_local_retry']:
        return
    kind,heads = signals(state,state.bounds[0])
    if not kind:
        return
    details = state.trace[0]
    details['merged_signal'] = kind
    pipeline_count('rf_single_box_'+kind)
    if 'local_retry' in details:
        return
    report = details['local_retry'] = dict(kind='single_box',result='budget')
    roi = rf.roi_for(state.bounds,state.size,state.settings['rf_roi_padding'])
    if roi==[0,0,*state.size]:
        report['result'] = 'full_frame'
        return
    if not budget(state.image,state.settings).admit('rf_local'):
        return
    pipeline_count('rf_single_box_jobs')
    pool = extract(state.workflow,state.image,roi)
    valid = eligible(*prediction,state.bounds,state.settings)[0][0]
    xy = prediction[0][0]
    core = [k for k in (0,1,2,3,4,5,6,11,12) if valid[k]]
    report['result'] = 'unresolved'
    if (not any(k<5 for k in core) or not any(k in core for k in (5,6))
            or not any(k in core for k in (11,12))):
        return
    strong = [p for p in pool if p.score>=state.settings['min_mask_score']
              and p.mask.sum()>=state.settings['min_island_pixels']]
    matches,margins = rf.match(state.bounds,strong,state.settings,faces_for(state.image),
                               evidence={0:xy[core]})
    target = matches.get(0)
    if target is None or not inside(target.mask,xy[core]).all():
        return
    if heads and sum(bool(target.mask[y,x]) for x,y,_ in heads)!=1:
        return
    peers = [p for p in strong if p is not target and rf.shared(p,target)<=.15
             and not inside(p.mask,xy[core]).any()]
    if not peers or any(not target.mask[y,x] and not any(p.mask[y,x] for p in peers)
                        for x,y,_ in heads):
        return
    state.matches[0],state.margins[0],state.local_rois[0] = target,margins[0],roi
    report['result'] = 'matched'
    details.update(query=int(target.query),margin=margins[0])
    pipeline_count('rf_single_box_matched')


def protect(refinement, quality):
    trace = refinement.get('rf_pose',{})
    if not trace.get('merged_signal'):
        return
    quality['merged_pose_risk'] = trace['merged_signal']
    # A validated mask cannot certify a full rectangular encoder input.
    if not (trace.get('local_retry',{}).get('kind')=='single_box'
            and trace['local_retry']['result']=='matched' and refinement.get('mask_valid')
            and refinement.get('encoder_mask') and refinement.get('mask_instance')==trace.get('query')):
        quality.update(query_only=True,query_only_reason='unresolved_single_box')
