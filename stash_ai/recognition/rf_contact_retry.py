"""One disjoint local mask for the only unresolved, face-supported box."""
import numpy as np

from . import rf_instances as instances
from .profiling import pipeline_count, pipeline_timing
from .refinement_budget import budget


def retry(state, evidence):
    from .rf_workflow import isolated_mask_policy, extract, faces_for
    policy = isolated_mask_policy(getattr(state.workflow,'config',None))
    missing = state.active - state.matches.keys()
    if not policy or len(missing)!=1 or len(state.matches)!=len(state.bounds)-1:
        return
    i = next(iter(missing))
    l,t,r,b = state.bounds[i]
    if min(r-l,b-t)<policy[1]:
        return
    faces = faces_for(state.image)
    centers = [(int(x+w/2),int(y+h/2)) for x,y,w,h in (f.box for f in faces)]
    own = [(x,y) for x,y in centers if l<=x<r and t<=y<b and
           not any(p.mask[y,x] for p in state.matches.values())]
    if len(own)!=1:
        return
    roi = instances.roi_for([state.bounds[i]],state.size,state.settings['rf_roi_padding'])
    if roi==[0,0,*state.size] or roi==state.roi:
        return
    trace = state.trace[i]['local_retry'] = dict(kind='targeted_contact',result='budget')
    pipeline_count('rf_retry_targeted_contact_eligible')
    if not budget(state.image,state.settings).admit('rf_local'):
        return
    pipeline_count('rf_retry_targeted_contact_jobs')
    with pipeline_timing('rf_retry_targeted_contact'):
        pool = extract(state.workflow,state.image,roi)
        matches,margins = instances.match(state.bounds,pool,state.settings,faces,evidence)
    target = matches.get(i)
    x,y = own[0]
    if target is None or not target.mask[y,x]:
        trace['result']='no_face_support'
        return
    # Disjoint raw masks make soft ownership identical on local replay.
    if any(np.any(p.mask & target.mask) for p in state.matches.values()):
        trace['result']='shared_foreground'
        return
    state.matches[i], state.margins[i], state.local_rois[i] = target, margins[i], roi
    trace['result']='matched'
    pipeline_count('rf_retry_targeted_contact_matched')
