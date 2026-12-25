"""Read-only bank trials. Truth is joined only after making predictions."""
from collections import defaultdict
from .track_assignment import separated
from .claim_components import assignment


def choose(scores, geometry, threshold, margin):
    """Resolve physically independent queries or abstain on a disputed cue."""
    ids=list(scores)
    if not separated(ids,geometry):
        return {}
    options=[[(owner,value,0.) for owner,value in scores[k].items() if value>=threshold] for k in ids]
    return {ids[i]:c[0] for i,c in assignment(options,threshold,margin)}


def compare(frames, links, threshold, margin, *, truth=None):
    """Group only mutual, motion-checked production links within a shot.

    Each frame maps an observation to geometry, view_shot, pose and scores.
    Links are (source, target, motion_verified). No label builds a trajectory.
    """
    import numpy as np
    rows={k:r for f in frames for k,r in f.items()}
    when={k:i for i,f in enumerate(frames) for k in f}
    if len(rows)!=sum(map(len,frames)):
        raise ValueError('Observation IDs must be unique.')
    previous=defaultdict(set)
    following=defaultdict(set)
    for a,b,ok in links:
        if ok and when[b]==when[a]+1:
            previous[b].add(a)
            following[a].add(b)
    def reliable_winner(k):
        best=sorted(rows[k]['scores'].items(),key=lambda x:-x[1])
        if best and best[0][1]>=threshold and (len(best)==1 or best[0][1]-best[1][1]>=margin):
            return best[0][0]
    history={}
    single,pooled={},{}
    for frame in frames:
        geo={k:r['geometry'] for k,r in frame.items()}
        current={k:r['scores'] for k,r in frame.items()}
        single.update(choose(current,geo,threshold,margin))
        smoothed={}
        for k,r in frame.items():
            history[k]=[k]
            if len(previous[k])==1:
                a=next(iter(previous[k]))
                chain=history[a][-2:]+[k]
                votes={reliable_winner(i) for i in chain}-{None}
                if (len(following[a])==1 and r.get('view_shot') is not None
                    and r['view_shot']==rows[a].get('view_shot')
                    and r.get('pose') is not None and rows[a].get('pose') is not None
                    and r['pose']!=rows[a]['pose'] and len(votes)<=1
                    and current[k].keys()==rows[a]['scores'].keys()):
                    history[k]=chain
            smoothed[k]={p:float(np.mean([rows[q]['scores'][p] for q in history[k]])) for p in current[k]}
        pooled.update(choose(smoothed,geo,threshold,margin))
    result=dict(single=single,pooled=pooled,history=history)
    if truth is not None:
        from .evaluation import evaluate_identities
        for name,pred in [('single',single),('pooled',pooled)]:
            result[name+'_metrics']=dict(
                correct=sum(truth[k]==p for k,p in pred.items()),abstained=len(rows)-len(pred),
                switches=sum(pred[a]!=pred[b] for a,items in following.items() for b in items
                             if a in pred and b in pred and truth[a]==truth[b]),
                pairs=evaluate_identities([dict(observation=k,scene='1',truth=truth[k],predicted=pred.get(k)) for k in rows]))
    return result
