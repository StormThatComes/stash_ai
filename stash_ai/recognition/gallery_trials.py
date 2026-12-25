"""Read-only bank trials. Truth is joined only after making predictions."""
from collections import defaultdict
from .track_assignment import separated
from .claim_components import assignment


def choose(scores, geometry, threshold, margin):
    """Resolve physically independent queries or abstain on a disputed cue."""
    ids=list(scores)
    if not separated(ids,geometry):
        return {}
    options=[[(owner,value,0.) for owner,value in scores[k].items()] for k in ids]
    return {ids[i]:c[0] for i,c in assignment(options,threshold,margin)}


def _switches(frames, truth, predictions):
    """Compare adjacent ground-truth tracks, including breaks in inferred links."""
    from collections import Counter
    previous = {}
    count = 0
    for frame in frames:
        owners = Counter(truth[k] for k in frame)
        current = {truth[k]: predictions[k] for k in frame if k in predictions and owners[truth[k]] == 1}
        count += sum(current[p] != previous[p] for p in current.keys() & previous.keys())
        previous = current
    return count


def _open_set(frames, links, threshold, margin, truth, baseline):
    """Remove an owner everywhere, then repeat both the links' vote gate and assignment."""
    from collections import Counter
    paired = {name: Counter() for name in ('single', 'pooled')}
    paired_queries = 0
    for owner in sorted(set(truth.values())):
        targets = {k for frame in frames for k,r in frame.items()
                   if truth[k] == owner and owner in r['scores']}
        if not targets:
            continue
        reduced = [{k: dict(r, scores={p:v for p,v in r['scores'].items() if p != owner})
                    for k,r in frame.items()} for frame in frames]
        result = compare(reduced, links, threshold, margin)
        for name, counts in paired.items():
            for k in targets:
                old = baseline[name].get(k)
                closed = 'abstain' if old is None else 'correct' if old == owner else 'wrong'
                opened = 'false_accept' if k in result[name] else 'abstain'
                counts[closed + '/' + opened] += 1
        paired_queries += len(targets)
    return dict(paired_queries=paired_queries, unpaired_queries=sum(map(len, frames))-paired_queries,
                outcomes={k:dict(v) for k,v in paired.items()})


def compare(frames, links, threshold, margin, *, truth=None, open_set=False):
    """Group only mutual, motion-checked production links within a shot.

    Each frame maps an observation to geometry, view_shot, pose and scores.
    Links are (source, target, motion_verified). No label builds a trajectory.
    """
    import numpy as np
    frames, links = list(frames), list(links)
    rows={k:r for f in frames for k,r in f.items()}
    if open_set and truth is None:
        raise ValueError('Removing the true owner requires explicit truth.')
    if truth is not None and set(truth) != set(rows):
        raise ValueError('Truth must cover exactly the input observations.')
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
                    and r.get('pose') not in (None, 'unknown') and rows[a].get('pose') not in (None, 'unknown')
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
                wrong=sum(truth[k]!=p for k,p in pred.items()),
                switches=_switches(frames,truth,pred),
                linked_switches=sum(pred[a]!=pred[b] for a,items in following.items() for b in items
                             if a in pred and b in pred and truth[a]==truth[b]),
                pairs=evaluate_identities([dict(observation=k,scene='1',truth=truth[k],predicted=pred.get(k)) for k in rows]))
        if open_set:
            result['open_set'] = _open_set(frames, links, threshold, margin, truth, result)
    return result
