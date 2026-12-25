"""Review-only adjacent membership and rival comparisons. No truth labels."""
from itertools import groupby


def annotate(rows, threshold, margin):
    from .body_identity import vector
    # Stream one cue at a time and retain one vector per owner.
    previous = {}
    annotated = []
    for cue, samples in groupby(rows, key=lambda r:r['cue']):
        current = list(samples)
        annotated.extend(current)
        vectors = {r['id']:vector(r) for r in current if r.get('embedding') is not None}
        for row in current:
            row.pop('embedding',None)
            owner=row['owner']
            value=vectors.get(row['id'])
            if owner is None or value is None:
                continue
            if owner in previous:
                last, ref, typical = previous[owner]
                score=float(ref @ value)
                rivals=[(float(ref @ vectors[other['id']]),other['id']) for other in current
                        if other['owner']!=owner and other['id'] in vectors]
                rival,peer=max(rivals,default=(None,None))
                cut=row['cut'] or (last['shot'] is not None and row['shot'] is not None and last['shot']!=row['shot'])
                drop=None if typical is None or cut else typical-score
                suspect=score<threshold or (drop is not None and drop>=.15) or (
                    rival is not None and score-rival<margin)
                row.update(previous=last['id'], similarity=score, rival_id=peer, rival_score=rival,
                           drop=drop, shot_change=cut, suspicious=suspect)
                labels=[f"{last['cue']} → {cue}",row['role'] or 'unknown role',f'similarity {score:.3f}']
                if drop is not None:
                    labels.append(f'drop {drop:+.3f}')
                if peer:
                    labels.append(f'rival {peer[:12]} {rival:.3f}')
                if cut:
                    labels.append('shot change')
                row['signal']=' · '.join(labels)
                if suspect:
                    row['refs']=[last['id']]+[ref for ref in row['refs'] if ref!=last['id']]
                reference=None if cut else score
            else:
                reference=None
                row['signal']=row['role']
            previous[owner]=row,value,reference
    return annotated
