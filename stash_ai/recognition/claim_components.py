"""Exact subproblems for dense cue claims with optional abstention."""
from itertools import combinations, product


def partition(domains, compatible, abstain, budget):
    # Only dispatch to a one-to-one solver if every possible pair, including
    # null choices, has exactly the required compatibility relation.
    if len(domains)>64 or sum(map(len,domains))>budget:
        return None
    options = [[*d,(None,abstain,0.)] for d in domains]
    adjacency = [set() for _ in domains]
    irregular = set()
    remaining = budget*16
    for i,j in combinations(range(len(domains)),2):
        remaining -= len(options[i])*len(options[j])
        if remaining<0:
            return None
        for a,b in product(options[i],options[j]):
            allowed = compatible(i,a,j,b)
            if not allowed:
                adjacency[i].add(j)
                adjacency[j].add(i)
            if allowed != (a[0] is None or b[0] is None or a[0]!=b[0]):
                irregular.update((i,j))
    unseen = set(range(len(domains)))
    result = []
    while unseen:
        group = set()
        todo = [unseen.pop()]
        while todo:
            i=todo.pop()
            group.add(i)
            todo.extend(unseen & adjacency[i])
            unseen.difference_update(adjacency[i])
        result.append((sorted(group),not bool(group & irregular)))
    return result


def assignment(domains, threshold, margin):
    """Forbid each winning owner in turn to measure its exact global margin."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    owners = list(dict.fromkeys(c[0] for d in domains for c in d))
    columns = {p:i for i,p in enumerate(owners)}
    m=len(owners)
    weights=np.full((len(domains),m+len(domains)),-np.inf)
    weights[:,m:]=threshold-margin
    choices={}
    for i,d in enumerate(domains):
        for c in d:
            j=columns[c[0]]
            if c[1]>weights[i,j]:
                choices[i,j]=c
                weights[i,j]=c[1]
    rows,cols=linear_sum_assignment(weights,maximize=True)
    total=weights[rows,cols].sum()
    selected=[]
    for i,j in zip(rows.tolist(),cols.tolist()):
        if j>=m or weights[i,j]<threshold:
            continue
        value=weights[i,j]
        weights[i,j]=-np.inf
        rival=weights[linear_sum_assignment(weights,maximize=True)].sum()
        weights[i,j]=value
        if total>rival and total-rival+1e-12>=margin:
            selected.append((i,choices[i,j]))
    return selected
