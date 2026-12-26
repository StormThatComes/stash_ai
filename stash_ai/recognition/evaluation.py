"""Developer-only local face-pair evaluation; no public stage command."""
import math


def evaluate_pairs(pairs, threshold):
    """Pairs contain normalized embeddings and explicit same-person ground truth.

    This measures the supplied dataset only. It must never turn detector scores
    or synthetic-vector checks into an accuracy claim about user video media.
    """
    import numpy as np
    from .models import normalized_embedding
    if type(threshold) not in (float, int) or not 0 <= threshold <= 1 or not math.isfinite(threshold):
        raise ValueError('Face evaluation threshold must be a finite cosine value in [0,1].')
    counts = dict(same=0, different=0, false_match=0, false_miss=0)
    for first, second, same in pairs:
        if type(same) is not bool:
            raise ValueError('Face pair ground truth must be explicit boolean.')
        a = normalized_embedding(first, len(first))
        b = normalized_embedding(second, len(first))
        match = float(np.dot(a, b)) >= threshold
        counts['same' if same else 'different'] += 1
        counts['false_miss' if same else 'false_match'] += int(match != same)
    return {'scope': 'supplied-local-pairs-only', 'threshold': threshold,
            'samples': counts['same'] + counts['different'], **counts,
            'default_policy': 'conservative-v1-not-domain-calibrated'}


def evaluate_identities(records):
    """Evaluate explicit local ground truth for complete identity assignments.

    Each record supplies observation, scene, truth and predicted (ID or None).
    Withheld samples reduce coverage/recall; they never form a shared identity.
    UUID spelling and model scores are not treated as ground truth.
    """
    from collections import Counter, defaultdict
    rows=list(records)
    observed=set()
    truth=defaultdict(Counter)
    scenes=defaultdict(Counter)
    predicted=defaultdict(Counter)
    truth_totals=Counter()
    for row in rows:
        if not isinstance(row,dict) or any(not isinstance(row.get(k),str) or not row[k]
            for k in ('observation','scene','truth')) or 'predicted' not in row:
            raise ValueError('Identity evaluation requires observation, scene, explicit truth and predicted.')
        if row['observation'] in observed:
            raise ValueError('Identity evaluation observations must be unique.')
        observed.add(row['observation'])
        person=row['predicted']
        if person is not None and (not isinstance(person,str) or not person):
            raise ValueError('Predicted identity must be a nonempty ID or None.')
        truth_totals[row['truth']]+=1
        if person is None:
            continue
        truth[row['truth']][person]+=1
        scenes[(row['scene'],row['truth'])][person]+=1
        predicted[person][row['truth']]+=1
    def pairs(n):
        return n*(n-1)//2
    correct=sum(pairs(n) for counts in predicted.values() for n in counts.values())
    assigned_pairs=sum(pairs(sum(counts.values())) for counts in predicted.values())
    true_pairs=sum(pairs(n) for n in truth_totals.values())
    false_splits=sum(pairs(sum(counts.values()))-sum(pairs(n) for n in counts.values()) for counts in truth.values())
    assigned=sum(sum(counts.values()) for counts in predicted.values())
    return dict(scope='supplied-local-identity-ground-truth-only',observations=len(rows),assigned=assigned,
        withheld=len(rows)-assigned,coverage=assigned/len(rows) if rows else None,
        truth_identities=len(truth_totals),predicted_identities=len(predicted),
        fragmented_identities=sum(len(counts)>1 for counts in truth.values()),
        extra_fragments=sum(max(0,len(counts)-1) for counts in truth.values()),
        fragmented_scene_identities=sum(len(counts)>1 for counts in scenes.values()),
        extra_scene_fragments=sum(max(0,len(counts)-1) for counts in scenes.values()),
        merged_identities=sum(len(counts)>1 for counts in predicted.values()),
        false_merge_pairs=assigned_pairs-correct,false_split_pairs=false_splits,
        pair_precision=correct/assigned_pairs if assigned_pairs else None,
        pair_recall=correct/true_pairs if true_pairs else None)


def compare_identity_runs(records, predictions):
    """Compare run partitions on common observations, independent of label IDs.

    A missing key means unprocessed; None means explicitly withheld. Comparisons
    restrict peer groups to the common selection and preserve that distinction.
    """
    from itertools import combinations
    from collections import defaultdict
    rows=list(records)
    # Validate ground truth even when there are no runs.
    evaluate_identities([dict(row,predicted=None) for row in rows])
    known={row['observation']:row for row in rows}
    metrics={}
    for name,run in predictions.items():
        if not isinstance(name,str) or not name or not isinstance(run,dict) or set(run)-set(known):
            raise ValueError('Named identity runs must map known observation IDs to predictions.')
        metrics[name]=evaluate_identities([dict(known[key],predicted=value) for key,value in run.items()])
    comparisons=[]
    for left,right in combinations(sorted(predictions),2):
        a,b=predictions[left],predictions[right]
        common=set(a).intersection(b)
        canonical={}
        def partition(run):
            groups=defaultdict(set)
            for key in common:
                if run[key] is not None:
                    groups[run[key]].add(key)
            labels={person:canonical.setdefault(frozenset(peers),len(canonical)) for person,peers in groups.items()}
            return {key:labels[run[key]] if run[key] is not None else None for key in common}
        pa,pb=partition(a),partition(b)
        coverage=sum((pa[key] is None)!=(pb[key] is None) for key in common)
        changed=sum(pa[key] is not None and pb[key] is not None and pa[key]!=pb[key] for key in common)
        comparisons.append(dict(left=left,right=right,common_observations=len(common),
            coverage_changes=coverage, partition_changes=changed,
            left_only=len(a)-len(common), right_only=len(b)-len(common), same_universe=a.keys()==b.keys(),
            equivalent_on_common=coverage==0 and changed==0,
            equivalent=a.keys()==b.keys() and coverage==0 and changed==0))
    return dict(scope='supplied-local-identity-ground-truth-only',runs=metrics,comparisons=comparisons)


def performer_coverage(records):
    """Count labelled people once per scene, even if all their cues were lost.

    Input is the validated physical projection (one decision per person/cue).
    A repeated person needs one uncontaminated identity in *each* labelled scene.
    Missing observations inside a scene do not by themselves disqualify an ID.
    """
    from collections import defaultdict

    conflicts = set()
    tracks = defaultdict(set)
    owners = defaultdict(set)
    scenes = defaultdict(set)
    for row in records:
        truth, scene, person = row['truth'], row['scene'], row['predicted']
        scenes[truth].add(scene)
        assigned = tracks[truth, scene]
        if row.get('projection_conflict'):
            conflicts.add((truth, scene))
        if person is not None:
            assigned.add(person)
            owners[person].add(truth)

    clean = {}
    for key, ids in tracks.items():
        if key not in conflicts and len(ids) == 1:
            person, = ids
            if len(owners[person]) == 1:
                clean[key] = person
    repeated = {truth: group for truth, group in scenes.items() if len(group) > 1}
    consistent = 0
    for truth, group in repeated.items():
        ids = {clean.get((truth, scene)) for scene in group}
        consistent += len(ids) == 1 and None not in ids
    return dict(scene_people=len(tracks), missed_scene_people=sum(not ids for ids in tracks.values()),
                clean_scene_people=len(clean), recurring_people=len(repeated),
                consistent_recurring_people=consistent)


def performer_ledger(records, *, catalog=None):
    """Report each reference person, including scenes without usable evidence.

    Accept the same private projections as evaluate_identities, with optional
    status and projection_conflict. A provisional UUID is never an assignment.
    Supply a complete pre-run truth-to-ID catalog only when IDs are stable.
    Without such a reference, novelty and return correctness are unknown.
    """
    from collections import Counter, defaultdict
    if catalog is not None and (not isinstance(catalog, dict)
            or any(not isinstance(s, str) or not s for pair in catalog.items() for s in pair)
            or len(set(catalog.values())) != len(catalog)):
        raise ValueError('Catalog requires a one-to-one pre-run mapping of reference labels to IDs.')
    records = list(records)
    evaluate_identities(records)  # Validate even IDs which will be suppressed.
    projected, tracks, owners = [], defaultdict(lambda: defaultdict(list)), defaultdict(set)
    for row in records:
        status = row.get('status', 'accepted' if row['predicted'] is not None else 'unassigned')
        if not isinstance(status, str) or not status or (status == 'accepted' and row['predicted'] is None):
            raise ValueError('An accepted observation needs an identity and each status must be named.')
        p = row['predicted'] if status == 'accepted' else None
        item = dict(row, predicted=p, status=status)
        projected.append(item)
        tracks[item['truth']][item['scene']].append(item)
        if p is not None:
            owners[p].add(item['truth'])

    result = {}
    known = set((catalog or {}).values())
    for truth, groups in sorted(tracks.items()):
        scenes = {}
        all_ids = set()
        for scene, group in sorted(groups.items()):
            ids = {r['predicted'] for r in group if r['predicted'] is not None}
            all_ids.update(ids)
            conflict = any(r.get('projection_conflict') for r in group)
            mixed = any(len(owners[i]) > 1 for i in ids)
            scenes[scene] = dict(counts=dict(Counter(r['status'] for r in group)), ids=sorted(ids),
                                 conflict=conflict, mixed=mixed, clean=len(ids) == 1 and not (conflict or mixed))
        parts = list(scenes.values())
        if any(s['mixed'] or s['conflict'] for s in parts):
            outcome = 'conflict'
        elif not all_ids:
            outcome = 'unassigned'
        elif any(len(s['ids']) > 1 for s in parts):
            outcome = 'split_in_scene'
        elif len(all_ids) > 1:
            outcome = 'split_across_scenes'
        elif not all(s['clean'] for s in parts):
            outcome = 'incomplete'
        else:
            outcome = 'consistent'
        check = None
        if catalog is not None:
            check = 'unresolved'
            if outcome == 'consistent':
                person, = all_ids
                if truth in catalog:
                    check = 'return' if catalog[truth] == person else 'wrong_return'
                else:
                    check = 'existing_collision' if person in known else 'new'
        result[truth] = dict(scenes=scenes, ids=sorted(all_ids), outcome=outcome, catalog=check)
    return dict(coverage=performer_coverage(projected), people=result)
