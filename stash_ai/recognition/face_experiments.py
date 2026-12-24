"""Finite, non-training counterfactuals for fragmentation exports."""
from collections import Counter, defaultdict
from itertools import product
import json

import numpy as np

from .clustering import core_floor
from .database import encoded
from .fragmentation_records import obs, person
from .independent_evidence import representatives, unit
from .inspection_runtime import check_cancelled
from .view_prototypes import (add_cohort, coverage_threshold, pose_view, pose_matches,
                              supported_cohorts, witness_limit)


def shot(row):
    value = json.loads(row['quality']).get('view_shot')
    return (row['scan'],value) if value is not None else None


def metadata(db, ids):
    from .reference_roles import latest_candidate_rowid
    return {r['id']:dict(r) for r in db.execute('SELECT o.id,o.scan,o.seconds,o.cue,o.geometry,o.quality,s.scene,'
            "COALESCE(json_extract(c.payload,'$.first_merge_source'),json_extract(c.payload,'$.body_merge_origin.person'),"
            "json_extract(c.payload,'$.hybrid_merge.source'),c.person,o.scan) AS source "

            'FROM observations o JOIN scans s ON s.id=o.scan LEFT JOIN candidates c ON c.rowid='
            +latest_candidate_rowid('o.id')+' WHERE o.id IN '
            '(SELECT value FROM json_each(?)) ORDER BY CAST(s.scene AS INTEGER),s.scene,o.cue,o.seconds,o.geometry,o.embedding,o.id',
            (encoded(list(ids)),))}


def rescore_rival(db, bank, plan, threshold, cohesion):
    raw = plan.get('nearest_rival') or {}
    if not raw:
        return dict(status='no_recorded_rival')
    index = {v.medoid:v for v in bank if v.medoid in raw.get('medoids',())}
    pair = [index.get(k) for k in raw.get('medoids',())]
    unknown = dict(status='insufficient_evidence',raw_score=raw.get('score'),veto_preserved=True)
    if len(pair)!=2 or not all(pair):
        return unknown
    groups = []
    for view in pair:
        data = metadata(db,view.support)
        refs = {i:x for i,x in zip(view.support,view.examples)}
        shots = {}
        for r in representatives(data.values()):
            if (key:=shot(r)) is not None and r['id'] in refs:
                shots.setdefault(key,refs[r['id']])
        if len(shots)<2:
            return unknown
        groups.append(list(shots.values()))
    if len(groups[0])*len(groups[1])>65536:
        return dict(unknown,status='budget')
    values = np.asarray(groups[0])@np.asarray(groups[1]).T
    return dict(unknown,status='corroborated' if values.mean()>=threshold and values.min()>=cohesion
                else 'measured_below_gate',mean=float(values.mean()),minimum=float(values.min()),
                shots=list(map(len,groups)))


def cohorts(rows, grouping):
    slots, cover = [], []
    for row in rows:
        for bank,floor in ((slots,grouping['view_cohesion_threshold']),(cover,coverage_threshold(grouping))):
            add_cohort(bank,row,row['vector'],floor,complete=True,maximum=witness_limit(grouping))
    partition = sorted(tuple(sorted(v[0] for v in slot.witnesses.values())) for slot in slots)
    selected = supported_cohorts(slots,cover,grouping['view_min_support'],grouping['max_view_prototypes_per_person'],
                                 complete=True,cohesion=grouping['view_cohesion_threshold'])
    return partition, [tuple(sorted(s.observations)) for s in selected]


def balance(rows):
    buckets = defaultdict(list)
    for row in rows:
        # Never turn an unknown shot into a new independent source.
        buckets[row.get('source',row['scan']),shot(row)].append(row)
    return [r for key,group in sorted(buckets.items(),key=lambda p:repr(p[0]))
            for r in group[:1] if key[1] is not None]


def profiles(rows, grouping):
    counts = Counter(shot(r) for r in rows if shot(r) is not None)
    dominant = min(counts,key=lambda k:(-counts[k],k)) if counts else None
    samples = dict(standard=rows,reverse=list(reversed(rows)),balanced=balance(rows),
                   omit_dominant=[r for r in rows if shot(r) is not None and shot(r)!=dominant])
    variants, details = {}, {}
    for key, sample in samples.items():
        check_cancelled()
        partition, selected = cohorts(sample,grouping)
        if key=='standard':
            original, retained = partition, sorted(selected)
        variants[key] = selected
        change = ('before_selection' if original!=partition else 'witness_selection'
                  if retained!=sorted(selected) else 'unchanged')
        details[key] = dict(input=len(sample),cohorts=len(partition),supported=len(selected),
                            selected=len({i for group in selected for i in group}),first_change=change)
    return variants, details


def tail(rows, other, threshold, cohesion):
    matrix = np.asarray([r['vector'] for r in rows])@np.asarray([r['vector'] for r in other]).T
    weak = matrix<cohesion
    buckets = Counter()
    for i,j in zip(*np.where(weak)):
        buckets[shot(rows[i]),shot(other[j])] += 1
    def label(key):
        return [person(key[0]),key[1]] if key is not None else None
    counts = [len({shot(r) for r in side if shot(r) is not None}) for side in (rows,other)]
    floors = [core_floor([r['vector'] for r in side],threshold) for side in (rows,other)]
    weighted = min(threshold+(floor-threshold)*min(1.,max(0.,(n-1)/3)) for floor,n in zip(floors,counts))
    return dict(shot_counts=counts,minimum=float(matrix.min()),mean=float(matrix.mean()),
                p05=float(np.quantile(matrix,.05)),fraction_below=float(weak.mean()),
                weak_by_shot=[dict(left=label(a),right=label(b),count=n) for (a,b),n in buckets.most_common(24)],
                omitted_shot_pairs=max(0,len(buckets)-24),baseline_floor=min(floors),weighted_floor=weighted,
                baseline_pass=bool(matrix.mean()>=min(floors)),weighted_pass=bool(matrix.mean()>=weighted),
                cohesion_preserved=not bool(weak.any()),measured_shots=all(n>=2 for n in counts))


def competition_order(groups, total, budget, room):
    # Reserve both directions before starting any partial competition search.
    chosen, deferred = [], []
    for group in groups:
        pair = group[:2]
        size = sum(len(v.support) for v in pair)
        cost = sum(len(v.support)*(total-len(v.examples)) for v in pair)
        if (len(pair)==2 and size<=room and cost<=budget and
                all(0<len(v.support)<=256 and len(v.support)==len(v.examples) for v in pair)):
            chosen.extend(pair)
            room -= size
            budget -= cost
            deferred.extend(group[2:])
        else:
            deferred.extend(group)
    return chosen + deferred


class Experiments:
    def __init__(self,db,config,focus):
        self.db = db
        self.grouping = config.data['clustering']
        self.threshold = config.data['recognition']['match_threshold']
        self.focus = focus
        self.budget = min(2_000_000,config.data['sapiensid']['execution']['plan_bytes']//32)
        self.rows, self.variants, self.stages, self.votes = {}, {}, {}, {}
        self.remaining = min(8192,self.grouping['max_reference_bytes']//16384)

    def prepare(self, bank):
        # Work through related endpoints together. Catalogue order must not
        # decide which pairs can get two complete competition measurements.
        bank = list(bank)
        members = defaultdict(list)
        for v in bank:
            key = v.group.identifier
            if key in self.focus:
                members[self.focus[key]].append(v)
        groups = [sorted(group, key=lambda v: (len(v.support), v.group.identifier))
                  for group in members.values()]
        groups.sort(key=lambda group: (-len(group), group[0].group.identifier))
        total = sum(len(t.examples) for t in bank)
        priority = competition_order(groups,total,self.budget,self.remaining)
        for v in priority:
            p = v.group.identifier
            if p not in self.focus:
                continue
            check_cancelled()
            if len(v.support)>min(256,self.remaining):
                self.stages[p] = dict(status='budget',strict=len(v.support))
                continue
            data = metadata(self.db,v.support)
            if set(data)!=set(v.support) or len(v.support)!=len(v.examples):
                self.stages[p] = dict(status='incomplete')
                continue
            self.remaining -= len(data)
            for i,x in zip(v.support,v.examples):
                data[i]['vector'] = x
            rows = list(data.values())
            if not rows:
                continue
            self.rows[p] = data
            self.variants[p],stages = profiles(rows,self.grouping)
            independent = representatives(rows)
            raw = self.db.execute('SELECT count(*) FROM members WHERE person=?',(p,)).fetchone()[0]
            self.stages[p] = dict(status='measured',members=raw,strict=len(rows),independent=len(independent),
                    by_pose=dict(Counter(pose_view(r['geometry']) for r in independent)),
                    loss='independence' if len(independent)<self.grouping['view_min_support'] else
                         'pose_or_cohesion' if not self.variants[p]['standard'] else 'none',variants=stages)
            # Store only top two owner scores after reviewing the entire catalogue.
            # No filtered shortlist can manufacture a missing rival.
            cost = len(rows)*(total-len(v.examples))
            if cost>self.budget:
                self.stages[p]['competition']='budget'
                continue
            self.budget-=cost
            votes = {r['id']:[] for r in rows}
            queries = np.asarray([r['vector'] for r in rows])
            for t in bank:
                check_cancelled()
                if t.group.identifier==p:
                    continue
                values = queries@np.asarray(t.examples).T
                for r,results in zip(rows,values):
                    best = votes[r['id']]
                    best.append((float(results.mean()),t.group.identifier,float(results.min())))
                    best.sort(key=lambda i:(-i[0],i[1]))
                    del best[2:]
            self.votes[p]=votes

    def support(self, source, target, rows):
        if source not in self.votes:
            return 'competition_unavailable'
        for r in rows:
            votes = self.votes[source][r['id']]
            if not votes or votes[0][1]!=target:
                return 'other_or_missing_owner'
            score,_,low = votes[0]
            if score<self.threshold or low<self.grouping['cohesion_threshold']:
                return 'below_gate'
            if len(votes)>1 and score-votes[1][0]<self.grouping['view_ambiguity_margin']:
                return 'competition'
        return 'supported'

    def pair(self,a,b,guards):
        details = dict(stages=[self.stages.get(p,dict(status='no_strict_core')) for p in (a,b)],
                       mode='review_only',blocking=sorted(guards))
        if a not in self.rows or b not in self.rows:
            return details
        first,second = self.rows[a],self.rows[b]
        distribution = tail(list(first.values()),list(second.values()),self.threshold,self.grouping['cohesion_threshold'])
        details['tail'] = distribution
        sides = [(a,b,first,second),(b,a,second,first)]
        votes = [self.support(p,q,rows.values()) for p,q,rows,_ in sides]
        details['weighted_nomination'] = (not guards and distribution['measured_shots']
            and distribution['weighted_pass'] and distribution['cohesion_preserved'] and votes==['supported']*2)
        details['competition'] = votes
        stability = {}
        for name,left in self.variants[a].items():
            right = self.variants[b][name]
            if len(left)*len(right)>4096:
                stability[name] = dict(status='budget')
                continue
            accepted = 0
            for x,y in product(left,right):
                av = np.asarray([first[i]['vector'] for i in x])
                bv = np.asarray([second[i]['vector'] for i in y])
                values = av@bv.T
                accepted += int(values.mean()>=max(self.threshold,self.grouping['view_match_threshold'])
                                and values.min()>=self.grouping['view_cohesion_threshold'])
            stability[name] = dict(comparisons=len(left)*len(right),numeric_edges=accepted,
                                   supported=bool(accepted))
        details['cohort_stability'] = stability
        for p,q,rows,target in sides:
            if len(rows)>4 or len(target)<max(3,2*len(rows)):
                continue
            candidates = representatives(rows.values())
            agreement = self.support(p,q,candidates)
            reasons = set(guards)
            if agreement!='supported':
                reasons.add(agreement)
            if len({(r['scan'],r['cue']) for r in candidates})<2 or len(candidates)!=len(rows):
                reasons.add('insufficient_independent_cues')
            if {unit(r) for r in rows.values()} & {unit(r) for r in target.values()}:
                reasons.add('shared_pixels')
            if self.stages[p]['members']!=len(rows):
                reasons.add('unaccounted_members')
            if self.db.execute("SELECT 1 FROM sqlite_master WHERE name='body_members'").fetchone() and self.db.execute(
                    "SELECT 1 FROM body_members WHERE person=? AND status='accepted' LIMIT 1",(p,)).fetchone():
                reasons.add('unaccounted_bodies')
            poses = {pose_view(r['geometry']) for r in rows.values()}
            nearby = (len(poses)==2 and 'neutral' in poses and 'unknown' not in poses and all(
                any(pose_matches(r['geometry'],pose) for r in rows.values() if pose_view(r['geometry'])!=pose)
                for pose in poses))
            details['fragment'] = dict(source=person(p),target=person(q),count=len(rows),role='auxiliary',
                   observations=list(map(obs,sorted(rows))),nearby_poses=nearby,
                   propose=not reasons,combined_pose_review=nearby and not reasons,blockers=sorted(reasons))
        return details
