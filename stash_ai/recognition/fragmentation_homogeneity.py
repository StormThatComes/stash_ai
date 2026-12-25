"""Separate verified labels from review hints without exporting truth names."""
from collections import defaultdict
from .fragmentation_records import obs
from .evaluation import evaluate_identities


class Review:
    def __init__(self, labels, truth):
        self.labels = labels
        self.truth = {obs(k):v for k,v in truth.items()}
        self.requested = set(self.truth)
        for split in labels.get('splits',()):
            self.requested.update(split['different_people'])
        for row in labels.get('observation_exclusions',()):
            self.requested.update(row['physical_sample'])
        self.by_id = {}
        self.hints = defaultdict(set)
        self.last = {}

    def add(self,r):
        if not r.get('contract_matches_current',True):
            return
        oid,owner=r['id'],r['member']
        if oid in self.requested:
            self.by_id[oid]=(r['scene'],owner)
        if not owner:
            return
        if r.get('decision',{} ) and r['decision'].get('final_owner_review'):
            self.hints[owner].add('final_owner_conflict')
        if r['kind']=='body':
            key=(r['scene'],owner)
            if self.last.get(key)==r['cue']:
                self.hints[owner].add('multiple_bodies_in_cue')
            self.last[key]=r['cue']

    def report(self):
        missing=self.truth.keys()-self.by_id.keys()
        if missing:
            raise ValueError(f'{len(missing)} truth observations are outside the current report selection.')
        totals=evaluate_identities([dict(observation=k,truth=t,scene=self.by_id[k][0],predicted=self.by_id[k][1])
                                    for k,t in self.truth.items()]) if self.truth else None
        mixed=defaultdict(set)
        for k,t in self.truth.items():
            if owner:=self.by_id[k][1]:
                mixed[owner].add(t)
        splits=[]
        for s in self.labels.get('splits',()):
            members=[self.by_id[i][1] for i in s['different_people'] if i in self.by_id and self.by_id[i][1]]
            splits.append(dict(identity=s['identity'], labelled=len(s['different_people']), assigned=len(members),
                               distinct_owners=len(set(members)), collision=len(set(members))<len(members)))
        exclusions=[dict(group=r['group'],scene=r['scene'],
                         current_owners=sorted({self.by_id[i][1] for i in r['physical_sample']
                                                if i in self.by_id and self.by_id[i][1]}))
                    for r in self.labels.get('observation_exclusions',())]
        return dict(truth_metrics=totals, mixed=[dict(identity=k,truth_count=len(v)) for k,v in sorted(mixed.items()) if len(v)>1],
                    builder_splits=splits,builder_exclusions=exclusions,
                    automatic_hints=[dict(identity=k,reasons=sorted(v)) for k,v in sorted(self.hints.items())])
