"""Compare two Builder snapshots against the older labels without reading any replay vectors."""
from collections import Counter, defaultdict, namedtuple
from itertools import combinations
import json
from zipfile import BadZipFile, ZipFile, ZIP_DEFLATED

from .inspection_runtime import check_cancelled
from .review_locations import Addresses, location, measurement_change

Sample=namedtuple('Sample','scene cue kind owner kim anchor loc frame')
FIELDS=('scenes','groups','fragmented_groups','excess_fragments')


def read(z,name):
    if z.namelist().count(name)!=1 or z.getinfo(name).file_size>128*1024**2:
        raise ValueError('Missing, duplicate or oversized report manifest.')
    return json.loads(z.read(name))


class Snapshot:
    def __init__(self,path):
        self.by_id={}
        self.locators=Addresses()
        self.by_loc={}
        self.counts=Counter()
        self.scenes={}
        self.members=defaultdict(set)
        self.covered=set()
        with ZipFile(path) as z:
            self.summary=read(z,'summary.json')
            if self.summary['kind']!='recognition_fragmentation_review' or self.summary['format']!=1:
                raise ValueError('Expected a fragmentation report.')
            self.goals=read(z,'goals.json')
            self.effective=read(z,'effective.json').get('current') if 'effective.json' in z.namelist() else None
            self.incomplete=0
            for scene in read(z,'scenes.json'):
                if not scene.get('complete') or scene.get('superseded_since_run'):
                    self.incomplete+=1
                else:
                    self.scenes[scene['scene']]=(scene.get('scan'),scene.get('total'))
            if z.namelist().count('observations.jsonl')!=1:
                raise ValueError('Expected a single observation file.')
            with z.open('observations.jsonl') as stream:
                while line:=stream.readline(8*1024**2+1):
                    check_cancelled()
                    if len(line)>8*1024**2:
                        raise ValueError('Oversized observation in comparison.')
                    row=json.loads(line)
                    scene=row['scene']
                    if scene not in self.scenes or not row.get('contract_matches_current',True):
                        continue
                    if row['id'] in self.by_id:
                        raise ValueError('Ambiguous observation ID.')
                    loc=location(row)
                    self.locators.add(row,loc)
                    anchor=row.get('strict_authority') or (row.get('decision') or {}).get('role')=='anchor'
                    sample=Sample(scene,row['cue'],row['kind'],row.get('member'),
                                  (row.get('quality') or {}).get('kim'),bool(anchor),loc,
                                  (row.get('control') or {}).get('frame'))
                    self.by_id[row['id']]=sample
                    if loc:
                        self.by_loc[loc]=sample if loc not in self.by_loc else None
                    if sample.owner:
                        self.members[scene].add(sample.owner)
                        self.covered.add((scene,sample.cue))
                        self.counts[sample.kind]+=1

    def metrics(self):
        return dict({k:self.summary[k] for k in FIELDS if type(self.summary.get(k)) is int},
            covered_cues=len(self.covered),assigned_faces=self.counts['face'],assigned_bodies=self.counts['body'],
            observations=len(self.by_id),incomplete=self.incomplete)

    def match(self,oid,old,new):
        if old.scene not in new.scenes:
            return None,'missing_scene'
        old_scan=self.scenes[old.scene][0]
        if old_scan and old_scan==new.scenes[old.scene][0] and oid in new.by_id:
            candidate=new.by_id[oid]
            if old[:3]==candidate[:3] and old.frame==candidate.frame and old.loc==candidate.loc:
                return candidate,'same_scan'
        if not old.loc or self.by_loc.get(old.loc) is None:
            return None,'ambiguous_source'
        dest=new.locators.resolve(self.locators.freeze(old.loc),new.by_loc)
        if dest not in new.by_loc:
            return None,'missing'
        result=new.by_loc[dest]
        if not result:
            return None,'ambiguous_target'
        if old.kind=='face' and (not old.frame or old.frame!=result.frame):
            return None,'unverified_frame'
        return result,'rebound'


def compare(before,after):
    a,b=Snapshot(before),Snapshot(after)
    same_scenes=(not a.incomplete and not b.incomplete and bool(a.scenes) and
        {k:v[1] for k,v in a.scenes.items()}=={k:v[1] for k,v in b.scenes.items()})
    goals=a.goals
    labels={m['identity']:g['index'] for g in goals['groups'] for m in g['members']}
    if len(labels)!=sum(len(g['members']) for g in goals['groups']):
        raise ValueError('A baseline fragment has multiple labels.')
    restricted={(x['group'],x['scene']) for x in goals.get('scene_exclusions',[])}
    held={i for k in ('observation_exclusions','positive_observations') for x in goals.get(k,[])
          for i in x.get('physical_sample') or x['requested']}
    alignment,availability,changes=Counter(),Counter(),Counter()
    targets={}
    owners,anchors,kept,by_label,reverse=(defaultdict(set) for _ in range(5))
    for oid,old in a.by_id.items():
        check_cancelled()
        new,status=a.match(oid,old,b)
        alignment[status]+=1
        if new:
            availability[measurement_change(old.kim,new.kim)]+=1
        owner=None
        if new and new.kim==old.kim:
            owner=new.owner
            targets[oid]=owner
            changes[('assigned' if old.owner else 'unassigned')+'_to_'+('assigned' if owner else 'unassigned')]+=1
        else:
            changes['unverified']+=1
        group=labels.get(old.owner)
        if group is None or oid in held or (group,old.scene) in restricted:
            continue
        if old.anchor:
            anchors[old.owner].add((old.scene,old.cue))
        if owner:
            owners[old.owner].add(owner)
            by_label[group].add(owner)
            reverse[owner].add(group)
            if old.anchor:
                kept[old.owner].add((old.scene,old.cue))

    policy=goals.get('policy') or {}
    required=max(2,policy.get('minimum_core_support',2))
    keep=max(.8,1-policy.get('core_outlier_fraction',.2))
    mapped={source:next(iter(dest)) for source,dest in owners.items()
            if len(dest)==1 and len(kept[source])>=max(required,len(anchors[source])*keep)}
    controls=defaultdict(Counter)
    for left,right in combinations(labels,2):
        check_cancelled()
        same=labels[left]==labels[right]
        result=('unverified' if left not in mapped or right not in mapped else
                'pass' if (mapped[left]==mapped[right])==same else 'fail')
        controls['same_person_goal' if same else 'different_group_control'][result]+=1

    def outcome(ids,test):
        if not ids or any(i not in targets for i in ids):
            return 'unverified'
        values=[targets[i] for i in ids]
        if not all(values):
            return 'abstained'
        return 'pass' if test(values) else 'fail'

    for name in ('observation_exclusions','positive_observations'):
        for item in goals.get(name,[]):
            group=item['group']
            result=outcome(item.get('physical_sample') or item['requested'],
                lambda values:all((reverse[v]=={group} if name=='positive_observations' else
                                   group not in reverse[v]) for v in values))
            if result=='pass' and (not by_label[group] or any(len(reverse[targets[i]])!=1
                    for i in item.get('physical_sample') or item['requested'])):
                result='unverified'
            controls[name][result]+=1
    for item in goals.get('splits',[]):
        controls['splits'][outcome(item['different_people'],lambda v:len(v)==len(set(v)))] += 1
    for item in goals.get('physical_pairs',[]):
        controls['physical_pairs'][outcome([item['face'],item['body']],lambda v:v[0]==v[1])] += 1
    for group,scene in restricted:
        status=('unverified' if not by_label[group] or scene not in b.scenes else
                'fail' if by_label[group]&b.members[scene] else 'pass')
        controls['scene_exclusions'][status]+=1
    for cast in goals.get('complete_cast',[]):
        scene=cast['scene']
        status=('unverified' if scene not in b.scenes else
                'fail' if len(b.members[scene])>cast['maximum'] else 'pass')
        controls['cast_limit'][status]+=1

    def plan(snapshot):
        return sorted(sorted(p for m in g['members']+g.get('excluded_members',[]) for p in m['requested_performers'])
                      for g in snapshot.goals['groups'])
    left,right=a.metrics(),b.metrics()
    same_groups=plan(a)==plan(b)
    delta={k:right[k]-left[k] for k in left.keys() & right.keys()
           if same_scenes and (same_groups or k not in ('groups','excess_fragments','fragmented_groups'))}
    return dict(baseline=left,current=right,delta=delta,same_complete_scenes=same_scenes,same_group_plan=same_groups,
        policy_changes={k:a.summary.get(k)!=b.summary.get(k) for k in ('face_policy','body_policy')},
        effective_changed=a.effective!=b.effective if a.effective and b.effective else None,
        alignment=alignment,kim=availability,assignments=changes,baseline_controls=dict(controls),
        mixed_owners=sum(len(groups)>1 for groups in reverse.values()),
        fragmented_sources=sum(len(owners[s])>1 for s in labels),unresolved_sources=len(labels)-len(mapped),
        interpretation='Original labels, all group pairs. Missing or changed Kim evidence cannot certify a match. '
            'Abstentions are not corrections. Deltas require complete equal scene coverage.')


def append(previous,current):
    from .fragmentation_review import document
    try:
        result=compare(previous,current)
    except (BadZipFile,KeyError,TypeError,IndexError,json.JSONDecodeError) as error:
        raise ValueError('Cannot compare this file. Select a valid Builder report ZIP.') from error
    with ZipFile(current,'a',compression=ZIP_DEFLATED) as z:
        document(z,'comparison',result)
    return result
