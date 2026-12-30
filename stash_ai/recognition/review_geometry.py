"""All measured contact alternatives, joint attribution and adjacent cue graph."""
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import accumulate, combinations, product
from math import dist, floor, ceil

from .fragmentation_vtt import frames
from .inspection_runtime import check_cancelled


def iou(a,b):
    if not a or not b:
        return None
    size = lambda r:(r[2]-r[0])*(r[3]-r[1])
    area = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return area/(size(a)+size(b)-area)


class Region:
    def __init__(self,body):
        self.box = body.get('box')
        runs = body['mask'].get('runs') or []
        self.end = list(accumulate(runs))
        self.areas = list(accumulate((n if i%2 else 0 for i,n in enumerate(runs)),initial=0))

    def hits(self,points):
        for point in points:
            if not self.end or point is None:
                yield None
                continue
            l,t,r,b = self.box
            x,y = map(floor,point)
            yield bool(l<=x<r and t<=y<b and bisect_right(self.end,(y-t)*(r-l)+x-l)%2)

    def area(self,i):
        n = bisect_right(self.end,i)
        return self.areas[n] + (i-self.end[n-1] if n%2 else 0)

    def fraction(self,box):
        if not (box and self.end):
            return None
        l,t,r,b = self.box
        x,y,u,v = floor(box[0]),floor(box[1]),ceil(box[2]),ceil(box[3])
        if max(x,l)>=min(r,u):
            return 0.
        pixels = 0
        for row in range(max(y,t),min(v,b)):
            offset = (row-t)*(r-l)-l
            pixels += self.area(offset+min(r,u))-self.area(offset+max(x,l))
        return pixels/((u-x)*(v-y))


def relations(frame):
    bodies = [b for b in frame['bodies'] if not b.get('historical')]
    masks = [(b.get('id') or 'linked-'+b['face'],Region(b)) for b in bodies]
    joints, links = [], []
    for body,(oid,region) in zip(bodies,masks):
        points = body.get('keypoints',[None]*17)
        joints.append(dict(pose=oid, masks={k:list(mask.hits(points)) for k,mask in masks}))
        for face in frame['faces']:
            box = face.get('box')
            nose = points[0]
            landmarks = face.get('landmarks') or [None]*5
            links.append(dict(face=face['id'], pose=oid, selected=face['id']==body.get('face'),
                              face_in_mask=region.fraction(box), landmarks=list(region.hits(landmarks)),
                              nose_error=dist(nose,landmarks[2]) if nose and landmarks[2] else None,
                              box_iou=iou(box,body.get('box'))))
    return dict(joints=joints, face_pose=links)


def temporal(before, frame):
    for kind in ('faces','bodies'):
        for a,b in product(before[kind],frame[kind]):
            if not a.get('id') or not b.get('id') or a.get('historical') or b.get('historical'):
                continue
            distances = [dist(p,q) for p,q in zip(a.get('keypoints',[]), b.get('keypoints',[])) if p and q]
            yield dict(source=a['id'], target=b['id'], gap=frame['cue']-before['cue'],
                       box_iou=iou(a.get('box'),b.get('box')), shared_points=len(distances),
                       mean_displacement=sum(distances)/len(distances) if distances else None,
                       same_owner=a['member']==b['member'] if a.get('member') and b.get('member') else None)


def write(archive,records,scans):
    from .fragmentation_review import line
    totals = Counter()
    has_masks = records.db.execute("SELECT 1 FROM sqlite_master WHERE name='body_quality_masks'").fetchone()
    with archive.open('relations.jsonl','w',force_zip64=True) as out:
        for scene,scan in scans.items():
            if scan.get('superseded_since_run'):
                continue
            previous = None
            for frame in frames(records,scan,{},set(),has_masks):
                check_cancelled()
                entry = relations(frame)
                entry.update(scene=scene,cue=frame['cue'],seconds=frame['seconds'],temporal=[])
                if previous and previous['cue']<frame['cue'] and previous['seconds']<frame['seconds']:
                    entry['temporal'] = list(temporal(previous,frame))
                if frame['bodies'] or frame['faces']:
                    previous = frame
                for field in ('temporal','face_pose','joints'):
                    totals[field] += len(entry[field])
                out.write(line(entry))
    return totals


class Impact:
    """Single-observation counterfactual for physical conflicts in labelled groups."""
    def __init__(self):
        self.counts = Counter()
        self.by_cue = defaultdict(lambda:defaultdict(set))

    def add(self,r):
        if r['member'] and r.get('contract_matches_current',True):
            self.counts[r['member']] += 1
            if (r.get('decision') or {}).get('reason') != 'contact_face_attachment':
                self.by_cue[r['scene'],r['cue']][r['member']].add(r['id'])

    def results(self,labels):
        group = {m['identity']:g['index'] for g in labels['groups'] for m in g['members']}
        clashes = Counter()
        for owners in self.by_cue.values():
            clashes.update(combinations(sorted(owners),2))
        for (scene,cue),owners in self.by_cue.items():
            for a,b in combinations(sorted(owners),2):
                for left,right in ((a,b),(b,a)):
                    if len(owners[left])==1:
                        yield dict(scene=scene,cue=cue,observation=next(iter(owners[left])),owner=left,
                                   rival=right, same_goal=group[a]==group[b] if a in group and b in group else None,
                                   remaining_shared_cues=clashes[a,b]-1,
                                   remaining_assignments=self.counts[left]-1)
