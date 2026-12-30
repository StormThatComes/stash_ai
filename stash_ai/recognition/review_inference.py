"""Observe real cue jobs without enabling Tuner probes or changing cache policy."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
import json
import math
import re
import weakref

from .detection_phases import History, Person
from .fragmentation_records import key
from .inspection_runtime import check_cancelled

_current = ContextVar('review_inference', default=None)
PREFIX = 'review_inference_'
FIELDS = frozenset('width height omitted events masks stage people label bounds points raw_points '
    'scores probabilities states point_reasons alignment positive negative rejected note mask mesh '
    'projection limb_gaps score_kind probability_kind triangles silhouette shape runs elapsed '
    'budget requested before admitted after reason'.split())


def project(value):
    """Only numeric geometry and short diagnostic labels. Never serialize images or bytes."""
    if isinstance(value, dict):
        return {k: project(v) for k,v in value.items() if k in FIELDS}
    if isinstance(value, (tuple,list)):
        return [project(v) for v in value]
    if isinstance(value, str):
        if (re.fullmatch(r'[\w ,.|°·:;=()%+<>/\-\[\]→×−]{1,480}',value)
                and not re.search(r'://|[/\\]\w|(?:token|secret|password)\s*[=:]',value,re.I)):
            return value
        return None
    if hasattr(value, 'item') and getattr(value, 'ndim', None)==0:
        value=value.item()
    return value if type(value) in (float,bool,int) and math.isfinite(value) else None


class Trace(History):
    def __init__(self,image,backend,limit):
        self.limit=limit
        self.jobs=[]
        super().__init__(image,backend)

    def save(self,title,people):
        if self.bytes>=self.limit:
            self.omitted+=1
            return
        super().save(title,people)

    def admission(self,stage,amount,before):
        if len(self.jobs)>=1024:
            self.omitted+=1
            return
        self.jobs.append((len(self.phases),dict(budget=stage,requested=amount,before=before,
            admitted=amount<=before,after=before-amount if amount<=before else before,
            reason=None if amount<=before else 'shared_retry_budget')))

    def change(self,index,attempt,variant,step,pixels,score,reason=None):
        import numpy as np
        if self.omitted:
            self.omitted+=1
            return
        old=self.people
        row=Person(f'P{index}',(0,0,*self.image.size),rejected=bool(reason),
                   note=f'score={score:.6f} | {reason or step}',
                   mask=(pixels.shape,np.packbits(pixels,axis=None).tobytes()))
        self.save(f'Mask attempt {attempt} candidate {variant} | {step}',[row])
        self.people=old

    def result(self):
        import numpy as np
        ids={}
        masks=[]

        def mask(packed):
            if packed is None:
                return None
            if packed not in ids:
                shape,bits=packed
                pixels=np.unpackbits(np.frombuffer(bits,np.uint8),count=math.prod(shape))
                changes=np.flatnonzero(pixels[1:]!=pixels[:-1])+1
                runs=np.diff(changes,prepend=0,append=len(pixels)).tolist()
                ids[packed]=len(masks)
                masks.append(dict(shape=shape,runs=([0] if pixels[0] else [])+runs))
            return ids[packed]

        def person(p):
            row={k:v for k,v in vars(p).items() if k not in ('mask','projection','mesh')
                 and v is not None and not (isinstance(v,tuple) and not v)}
            row.update(mask=mask(p.mask),projection=mask(p.projection))
            if p.mesh is not None:
                data,shape,bits=p.mesh
                row['mesh']=dict(triangles=np.frombuffer(data,np.float32).reshape(-1,3,2).tolist(),
                                 silhouette=mask((shape,bits)))
            return row

        events=[dict(stage=s.title,elapsed=s.timing.total_seconds,people=[person(p) for p in s.people])
                for s in self.phases[1:]]
        for index,job in reversed(self.jobs):
            events.insert(max(0,index-1),job)
        return project(dict(width=self.image.width,height=self.image.height,omitted=self.omitted,
                            events=events,masks=masks))


@contextmanager
def recording(enabled,database,run,config,*,variants=False):
    token=_current.set((database,run,config,variants) if enabled or variants else None)
    try:
        yield
    finally:
        _current.reset(token)


def variant_context():
    state=_current.get()
    return state if state and state[3] else None


@contextmanager
def observe(frames):
    context=_current.get()
    if context is None:
        yield
        return
    database,run,config,_=context
    frames=list(frames)
    limit=min(8*1024**2,config.data['execution']['scan_queue_bytes']//max(1,len(frames))//4)
    attached=[]
    try:
        for scan,cue,image in frames:
            if getattr(image,'_review_phases',None) is None:
                trace=Trace(image,config.data['sapiensid']['pose']['backend'],limit)
                image._review_phases=trace
                attached.append((scan,cue,image,trace))
                budget=getattr(image,'_recognition_retry_budget',None)
                if budget is not None:
                    budget.review=weakref.ref(trace)
        yield
        for scan,cue,image,trace in attached:
            database.progress(run,PREFIX+key('s',scan)+'_'+str(cue),trace.result())
    finally:
        for _,_,image,trace in attached:
            del image._review_phases
            trace.image=None


def write(archive,records,scans):
    from .fragmentation_review import line
    selected={key('s',s['id']):(k,s.get('rebuild')) for k,s in scans.items() if not s.get('superseded_since_run')}
    counts=Counter()
    seen=set()
    origins=set()
    # Reuse an earlier capture only for the identical immutable scan and cue.
    with archive.open('inference.jsonl','w',force_zip64=True) as out:
        for run, in records.db.execute('SELECT id FROM runs ORDER BY started DESC'):
            for phase, in records.db.execute('SELECT phase FROM progress WHERE run=? AND phase GLOB ?',(run,PREFIX+'*')):
                check_cancelled()
                token,_,cue=phase[len(PREFIX):].partition('_')
                if token not in selected or not cue.isdecimal() or phase in seen:
                    continue
                seen.add(phase)
                scene,linked=selected[token]
                data,=records.db.execute('SELECT data FROM progress WHERE run=? AND phase=?',(run,phase)).fetchone()
                row=project(json.loads(data))
                origin=key('r',run)
                origins.add(origin)
                counts['cues']+=1
                counts['different_run']+=origin!=linked
                counts['omitted_events']+=row['omitted']
                counts['empty']+=not row['events']
                out.write(line(dict(scene=scene,cue=int(cue),origin=origin,same_run=origin==linked,**row)))
    return dict(counts=counts,runs=sorted(origins),status='recorded' if seen else 'unavailable',
                masks='row-major background-first alternating lengths, indexed from zero',
                triangles='screen xy, representative subset, at most 6000 per fit')
