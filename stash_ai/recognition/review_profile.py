"""Measured timings, resource history, and per-observation Kim input diagnostics."""
from collections import Counter, deque
from contextlib import contextmanager, nullcontext
import json
import re
from time import perf_counter

from .fragmentation_records import code, key, numbers, numeric, obs, quality_record
from .inspection_runtime import check_cancelled


class Timeline:
    """Capture callbacks run under Capture.lock. Do not query the OS on the inference thread."""
    def __init__(self,limit=16384):
        self.started=perf_counter()
        self.samples=deque(maxlen=limit)
        self.models=deque(maxlen=limit)
        self.dropped=Counter()

    def add(self,kind,**event):
        rows=getattr(self,kind)
        if len(rows)==rows.maxlen:
            self.dropped[kind]+=1
        rows.append(dict(elapsed=perf_counter()-self.started,**event))

    def sample(self,gauges,active,failed):
        self.add('samples',gauges=gauges,active=dict.fromkeys(active,True),failed=failed)

    def finish(self,name,seconds,failed):
        if name.endswith(('_load','_unload','_restore','_park','_release','_evict','_offload')):
            self.add('models',stage={name:True},seconds=seconds,failed=failed)

    def snapshot(self,capture):
        return dict(samples=list(self.samples),models=list(self.models),dropped=dict(self.dropped),
                    stages={k:v.document() for k,v in capture.stages.items()})


@contextmanager
def sampling(enabled,config):
    from .profiling import file_profile
    if not enabled:
        yield
        return
    from .command_profile import collect
    current=file_profile.get()
    with (nullcontext(current) if current is not None else collect(config,'Recognition run')) as capture:
        with capture.lock:
            capture.review=Timeline()
        try:
            with capture.stage('Review capture',boundary=True):
                yield
        finally:
            with capture.lock:
                capture.review=None


def persist(database,run,variants=False):
    from .profiling import file_profile
    capture=file_profile.get()
    if getattr(capture,'review',None) is None:
        return
    with capture.probe_lock:
        capture.sample()
        with capture.lock:
            profile=capture.review.snapshot(capture)
    profile['body_variants_requested']=bool(variants)
    database.progress(run,'review_profile',profile)


def metrics(value):
    """No paths, per-scene strings, release metadata, exception messages or raw SQL."""
    if isinstance(value,dict):
        return {k:metrics(v) for k,v in value.items()
                if re.fullmatch(r'[A-Za-z][A-Za-z0-9_ .()+-]{0,95}',k.removeprefix('thread/')
                                .removeprefix('pixel_work/').removeprefix('pixel_wait/'))
                and not any(word in k.lower() for word in ('secret','password','token'))
                and not isinstance(v,str)}
    if isinstance(value,list):
        return [metrics(v) for v in value if not isinstance(v,str)]
    return value if numeric(value) else None


def profiles(archive,records,scans,origins):
    from .fragmentation_review import document
    wanted={r.get('rebuild') for r in scans.values()}|set(origins)
    result={}
    for run, in records.db.execute('SELECT id FROM runs'):
        token=key('r',run)
        if token not in wanted:
            continue
        check_cancelled()
        summary=json.loads(records.db.execute('SELECT summary FROM runs WHERE id=?',(run,)).fetchone()[0])
        entry={k:metrics(summary[k]) for k in ('pipeline_profile','rebuild_profile','counts','rejections',
            'cuda_batches','gpu_memory','vtt_prefetch','body_rejection_details') if k in summary}
        row=records.db.execute("SELECT data FROM progress WHERE run=? AND phase='review_profile'",(run,)).fetchone()
        entry['timeline']=metrics(json.loads(row[0])) if row else None
        result[token]=entry
    document(archive,'profile',dict(runs=result,interval_unit='seconds',
        scope='Host timings overlap. Timeline ends before profile publication. Memory is sampled. '
              'Device usage may include other processes. Missing sensors are unknown.'))
    linked={s.get('rebuild') for s in scans.values() if not s.get('superseded_since_run')}
    return dict(runs=len(result),timelines=sum(r['timeline'] is not None for r in result.values()),
                linked_activity=activity([result.get(token,{}) for token in linked]))


def activity(runs):
    """Only make a negative claim if every linked rebuild has a recorded counter."""
    counts=[r.get('counts') or {} for r in runs]
    def idle(field):
        return bool(counts) and all(c.get(field)==0 for c in counts)
    reused=bool(counts) and all(c.get('scenes_processed',0)>0 and
                                c['scenes_processed']==c.get('scenes_reused') for c in counts)
    requested={(r.get('timeline') or {}).get('body_variants_requested') for r in runs}
    return dict(all_scans_reused=reused, no_face_or_pose_jobs=idle('face_cues') and idle('pose_cues'),
                variants_requested=requested.pop() if len(requested)==1 else None)


def coverage(summary,scans):
    activity=summary['profiles']['linked_activity']
    traced=summary['inference']['counts'].get('cues',0)
    variants=summary['body_variants'].get('observations',0)
    total=sum(s['total'] for s in scans.values() if not s.get('superseded_since_run'))
    missing='no_new_inference' if activity['no_face_or_pose_jobs'] else 'unavailable'
    return dict(eligible_cues=total, traced_cues=traced, variant_observations=variants,
                inference=('partial' if traced<total else 'recorded') if traced else missing,
                variants='recorded' if variants else
                         'not_requested' if activity['variants_requested'] is False else missing)


def explain(quality,geometry,rejected,settings,source,kind):
    from .kim_policy import CAPS, CHANNELS, METHOD, measured, score
    from .kim_retry_outcomes import stages
    record=quality.get('kim_blur')
    record=record if isinstance(record,dict) else {}
    q=quality_record(quality)
    rf=q.get('rf_quality',{})
    policy_known='historical_unavailable' not in source
    required=settings.get('measure_kim_blur',False) if policy_known else None
    status=code(record.get('status'))
    cause=status
    if measured(record):
        cause='measured'
    elif not record:
        cause='disabled' if required is False else 'not_recorded'
    elif status=='measured':
        cause='unsupported_method' if record.get('method')!=METHOD else 'invalid_channels'
    elif status=='mask_unavailable':
        pose=geometry.get('pose_refinement') if isinstance(geometry,dict) else None
        pose=pose if isinstance(pose,dict) else {}
        if kind=='face':
            cause=q.get('visibility_failure') or 'face_support_missing'
        elif pose.get('mask_conflict'):
            cause='mask_conflict'
        else:
            cause=(rf.get('reason') or code(pose.get('reason'))
                   or ('foreground_unavailable' if rf.get('mask_valid') else 'mask_unavailable'))
    elif status=='empty_region' and record.get('region') in ('sam_mask','faceocc_mask','face_ellipse'):
        cause='empty_weighted_region'
    channels={k:score(record,k) for k in (*CHANNELS,'blur')}
    size=record.get('size')
    return dict(status=status,reason=cause or 'unknown',region=code(record.get('region')),
        input_size=size if isinstance(size,list) and len(size)==2 and all(numeric(v) for v in size) else None,
        measured=measured(record),channels=channels,
        missing=[k for k,v in channels.items() if v is None],required=required,source=source,
        caps=numbers(settings,CAPS) if policy_known else None,
        rejection=code(rejected),other_failures=[v for v in q.get('collection_failures',[]) if '_kim_' not in v],
        recovery=q.get('kim_recovery'),rf=rf,retry=q.get('rf_local_retry'),retry_skip=rf.get('kim_retry_skip'),
        attempts=list(stages(dict(kind=kind,quality=q,rejection=rejected))))


def kim(archive,records,scans):
    from .fragmentation_review import line
    totals=Counter()
    with archive.open('kim.jsonl','w',force_zip64=True) as out:
        for scene,scan in scans.items():
            if scan.get('superseded_since_run'):
                continue
            queries=[('face','SELECT id,cue,quality,geometry,rejected,? FROM observations WHERE scan=?',
                      (scan['policy_sha'],scan['id']))]
            if records.has_body:
                queries.append(('body','SELECT id,cue,quality,geometry,rejected,contract FROM body_observations '
                                'WHERE scan=?',(scan['id'],)))
            for kind,sql,params in queries:
                for oid,cue,raw,geometry,rejected,fingerprint in records.db.execute(sql+' ORDER BY cue,id',params):
                    check_cancelled()
                    policy,source=records.policies.resolve(kind,fingerprint)
                    q=json.loads(raw)
                    settings=policy.data['detection']
                    if kind=='body':
                        q=q.get('quality') or {}
                        settings=policy.data['sapiensid']['collection']
                    detail=explain(q,json.loads(geometry or '{}'),rejected,settings,source,kind)
                    totals[kind+'.'+detail['reason']]+=1
                    out.write(line(dict(scene=scene,cue=cue,kind=kind,observation=obs(oid),**detail)))
    return totals
