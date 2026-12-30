"""Opt-in observation checkpoints at actual identity stage boundaries."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
import json

from .fragmentation_records import obs, person, code, key, numbers
from .inspection_runtime import check_cancelled
from .reference_roles import latest_candidate_rowid

_active=ContextVar('review_history',default=None)


def phase(name,db):
    trace=_active.get()
    if trace is not None:
        trace.capture(name,db)


def rows(db,scan,body):
    sql=("SELECT b.id,m.person,m.status,m.role,m.proof FROM body_observations b "
         "LEFT JOIN body_members m ON m.observation=b.id WHERE b.scan=?" if body else
         "SELECT o.id,m.person,c.status,json_extract(c.payload,'$.reference_role'),c.payload "
         "FROM observations o LEFT JOIN members m ON m.observation=o.id LEFT JOIN candidates c ON c.rowid="+
         latest_candidate_rowid('o.id')+" WHERE o.scan=?")
    return db.execute(sql,(scan,))


def aliases(db,owners,token=obs):
    """Include original body cores and strict reference provenance, not publication metadata."""
    from .database import encoded
    for source,target,status,raw in db.execute(
            "SELECT source,target,status,evidence FROM identity_merges WHERE "
            "target IN (SELECT value FROM json_each(?)) OR source IN (SELECT value FROM json_each(?)) "
            "ORDER BY created,source",(encoded(sorted(owners)),)*2):
        proof=json.loads(raw)
        entry=dict(source=person(source),target=person(target),status=code(status),route=code(proof.get('route')))
        for name, mapping in (('cores',proof.get('cores')),('faces',proof.get('face_witnesses')),
                              ('references',(proof.get('strict_consensus') or {}).get('references'))):
            if isinstance(mapping,dict):
                entry[name]={person(k):[token(o) for o in ids if isinstance(o,str)]
                             for k,ids in mapping.items() if isinstance(ids,list)}
        yield entry


class History:
    def __init__(self,selected,limit,token=obs):
        self.selected=selected
        self.limit=limit
        self.token=token
        self.stages=[]
        self.truncated=False
        self.used=0
        self.previous={}

    def capture(self,name,db):
        if self.truncated:
            return
        from .decision_contexts import unpack
        has_body=db.execute("SELECT 1 FROM sqlite_master WHERE name='body_members'").fetchone()
        stage=dict(stage=name,scans={})
        for item in self.selected:
            check_cancelled()
            scan=item['scan']
            if not db.execute('SELECT 1 FROM scans WHERE id=?',(scan,)).fetchone():
                continue
            owners=set()
            content=[]
            evidence=[]
            for body in ([False,True] if has_body else [False]):
                for oid,owner,status,role,raw in rows(db,scan,body):
                    payload=(json.loads if body else lambda x:unpack(db,x))(raw or '{}')
                    stamp=key('d',raw or '{}')
                    if self.previous.get(oid)!=stamp:
                        detail=provenance(db,payload,self.token,body=body)
                        if oid in self.previous or payload:
                            evidence.append(dict(observation=self.token(oid),**detail))
                            self.used+=512+5*len(json.dumps(detail))
                        self.previous[oid]=stamp
                    if owner:
                        owners.add(owner)
                    content.append([self.token(oid),person(owner),code(status),code(role),code(payload.get('reason'))])
                    self.used+=512
                    if self.used>self.limit:
                        self.truncated=True
                        return
            edges=list(aliases(db,owners,self.token)) if owners else []
            self.used+=len(json.dumps(edges))*4
            if self.used>self.limit:
                self.truncated=True
                return
            stage['scans'][key('s',scan)]=dict(assignments=content,aliases=edges,evidence_changes=evidence)
        self.stages.append(stage)

    @contextmanager
    def track(self,db):
        from .replay_intervention import observe
        token=_active.set(self)
        try:
            self.capture('input',db)
            with observe(self.capture):
                yield
            self.capture('final',db)
        finally:
            _active.reset(token)


@contextmanager
def recording(enabled,database,run,selected,config):
    if not enabled or not selected:
        yield
        return
    trace=History(selected, config.data['execution']['rebuild_memory_bytes']//4)
    with trace.track(database.connection):
        yield
    for item in selected:
        scan=key('s',item['scan'])
        stages=[dict(stage=s['stage'],**s['scans'][scan]) for s in trace.stages if scan in s['scans']]
        database.progress(run,'review_history_'+scan,dict(truncated=trace.truncated,stages=stages))


def safe(value):
    """A retained diagnostic cannot inject free-form text into a new ZIP."""
    if isinstance(value,list):
        return [safe(v) for v in value]
    if isinstance(value,dict):
        return {k:safe(v) for k,v in value.items() if code(k)}
    if type(value) in (bool,int,float):
        return value
    return code(value)


def provenance(db,payload,token=obs,*,body=False):
    from .body_attempts import terminal
    from .assignment_explanation import FACE_PROOF, references
    from .fragmentation_records import comparison
    def support(proof):
        if not proof:
            return []
        return [dict(kind=code(r['kind']),observation=token(r['observation']),
                     role=code(r['label'].lower().replace(' ','_')))
                for r in references(proof,'body' if body else 'face')]
    routes={}
    for name in sorted(set(FACE_PROOF.values()) | {'global_view_merge','same_scene_merge','global_merge',
                       'body_merge_origin','strict_partition','final_subcomponent_merge','cohort_resolution'}):
        item=payload.get(name)
        if not isinstance(item,dict):
            continue
        evidence=dict(candidate=person(item.get('identity') or item.get('person') or item.get('target')),
                      original=person(item.get('source')),frozen=item.get('frozen') is True)
        for field in ('medoids','scoring_references','support_ids','witness_ids'):
            if isinstance(item.get(field),list):
                evidence[field]=[token(v) for v in item[field] if isinstance(v,str)]
        evidence.update(references=support(item),measurements=comparison(item))
        routes[name]=evidence
    attempts=[]
    current=terminal(payload) if body else payload
    for item in [*current.get('previous_attempts',()),current]:
        if not isinstance(item,dict):
            continue
        attempts.append(dict(owner=person(item.get('person')),reason=code(item.get('reason')),
            references=support(item),measurements=comparison(item),
            candidate=person(item.get('candidate_owner')),query_owner=person(item.get('query_owner')),
            rival=person(item.get('rival')),status=code(item.get('status')),
            witnesses=[token(v) for v in item.get('witness_ids') or () if isinstance(v,str)],
            **numbers(item,('score','minimum','runner','required_margin','threshold','independent_support'))))
    ranking=[dict(owner=person(r.get('owner')),**numbers(r,('score','minimum','support')))
             for r in payload.get('owner_ranking') or () if isinstance(r,dict)]
    addresses=payload.get('compared_references')
    compared=[token(v) for v in addresses if isinstance(v,str)] if isinstance(addresses,list) else []
    selected=payload.get('reference_selected')
    return dict(routes=routes,attempts=attempts,prior_reason=code(payload.get('prior_reason')),ranking=ranking,
                reference_selected=selected if type(selected) is bool else None,compared=compared)


def write(archive,records,scans,catalogue=None):
    from .decision_contexts import unpack
    from .fragmentation_review import line
    db=records.db
    runs={key('r',r[0]):r[0] for r in db.execute('SELECT id FROM runs')}
    coverage=Counter()
    outside={}
    by_reference={}
    for owner,bank in (catalogue or {}).items():
        addresses=set(bank['strict'])
        for view in bank['views']:
            addresses.add(view['medoid'])
            addresses.update(view['witnesses'])
        outside[owner]=addresses
        for address in addresses:
            by_reference.setdefault(address,[]).append(owner)
    owners=set()
    with archive.open('decisions.jsonl','w',force_zip64=True) as out:
        for scene,scan in scans.items():
            if scan.get('superseded_since_run'):
                continue
            token=key('s',scan['id'])
            row=db.execute('SELECT data FROM progress WHERE run=? AND phase=?',
                           (runs.get(scan.get('rebuild')),'review_history_'+token)).fetchone()
            status='unavailable'
            if row:
                history=json.loads(row[0])
                status='truncated' if history['truncated'] else 'recorded'
                for step in history['stages']:
                    out.write(line(dict(scene=scene,kind='checkpoint',**safe(step))))
            coverage[status]+=1
            for body in ([False,True] if records.has_body else [False]):
                for oid,owner,state,role,raw in rows(db,scan['id'],body):
                    check_cancelled()
                    address=obs(oid)
                    for bank in by_reference.get(address,()):
                        outside[bank].discard(address)
                    if owner:
                        owners.add(owner)
                    payload=(json.loads if body else lambda x:unpack(db,x))(raw or '{}')
                    out.write(line(dict(scene=scene,kind='current',observation=obs(oid),
                                        owner=person(owner),role=code(role),status=code(state),
                                        **provenance(db,payload,body=body))))
        for link in aliases(db,owners):
            out.write(line(dict(kind='alias',**link)))
    omitted={k:sorted(v) for k,v in outside.items() if v}
    return dict(scenes=coverage,external_labelled_references=omitted,
                evidence='Full first checkpoint then changed proofs by observation',
                columns=['observation','owner','status','role','reason'])
