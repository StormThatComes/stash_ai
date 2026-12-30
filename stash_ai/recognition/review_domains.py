"""Optional same-pose SapiensID input controls, isolated from production features."""
from collections import Counter
from itertools import combinations
import json

from .fragmentation_records import key, obs, numeric
from .inspection_runtime import check_cancelled
from .models import body_embedding
from .profiling import pipeline_count, pipeline_timing

PREFIX='review_domains_'
DOMAINS=('full','masked','exclusive')


def prepare(pipeline,image,value,person,people,masks,metadata,resize):
    from .body_probe import interior
    from .person_geometry import encoder_crop
    from .sapiensid_v1 import prepare_person_input
    if value is None:
        return
    bounds,points,*primary=value
    valid=masks.get(id(person)) is not None
    masked=person.get('pose_refinement',{}).get('overlap_mask') if valid else None
    exclusive=interior(person,people,masks,points) if valid else None
    vectors=metadata['_review_vectors']={}
    # Nothing goes through the production probe queue. In particular these
    # challenge inputs cannot change batch composition for an enforcement gate.
    for domain,mask in zip(DOMAINS,(None,masked,exclusive)):
        if domain!='full' and not mask:
            continue
        if mask==(primary[0] if primary else None):
            vectors[domain]='primary'
            continue
        with pipeline_timing('review_body_prepare'), encoder_crop(image,bounds,mask) as crop:
            prepared=prepare_person_input(crop,points,resize)
        if pipeline.deferred is not None:
            vectors[domain],=pipeline.deferred.stage([prepared])
        else:
            vectors[domain]=encode(pipeline,prepared)


def encode(pipeline,prepared):
    with pipeline_timing('review_body_embedding'):
        result,=pipeline.model.embed_inputs([prepared])
        pipeline_count('review_body_extra_inputs')
        return body_embedding(result)


def restore(work,rows):
    """Only reopen the encoder during the deferred encoder pass."""
    for _,meta,_,_ in rows:
        vectors=meta.get('_review_vectors',{})
        for name,value in vectors.items():
            if type(value) is int:
                import torch
                _,arrays=work.spool.read(value)
                vectors[name]=encode(work.pipeline,tuple(torch.from_numpy(a) for a in arrays))


def resolve(rows,context):
    if not context:
        return
    database,run,_,_=context
    variants={}
    for oid,meta,primary,_ in rows:
        values=meta.pop('_review_vectors',None)
        if values is None:
            continue
        body=meta['_body']
        phase=PREFIX+key('s',body['scan'])+'_'+str(body['cue'])
        variants[obs(oid)]={k:body_embedding(primary if isinstance(v,str) else v) for k,v in values.items()}
    if not variants:
        return
    results=[]
    for oid,vectors in variants.items():
        scores={a+'_'+b:float(vectors[a]@vectors[b]) for a,b in combinations(DOMAINS,2)
                if a in vectors and b in vectors}
        rivals={name:max((float(v@other[name]) for peer,other in variants.items()
                         if peer!=oid and name in other),default=None) for name,v in vectors.items()}
        results.append(dict(observation=oid,available=list(vectors),cosines=scores,nearest_peer=rivals))
    database.progress(run,phase,dict(rows=results))


def write(archive,records,scans):
    from .fragmentation_review import line
    totals=Counter()
    selected={key('s',s['id']):(k,s['id']) for k,s in scans.items() if not s.get('superseded_since_run')}
    seen=set()
    with archive.open('body-variants.jsonl','w',force_zip64=True) as out:
        if not records.has_body:
            return totals
        for run, in records.db.execute('SELECT id FROM runs ORDER BY started DESC'):
            for phase, in records.db.execute('SELECT phase FROM progress WHERE run=? AND phase GLOB ?',(run,PREFIX+'*')):
                check_cancelled()
                token,_,cue=phase[len(PREFIX):].partition('_')
                if token not in selected or not cue.isdecimal() or phase in seen:
                    continue
                seen.add(phase)
                scene,scan=selected[token]
                current={obs(r[0]) for r in records.db.execute('SELECT id FROM body_observations '
                         'WHERE scan=? AND contract=? AND cue=?',(scan,records.contract,int(cue)))}
                data,=records.db.execute('SELECT data FROM progress WHERE run=? AND phase=?',(run,phase)).fetchone()
                for row in json.loads(data)['rows']:
                    if row.get('observation') not in current:
                        continue
                    available=[k for k in DOMAINS if k in row['available']]
                    totals['observations']+=1
                    totals.update(available)
                    def scores(field,keys):
                        return {k:row[field][k] for k in keys if numeric(row[field].get(k))}
                    out.write(line(dict(scene=scene,cue=int(cue),origin=key('r',run),observation=row['observation'],
                        available=available,missing=[k for k in DOMAINS if k not in available],
                        cosines=scores('cosines',[a+'_'+b for a,b in combinations(available,2)]),
                        nearest_peer=scores('nearest_peer',available))))
    return totals
