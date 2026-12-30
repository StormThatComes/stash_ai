"""Retained vector diagnostics. Only derived scalars leave this module."""
from collections import Counter, defaultdict
from hashlib import sha256
import json

import numpy as np

from .fragmentation_records import obs, person
from .inspection_runtime import check_cancelled
from .models import normalized_embedding
from .reference_roles import strict_sql
from .resource_errors import ResourceLimit


def samples(records, scans, kind, missing):
    db = records.db
    paired = db.execute('PRAGMA user_version').fetchone()[0] >= 19
    for scene, scan in scans.items():
        if scan.get('superseded_since_run'):
            continue
        if kind == 'face':
            sql = ('SELECT o.id,o.cue,m.person,o.embedding,o.dimensions,' + strict_sql() +
                   ' AS anchor FROM observations o LEFT JOIN members m ON m.observation=o.id '
                   'WHERE o.scan=? ORDER BY o.cue,o.id')
            for oid,cue,owner,raw,dims,anchor in db.execute(sql,(scan['id'],)):
                if raw is not None:
                    yield oid,scene,cue,owner,bool(anchor),'face',raw,dims
                else:
                    missing['face_without_feature'] += 1
            continue
        if records.has_body:
            extra = 'p.original,p.alternate' if paired else 'NULL,NULL'
            join = ' LEFT JOIN body_input_pairs p ON p.observation=b.id ' if paired else ' '
            sql = ("SELECT b.id,b.cue,m.person,m.role,b.embedding,b.quality,"+ extra +
                   " FROM body_observations b LEFT JOIN body_members m ON m.observation=b.id AND m.status='accepted'"
                   + join + "WHERE b.scan=? AND b.contract=? ORDER BY b.cue,b.id")
            for oid,cue,owner,role,raw,quality,digest,alt in db.execute(sql,(scan['id'],records.contract)):
                if raw is None:
                    missing['body_without_feature'] += 1
                    continue
                q = json.loads(quality).get('quality') or {}
                primary = q.get('embedding_foreground')
                domain = primary if primary in ('full','masked') else 'unknown'
                yield oid,scene,cue,owner,role=='anchor',domain,raw,4096
                if alt is None:
                    missing['no_alternate'] += 1
                elif digest != sha256(raw).digest():
                    missing['stale_alternate'] += 1
                else:
                    name = (q.get('foreground_probe') or {}).get('alternate')
                    domain = {'validated_mask':'masked','unshared_interior':'exclusive',
                              'full':'full'}.get(name,'alternate')
                    yield oid,scene,cue,owner,False,domain,alt,4096
        if records.associated:
            sql = ('SELECT o.id,o.cue,m.person,e.embedding FROM observations o '
                   'JOIN person_evidence e ON e.observation=o.id LEFT JOIN members m ON m.observation=o.id '
                   "WHERE o.scan=? AND e.contract=? AND e.status='ready' ORDER BY o.cue,o.id")
            for oid,cue,owner,raw in db.execute(sql,(scan['id'],records.associated)):
                if len(raw)<256 and raw.startswith(b'body:'):
                    # Resolve shared addresses, never fetch a crop.
                    raw = db.execute('SELECT embedding FROM body_observations WHERE id=? AND face=? AND scan=?',
                                     (raw[5:].decode(),oid,scan['id'])).fetchone()
                    if not raw or raw[0] is None:
                        missing['missing_body_projection'] += 1
                        continue
                    raw = raw[0]
                yield oid,scene,cue,owner,False,'associated',raw,4096


def rankings(values, i, rows, owners, gate, present):
    """Fixed-bank sensitivity, independent of production admission or the Builder labels."""
    result = []
    query = rows[i]
    for owner,indices in owners.items():
        cols = indices
        if owner in present.get((query['scene'],query['cue']), ()):
            cols = [j for j in indices if (rows[j]['scene'],rows[j]['cue']) != (query['scene'],query['cue'])]
        if not len(cols):
            continue
        scores = values[cols]
        mean = float(scores.mean(dtype=np.float64))
        low, high = int(scores.argmin()), int(scores.argmax())
        entry = dict(owner=owner, support=len(scores), mean=mean, minimum=float(scores[low]),
                     maximum=float(scores[high]), weakest=int(cols[low]), strongest=int(cols[high]))
        if len(scores)>1:
            for field, ix in (('without_weakest',low),('without_strongest',high)):
                entry[field] = (mean*len(scores)-float(scores[ix]))/(len(scores)-1)
            entry['crosses_gate'] = entry['without_strongest'] < gate <= entry['without_weakest']
        result.append(entry)
    result.sort(key=lambda r:(-r['mean'], r['owner']))
    return dict(row=i, ranking=result,
                margin=result[0]['mean']-result[1]['mean'] if len(result)>1 else None)


def write(archive, records, scans):
    from .fragmentation_review import document, line
    settings = records.config.data
    ram = settings['execution']['rebuild_memory_bytes']
    budget = settings['execution']['replay_snapshot_bytes']
    report = dict(layout='strict upper triangle in row order', dtype='<f4', diagonal=1,
                  ranking='mean cosine against selected current anchors excluding the query cue',
                  sensitivity='remove one extreme reference, fixed bank only', matrices={})
    for kind in ('face','body'):
        vectors, rows, missing = [], [], Counter()
        owners = defaultdict(list)
        present = defaultdict(set)
        used = 0
        for oid,scene,cue,owner,anchor,domain,blob,dims in samples(records,scans,kind,missing):
            check_cancelled()
            used += len(blob) + 768
            n = len(rows)+1
            if 2*used + 256*n > ram or 2*n*(n-1) > budget:
                raise ResourceLimit('Similarity matrix exceeds export budget. Select fewer scenes.')
            vec = normalized_embedding(np.frombuffer(blob,'<f4'),dims)
            if vectors and len(vec)!=len(vectors[0]):
                raise ValueError('Different feature dimensions within the same matrix.')
            owner = person(owner)
            if owner and anchor:
                owners[owner].append(len(rows))
                present[scene,cue].add(owner)
            rows.append(dict(observation=obs(oid),scene=scene,cue=cue,owner=owner,anchor=anchor,domain=domain))
            vectors.append(vec)
        n = len(rows)
        gate = (settings['recognition']['match_threshold'] if kind=='face' else
                settings['sapiensid']['matching']['person_threshold'])
        entry = report['matrices'][kind] = dict(rows=rows, count=n, missing=missing, sensitivity_gate=gate)
        if not n:
            continue
        budget -= 2*n*(n-1)
        features = np.stack(vectors)
        del vectors
        entry['file'] = 'similarity/'+kind+'.f32'
        entry['ranking'] = 'similarity/'+kind+'.jsonl'
        # Bound product memory to 64 rows. ZIP permits just one open writer.
        owners = {k:np.asarray(v,dtype=np.intp) for k,v in owners.items()}
        for ranking in (False,True):
            with archive.open(entry['ranking' if ranking else 'file'],'w',force_zip64=True) as out:
                selected = np.asarray(sorted(j for indices in owners.values() for j in indices), dtype=np.intp)
                if ranking:
                    refs = features[selected]
                for start in range(0,n,64):
                    check_cancelled()
                    block = features[start:start+64] @ (refs if ranking else features).T
                    for i, scores in enumerate(block,start):
                        if ranking:
                            values = np.empty(n, dtype=np.float32)
                            values[selected] = scores
                            out.write(line(rankings(values,i,rows,owners,gate,present)))
                        else:
                            out.write(scores[i+1:].astype('<f4',copy=False).tobytes())
        del features, refs
    document(archive,'similarity/index',report)
    return {name:m['count'] for name,m in report['matrices'].items()}
