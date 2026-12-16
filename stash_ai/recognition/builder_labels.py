"""Rebind draft labels only after an exact, unique physical sample match."""
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
import json

from .body_reports import observation_contract
from .inspection_policy import selection
from .inspection_runtime import open_readonly


def _digest(quality, crop):
    q = json.loads(quality)
    q = q.get('quality', q)
    return (q.get('source_pixel_digest') or q.get('pixel_digest') or q.get('evidence_pixel_sha256')
            or q.get('evidence_crop_sha256') or (sha256(crop).hexdigest() if crop else None))


def samples(db, catalogue, scene, cue):
    """Include the linked counterpart so a changed face link invalidates either label."""
    contract = observation_contract(db, catalogue.config)
    found = {}
    links = defaultdict(list)
    for kind, table in [('face','observations'),('body','body_observations')]:
        if kind == 'body' and contract is None:
            continue
        sql, args = selection(catalogue.config,kind)
        face = 'o.face' if kind == 'body' else 'NULL'
        for oid, seconds, quality, crop, other in db.execute(
                f'SELECT o.id,o.seconds,o.quality,o.crop,{face} FROM {table} o JOIN scans s ON o.scan=s.id '
                "WHERE s.scope=? AND s.namespace=? AND s.scene=? AND o.cue=? AND s.status='complete' "
                'AND s.total=s.cursor AND '+sql,(catalogue.scope,catalogue.ns,scene,cue,*args)):
            digest = _digest(quality,crop)
            found[oid] = (kind,seconds,digest) if digest else None
            if other:
                links[oid].append(other)
                links[other].append(oid)
    for oid, source in found.items():
        linked = [found.get(i) for i in links[oid]]
        if source and len(linked)<=1 and all(linked):
            key = json.dumps([scene,cue,source,linked],separators=(',',':'))
            yield oid, sha256(key.encode()).hexdigest()


def labels(plan):
    return {oid for group in plan.groups for oid in group.include+group.exclude}


def freeze(plan, catalogue):
    out = {}
    with closing(open_readonly(catalogue.config.database)) as db:
        for oid in sorted(labels(plan)):
            for table in ('observations','body_observations'):
                if table == 'body_observations' and observation_contract(db,catalogue.config) is None:
                    continue
                address = db.execute(f'SELECT s.scene,o.cue FROM {table} o JOIN scans s ON o.scan=s.id WHERE o.id=?',
                                     (oid,)).fetchone()
                if not address:
                    continue
                matches = dict(samples(db,catalogue,*address))
                if oid in matches and list(matches.values()).count(matches[oid])==1:
                    out[oid] = [*address,matches[oid]]
                break
    return out


def restore(plan, catalogue, frozen):
    if not isinstance(frozen,dict):
        raise ValueError('Invalid draft label fingerprints.')
    replacements, review = {}, set()
    with closing(open_readonly(catalogue.config.database)) as db:
        for oid in sorted(labels(plan)):
            if oid not in frozen:
                review.add(oid)
                continue
            entry = frozen[oid]
            if not (isinstance(entry,list) and len(entry)==3 and isinstance(entry[0],str)
                    and type(entry[1]) is int and isinstance(entry[2],str)):
                raise ValueError('Invalid draft sample address.')
            scene,cue,digest = entry
            candidates = [i for i,d in samples(db,catalogue,scene,cue) if d==digest]
            if len(candidates)==1:
                replacements[oid] = candidates[0]
            else:
                review.add(oid)
    # Reject many-to-one rewrites and conflicts even across groups.
    sources = defaultdict(set)
    for oid in labels(plan):
        sources[replacements.get(oid,oid)].add(oid)
    for ids in sources.values():
        if len(ids)>1:
            review.update(ids)
    for group in plan.groups:
        for values in (group.include, group.exclude):
            values[:] = [replacements[i] if i in replacements and i not in review else i for i in values]
    return sum(i!=v and i not in review for i,v in replacements.items()), sorted(review)
