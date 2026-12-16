"""Verify draft labels in place. Only unique pixel matches can change IDs."""
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
import json

from .body_reports import observation_contract
from .config import digest as fingerprint
from .inspection_policy import selection
from .inspection_runtime import open_readonly

_ORIGINAL_ONLY = 'id-v1:'


def _digest(quality, crop):
    q = json.loads(quality)
    q = q.get('quality', q)
    return (q.get('source_pixel_digest') or q.get('pixel_digest') or q.get('evidence_pixel_sha256')
            or q.get('evidence_crop_sha256') or (sha256(crop).hexdigest() if crop else None))


def samples(db, catalogue, scene, cue):
    """Include the linked counterpart so a changed face link invalidates either label."""
    contract = observation_contract(db, catalogue.config)
    found, retained = {}, {}
    links = defaultdict(list)
    for kind, table in [('face','observations'),('body','body_observations')]:
        if kind == 'body' and contract is None:
            continue
        sql, args = selection(catalogue.config,kind)
        face = 'o.face' if kind == 'body' else 'NULL'
        for oid, seconds, quality, crop, other, scan, geometry, rejected in db.execute(
                f'SELECT o.id,o.seconds,o.quality,o.crop,{face},o.scan,o.geometry,o.rejected '
                f'FROM {table} o JOIN scans s ON o.scan=s.id '
                "WHERE s.scope=? AND s.namespace=? AND s.scene=? AND o.cue=? AND s.status='complete' "
                'AND s.total=s.cursor AND '+sql,(catalogue.scope,catalogue.ns,scene,cue,*args)):
            found[oid] = (kind, seconds, _digest(quality, crop))
            retained[oid] = (scan, oid, geometry, rejected)
            if other:
                links[oid].append(other)
                links[other].append(oid)
    portable = {}
    for oid, source in found.items():
        if len(links[oid]) > 1 or any(i not in found or len(links[i]) != 1 for i in links[oid]):
            continue
        linked = [found[i] for i in links[oid]]
        # Preserve the v1 pixel fingerprint for matches across scans.
        portable[oid] = (fingerprint([scene, cue, source, linked])
                         if source[2] and all(item[2] for item in linked) else None)

    counts = Counter(portable.values())
    for oid, digest in portable.items():
        if digest and counts[digest] == 1:
            yield oid, digest
        else:
            # Rejected faces can still be linked to accepted bodies without a
            # crop or pixel digest. Bind both records to this scan and these IDs.
            records = [(retained[i], found[i]) for i in (oid, *links[oid])]
            yield oid, _ORIGINAL_ONLY + fingerprint([scene, cue, records])


def labels(plan):
    return {oid for group in plan.groups for oid in group.include+group.exclude}


def _current_entry(db, catalogue, oid):
    addresses = []
    for table in ('observations', 'body_observations'):
        if table == 'body_observations' and observation_contract(db, catalogue.config) is None:
            continue
        addresses.extend(db.execute(f'SELECT s.scene,o.cue FROM {table} o JOIN scans s ON o.scan=s.id '
                                    'WHERE o.id=?', (oid,)))
    if len(addresses) != 1:
        return None
    address = addresses[0]
    digest = dict(samples(db, catalogue, *address)).get(oid)
    return [*address, digest] if digest else None


def freeze(plan, catalogue):
    with closing(open_readonly(catalogue.config.database)) as db:
        return {oid: entry for oid in sorted(labels(plan)) if (entry := _current_entry(db, catalogue, oid))}


def restore(plan, catalogue, frozen):
    if not isinstance(frozen,dict):
        raise ValueError('Invalid draft label fingerprints.')
    replacements, review = {}, set()
    with closing(open_readonly(catalogue.config.database)) as db:
        for oid in sorted(labels(plan)):
            if oid not in frozen:
                # Older writers skipped non-portable samples. Only accept that
                # omission for the exact ID still in the current compatible cue.
                current = _current_entry(db, catalogue, oid)
                if not current or not current[2].startswith(_ORIGINAL_ONLY):
                    review.add(oid)
                continue
            entry = frozen[oid]
            if not (isinstance(entry,list) and len(entry)==3 and isinstance(entry[0],str)
                    and type(entry[1]) is int and isinstance(entry[2],str)):
                raise ValueError('Invalid draft sample address.')
            scene,cue,digest = entry
            candidates = [i for i, d in samples(db, catalogue, scene, cue)
                          if d == digest and (i == oid or not digest.startswith(_ORIGINAL_ONLY))]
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
