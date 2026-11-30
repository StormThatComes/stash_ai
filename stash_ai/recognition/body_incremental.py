"""Transactional reuse of body centroids; live rivals are always recomputed."""
import numpy as np
from .config import digest
from .dependencies import supported,version
from .derived_cache import current
from .dependency_schema import validate_triggers
from .resource_errors import ResourceLimit


def source_versions(db):
    if not supported(db) or db.execute('PRAGMA user_version').fetchone()[0]<9:return None
    validate_triggers(db,required=True)
    return dict(db.execute("SELECT key,version FROM evidence_versions WHERE kind='raw-body'"))


def means_key(bank,config,versions,mask_penalty):
    if versions is None:return None
    import hashlib
    from .rebuild_cache import _hash_row
    inputs=['body-means-v3',bool(bank['faces']),config.data['sapiensid']['global_matching']]
    # Only face-owned banks partition their cores into appearances. Their old
    # keys cannot distinguish which domain penalty produced the stored modes.
    if bank['faces']:
        inputs.append(mask_penalty)
    h=hashlib.sha256(digest(inputs).encode())
    for group in [bank['refs'],*bank['cores']]:
        h.update(b'group')
        for row in group:_hash_row(h,[row,versions.get(row['scan'],0)])
    for row in bank['witnesses']:_hash_row(h,[row['id']])
    return h.hexdigest()


def nominations(search):
    """Compare changed owners to every live owner; reuse certified old negatives."""
    store=current()
    settings=search.config.data['sapiensid']['global_matching']
    floor=settings['match_threshold']
    key=digest(['body-centroids-v2',floor])
    versions=search.mean_versions
    previous=store.get('body-centroid-catalogue',key) if store else None
    old=previous['owners'] if previous else {}
    changed={p for p,v in versions.items() if old.get(p)!=v}
    if previous is None or len(changed)*4>max(1,len(versions)):
        # Preserve efficient bounded BLAS tiles and geometric exclusion for a
        # cold/mostly changed catalogue. Delta rows are for small updates.
        # Cache only small catalogues; large runs stay streamed and remain exact.
        pairs=[];keep=True
        budget=min(search.config.data['sapiensid']['execution']['plan_bytes']//4,
                   store.budget//8 if store else 0)
        for pair in search.dense_nominations({}):
            if keep:
                if (len(pairs)+1)*256>budget:pairs.clear();keep=False
                else:pairs.append(pair)
            yield pair
        if store and keep:store.put('body-centroid-catalogue',key,dict(owners=versions,pairs=pairs))
        return
    # Warm catalogues are admitted only when small; changed pairs still spill.
    from .paged_pairs import Pairs
    with Pairs(search.config.data['sapiensid']['execution']['plan_bytes']) as pairs:
        yield from _delta(search,store,key,previous,versions,changed,pairs)


def _delta(search,store,key,previous,versions,changed,pairs):
    for pair in previous['pairs']:
        if all(x in versions and x not in changed for x in pair):pairs.add(pair)
    limit=search.config.data['sapiensid']['execution']['max_candidate_pairs']
    budget=min(search.config.data['sapiensid']['execution']['plan_bytes']//4,store.budget//8)
    def admit(pair):
        if pairs.add(pair) and pairs.count>limit:
            raise ResourceLimit('Global body nominations exceed configured candidate budget.')
    floor=search.config.data['sapiensid']['global_matching']['match_threshold']
    # Read bounded tiles, with only a single changed row on the left. This also
    # avoids evaluating the unchanged portion of the same centroid tile.
    from .body_global_search import ROUNDING
    for index,(owner,_) in enumerate(search.entries):
        person=search.identities[owner]
        if person not in changed:continue
        search.index.seek(index*4096*8)
        left=np.frombuffer(search.index.read(4096*8),dtype='<f8')
        for start in range(0,len(search.entries),search.block):
            owners=search.mode_owners[start:start+search.block]
            chosen=[j for j,o in enumerate(owners) if o!=owner and
                    (search.identities[o] not in changed or index<start+j)]
            if not chosen:continue
            search.index.seek(start*4096*8)
            right=np.frombuffer(search.index.read(len(owners)*4096*8),dtype='<f8').reshape(-1,4096)[chosen]
            scores=left@right.T
            search.stats['centroid_pairs']+=len(chosen)
            for j,score in zip(chosen,scores):
                if score+ROUNDING>=floor:admit(tuple(sorted((person,search.identities[owners[j]]))))
    if previous and len(changed)<len(versions):search.stats['centroid_catalogue_hits']=len(versions)-len(changed)
    if pairs.count>limit:raise ResourceLimit('Global body nominations exceed configured candidate budget.')
    if store and pairs.count*256<=budget:
        store.put('body-centroid-catalogue',key,dict(owners=versions,pairs=list(pairs)))
    for pair in pairs:
        search.stats['candidate_pairs']+=1
        yield pair
