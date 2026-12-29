"""Bounded centroid nomination with exact retained-witness acceptance and rivals."""
from .resource_errors import ResourceLimit
from collections import OrderedDict
from contextlib import ExitStack, contextmanager
import os
import tempfile

import numpy as np

from .body_identity import vector
from .memory_size import Reservation,size
from .progress import tracking

# Conservative float32 dot-product error envelope for 4096 normalized terms.
# It only adds nominations; all gates and near-tied rivals use the old np.dot
# reduction, including its acceptance-side rounding at configured thresholds.
ROUNDING = .001


class Evidence:
    def __init__(self,db,config,cache_bytes,stats):
        self.db=db;self.limit=config.data['sapiensid']['execution']['max_witness_comparisons']
        self.stats=stats;self.cache=OrderedDict();self.used=0;self.cache_bytes=cache_bytes
        self.scores=OrderedDict()
        self.prefetched = {}
        self.mask_penalty=config.data['sapiensid']['identities'].get('mixed_mask_score_penalty',0.)
        self.reference_limit = config.data['sapiensid']['execution']['reference_bytes']

    def feature(self,row,kind='body'):
        key=(kind,row['id'])
        if key in self.cache:
            self.cache.move_to_end(key);return self.cache[key]
        if kind=='body':
            raw=self.prefetched.get(key) or self.db.execute('SELECT embedding FROM body_observations WHERE id=?',(row['id'],)).fetchone()
            value=vector(raw)
        else:
            from .clustering import vector as face_vector
            raw=self.prefetched.get(key) or self.db.execute('SELECT embedding,dimensions FROM observations WHERE id=?',(row['id'],)).fetchone()
            value=face_vector(raw)
        self.stats['embedding_reads']+=1
        charge=value.nbytes+512
        while self.cache and self.used+charge>self.cache_bytes:
            _,removed=self.cache.popitem(last=False);self.used-=removed.nbytes+512
        if charge<=self.cache_bytes:
            self.cache[key]=value;self.used+=charge
        return value

    def features(self, rows, kind):
        from itertools import islice
        import sqlite3
        from .database import encoded
        result = []
        source = iter(rows)
        table = 'body_observations' if kind == 'body' else 'observations'
        fields = 'embedding' if kind == 'body' else 'embedding,dimensions'
        while chunk := list(islice(source, 32)):
            ids = list(dict.fromkeys(r['id'] for r in chunk if (kind, r['id']) not in self.cache))
            try:
                if len(ids) > 1 and isinstance(getattr(self.db, 'raw', self.db), sqlite3.Connection):
                    sql = f'SELECT id,{fields} FROM {table} WHERE id IN (SELECT value FROM json_each(?))'
                    for row in self.db.execute(sql, (encoded(ids),)):
                        self.prefetched[kind, row['id']] = row
                result.extend(self.feature(row, kind) for row in chunk)
            finally:
                self.prefetched.clear()
        return tuple(result)

    @contextmanager
    def votes(self, left, right, kind):
        from .body_numeric import mean_votes
        if kind != 'body' or len(left) <= 1 and len(right) <= 1:
            yield None, None
            return
        # The other half of Search's reserved MiB covers domains and ID keys.
        included = 512*1024 if 'reference_working_bytes' in self.stats else 0
        spare = self.reference_limit - self.stats.get('reference_working_bytes', 0)
        reservation = None
        def reserve(amount):
            nonlocal reservation
            excess = max(0, amount - included)
            if excess and reservation is None:
                reservation = Reservation(max(0, spare), label='global-body-pixel-votes')
            if reservation is not None:
                reservation.set(excess)
        try:
            a = mean_votes(left, reserve)
            retained = len(a) if a is not None else 0
            b = mean_votes(right, lambda amount: reserve(retained + amount))
            reserve(retained + (len(b) if b is not None else 0))
            yield a, b
        finally:
            if reservation is not None:
                reservation.set(0)

    def proof_inputs(self, left, right, kind, votes):
        from .body_numeric import domain, lookup
        a, b = self.features(left, kind), self.features(right, kind)
        adjustment = None
        if kind == 'body' and self.mask_penalty:
            adjustment = (self.mask_penalty, tuple(map(domain, left)), tuple(map(domain, right)))
        identity, found = lookup(a, b, kind, votes, adjustment=adjustment)
        return (a, b, *votes, adjustment), identity, found

    def in_memory(self, left, right):
        feature_bytes = (len(left) + len(right)) * (4096*4 + 512)
        return feature_bytes <= self.cache_bytes//2

    def score_key(self, left, right, kind):
        # Scalar reductions that fit their vector budget can also be cached
        # above the small-bank cutoff. Workers must be able to reuse that key.
        if len(left)+len(right) > 128 and not self.in_memory(left, right):
            return None
        return (kind, tuple(r['id'] for r in left), tuple(r['id'] for r in right))

    def compare(self,left,right,kind='body'):
        key = self.score_key(left, right, kind)
        if key is not None and key in self.scores:
            self.stats['score_cache_hits']+=1;self.scores.move_to_end(key);return self.scores[key]
        in_memory = self.in_memory(left, right)
        if not in_memory:
            self.charge(len(left)*len(right),kind)
        with self.votes(left, right, kind) as votes:
            return self._reduce(left, right, kind, key, in_memory, votes)

    def _reduce(self, left, right, kind, key, in_memory, votes):
        from .body_numeric import Reduction, vote_count
        count=len(left)*len(right)
        left_votes, right_votes = votes
        if in_memory:
            from .body_numeric import publish
            from .body_parallel import _compare
            payload, identity, found = self.proof_inputs(left, right, kind, votes)
            if found is None:
                self.charge(count,kind)
                found=publish(identity,_compare(payload))
            else:self.stats['score_cache_hits']+=1
            self.remember(key,found)
            return found
        total=0.;minimum=float('inf');indices=None
        from .body_numeric import domain
        penalized = kind=='body' and self.mask_penalty
        small_domains = None
        if penalized and len(right)*128 <= min(256*1024, self.reference_limit//16):
            small_domains = [domain(row) for row in right]
        from stash_ai.runtime.cancellation import current as cancellation
        token = cancellation()
        block=max(1,min(64,self.cache_bytes//(4*(4096*4+512))))
        for i, a in enumerate(left):
            first=self.feature(a,kind)
            own=domain(a) if penalized else None
            vote = left_votes is None or left_votes[i]
            for offset in range(0,len(right),block):
                if token is not None:
                    token.check()
                chunk = right[offset:offset+block]
                domains = small_domains[offset:offset+block] if small_domains is not None else None
                if penalized and domains is None:
                    domains = [domain(row) for row in chunk]
                for j,second in enumerate(self.features(chunk,kind)):
                    if len(first)!=len(second):raise ValueError('Incompatible face namespaces in body consolidation.')
                    score=float(np.dot(first,second))
                    if domains is not None and own is not None and domains[j] is not None and own!=domains[j]:
                        score-=self.mask_penalty
                    if vote and (right_votes is None or right_votes[offset+j]):
                        total += score
                    if score < minimum:
                        minimum, indices = score, (i, offset+j)
        voters = vote_count(left, left_votes) * vote_count(right, right_votes)
        result=Reduction(total/voters,minimum,indices) if voters else (-1.,-1.)
        # Keep the cache small even for large inherited veto banks.
        if key is not None:
            self.remember(key,result)
        return result


    def charge(self,count,kind):
        charged=self.stats['body_witness_comparisons']+self.stats['face_witness_comparisons']+count
        if charged>self.limit:
            raise ResourceLimit(f'Global body witness comparisons {charged} exceed '
                f'execution.rebuild.body.max_witness_comparisons={self.limit}; '
                f"candidate pairs={self.stats['candidate_pairs']}.")
        self.stats[kind+'_witness_comparisons']+=count

    def remember(self,key,result):
        self.scores[key]=result
        self.scores.move_to_end(key)
        if len(self.scores)>128:self.scores.popitem(last=False)


class Search:
    rounding=ROUNDING
    """Disk-backed means; only two small tiles and a bounded vector LRU in RAM."""
    def __init__(self,db,config,bank):
        self.bank=bank;self.identities=sorted(bank);self.config=config;self.db=db
        self.stats=dict(identities=len(bank),identity_pairs=len(bank)*(len(bank)-1)//2,
            candidate_pairs=0,body_witness_comparisons=0,face_witness_comparisons=0,
            score_cache_hits=0,embedding_reads=0,centroid_pairs=0)
        self.stack=ExitStack()

    def __enter__(self):
        try:
            limit=self.config.data['sapiensid']['execution']['reference_bytes']
            metadata=size(self.bank)+size(self.identities)
            # Includes fetched SQLite blobs, NumPy copies, product tiles and
            # the scratch SQLite page cache; no resident N-by-4096 allocation.
            self.block=min(64,max(1,(limit-metadata-4*1024**2)//(8*4096*12)))
            working=6*self.block*4096*8+4*1024**2
            if metadata+working+1024**2>limit:
                raise ResourceLimit('Global body lookup exceeds sapiensid.execution.reference_bytes.')
            cache_limit = self.config.data['sapiensid']['execution']['witness_cache_bytes']
            from .run_cache import current as run_cache
            cache = run_cache()
            available = limit
            if cache is not None and cache.working is not None:
                available = min(available, cache.working - cache.reserved_size)
            spare = max(0, available - metadata - working - 1024**2)
            cache_bytes = min(cache_limit, spare // 2)
            self.reservation=Reservation(limit, label='body-global-lookup')
            self.reservation.set(metadata+working+cache_bytes+1024**2)
            self.stack.callback(self.reservation.set,0)
            self.stats['reference_working_bytes']=metadata+working+cache_bytes+1024**2
            self.stats['witness_cache_bytes'] = cache_bytes
            self.evidence=Evidence(self.db,self.config,cache_bytes,self.stats)
            from .scratch_space import file
            self.index=self.stack.enter_context(file(prefix='stash-body-means-'))
            self.blocks=OrderedDict()
            self.bounds=OrderedDict()
            self.entries=[];self.owner_modes={};self.mean_versions={}
            from .body_incremental import source_versions,means_key
            from .derived_cache import current
            store=current();versions=source_versions(self.db) if store else None
            retained=self.stats['reference_working_bytes']
            from .body_global_modes import references as appearance_references
            with tracking(self.identities,'Index global person means',unit='identity') as people:
                for owner,person in enumerate(people):
                    # Bank rows already belong to the reservation. Admit all
                    # temporary mode lists and their output before construction.
                    temporary=1024+512*len(self.bank[person]['cores'][0]) if self.bank[person]['faces'] else 1024
                    self.reservation.set(retained+temporary)
                    signed=means_key(self.bank[person],self.config,versions,self.evidence.mask_penalty)
                    found=store.get('body-owner-means',signed) if store and signed else None
                    if found is not None:
                        by_id={r['id']:r for core in self.bank[person]['cores'] for r in core}
                        by_id.update((r['id'],r) for r in self.bank[person]['refs'])
                        modes=[[by_id[i] for i in mode] for mode in found['modes']]
                        self.stats['centroid_owner_hits']=self.stats.get('centroid_owner_hits',0)+1
                    else:modes=appearance_references(self.bank[person],self.config,self.evidence)
                    import hashlib
                    signature=hashlib.sha256()
                    allowance=len(modes)*4096*16
                    keep_means=store is not None and allowance<=min(store.budget//8,limit-retained-temporary)
                    means=[] if keep_means else None
                    if keep_means:self.reservation.set(retained+temporary+allowance)
                    extra=512+sum(512+16*len(refs) for refs in modes)
                    self.reservation.set(retained+temporary+extra+(allowance if keep_means else 0))
                    retained+=extra
                    self.owner_modes[person]=len(modes)
                    for mode_index,refs in enumerate(modes):
                        ordinal=len(self.entries);self.entries.append((owner,refs))
                        if found is not None:
                            import base64
                            raw=found['means'][mode_index]
                            mean=(np.frombuffer(base64.b64decode(raw,validate=True),dtype='<f8') if isinstance(raw,str) else np.asarray(raw,dtype='<f8'))
                        else:
                            mean=np.zeros(4096,dtype='<f8')
                            for row in refs:mean+=self.evidence.feature(row)
                            if refs:mean/=len(refs)
                        if mean.shape!=(4096,) or not np.isfinite(mean).all():raise ValueError('Invalid body centroid cache.')
                        if means is not None:
                            import base64
                            means.append(base64.b64encode(mean.tobytes()).decode('ascii'))
                        signature.update(mean.tobytes())
                        self.index.write(mean.tobytes())
                    from .config import digest
                    self.mean_versions[person]=digest([modes,signature.hexdigest()])
                    if store and signed and found is None and means is not None:
                        store.put('body-owner-means',signed,dict(modes=[[r['id'] for r in m] for m in modes],means=means))
                    del modes,means,found
                    self.reservation.set(retained)
            self.stats['reference_working_bytes']=retained
            self.reservation.set(self.stats['reference_working_bytes'])
            self.mode_owners=np.asarray([owner for owner,_ in self.entries],dtype='int64')
            self.stats['appearance_centroids']=len(self.entries)
            self.index.flush();self.stats['centroid_disk_bytes']=self.index.tell()
            from .centroid_tree import reorder
            reorder(self)
            self.tree=None
            return self
        except BaseException:
            self.stack.close();raise

    def __exit__(self,*args):
        self.evidence.cache.clear();self.evidence.scores.clear()
        return self.stack.__exit__(*args)

    def tiles(self,active=None,*,floor=None):
        count=len(self.entries);block=self.block
        def read(start):
            value=self.blocks.get(start)
            if value is None:
                rows=min(block,count-start)
                self.index.seek(start*4096*8,os.SEEK_SET)
                data=self.index.read(rows*4096*8)
                if len(data)!=rows*4096*8:raise ValueError('Incomplete body centroid block.')
                value=np.frombuffer(data,dtype='<f8').reshape(rows,4096)
                if len(self.blocks)>=2:self.blocks.popitem(last=False)
                self.blocks[start]=value
                self.stats['centroid_block_reads']=self.stats.get('centroid_block_reads',0)+1
            else:self.blocks.move_to_end(start)
            return value
        from .nomination_bounds import ball,upper
        def bound(start,rows):
            if start not in self.bounds:
                if len(self.bounds)>=16:self.bounds.popitem(last=False)
                self.bounds[start]=ball(rows)
            self.bounds.move_to_end(start)
            return self.bounds[start]
        from .parallel_numeric import matrix_tiles
        leaves=(count+block-1)//block
        tree_bytes=max(0,2*leaves-1)*(4096*8+512)
        if self.tree is None and leaves:
            from .centroid_tree import Tree
            paged=tree_bytes+self.stats['reference_working_bytes']>=self.config.data['sapiensid']['execution']['reference_bytes']
            # The existing 1 MiB scratch margin admits fixed node pages/build scratch.
            if not paged:self.reservation.set(self.stats['reference_working_bytes']+tree_bytes)
            self.tree=Tree(self,read,paged=paged)
            self.stats['centroid_tree_paged']=paged
        def offsets():
            if self.tree is not None:
                yield from self.tree.pairs(active,floor)
            else:
                active_blocks=None if active is None else {i for i in range(0,count,block) if active[i:i+block].any()}
                for i in range(0,count,block):
                    for j in range(i,count,block):
                        if active_blocks is None or i in active_blocks or j in active_blocks:yield i,j
        def inputs():
            for i,j in offsets():
                left=read(i);left.flags.writeable=False
                right=left if j==i else read(j);right.flags.writeable=False
                required=floor(i,i+len(left),j,j+len(right)) if callable(floor) else floor
                if self.tree is None and required is not None and upper(bound(i,left),bound(j,right))+ROUNDING<required:
                    self.stats['centroid_blocks_excluded']=self.stats.get('centroid_blocks_excluded',0)+1
                    continue
                yield (i,j),((left,right),)
        blocks=(count+block-1)//block
        inactive=(sum(not active[i:i+block].any() for i in range(0,count,block)) if active is not None else 0)
        total=blocks*(blocks+1)//2-inactive*(inactive+1)//2
        with tracking(matrix_tiles(inputs(),kind='body_centroids'), 'Compare global person means',
                      unit='tile',total=total) as tiles:
            for (i,j),(values,) in tiles:
                self.stats['centroid_pairs']+=(values.shape[0]*(values.shape[0]-1)//2 if i==j else values.size)
                yield i,j,values

    def nominations(self,focus):
        from .derived_cache import current
        if not focus and current() is not None:
            from .body_incremental import nominations
            yield from nominations(self)
            return
        yield from self.dense_nominations(focus)

    def dense_nominations(self,focus, *, incident_only=False):
        floor=self.config.data['sapiensid']['global_matching']['match_threshold']
        wanted=np.array([p in focus for p in self.identities])
        active = wanted[self.mode_owners] if incident_only else None
        def tile_floor(a,b,c,d):
            # Requested pairs are measured even when they miss the nomination floor.
            return -float('inf') if active[a:b].any() and active[c:d].any() else floor
        threshold = tile_floor if incident_only else None if focus else floor
        from .paged_pairs import Pairs
        with Pairs(self.config.data['sapiensid']['execution']['plan_bytes']) as seen:
            for i,j,values in self.tiles(active,floor=threshold):
                rows=self.mode_owners[i:i+values.shape[0]];cols=self.mode_owners[j:j+values.shape[1]]
                mask=(rows[:,None]!=cols[None,:]) & ((values+ROUNDING>=floor) |
                      (wanted[rows,None] & wanted[None,cols]))
                if incident_only:
                    mask &= wanted[rows,None] | wanted[None,cols]
                if i==j:mask &= np.arange(len(rows))[:,None]<np.arange(len(cols))[None,:]
                for a,b in zip(*np.nonzero(mask)):
                    pair=tuple(sorted((self.identities[rows[a]],self.identities[cols[b]])))
                    if not seen.add(pair):continue
                    self.stats['candidate_pairs']+=1
                    limit=self.config.data['sapiensid']['execution']['max_candidate_pairs']
                    if self.stats['candidate_pairs']>limit:
                        raise ResourceLimit(f"Global body candidate pairs {self.stats['candidate_pairs']} exceed "
                            f'execution.rebuild.body.max_candidate_pairs={limit}; identities={len(self.identities)}.')
                    yield pair

    def nearest(self,lanes,pairs):
        """Exact strongest outsider for each group member, including weak rivals.

        A first tiled pass finds approximate maxima. A second checks every
        witness pair within the conservative rounding envelope of that maximum.
        No top-k truncation or discarded-candidate assumption can hide a rival.
        """
        slack=2*ROUNDING+self.evidence.mask_penalty
        groups=[np.array([lane.get(self.identities[owner],-1) for owner,_ in self.entries]) for lane in lanes]
        active=np.array([any(g[i]>=0 for g in groups) for i in range(len(self.entries))])
        if not active.any():return [{} for _ in lanes]
        excluded=set();blocked_owners={}
        positions={p:i for i,p in enumerate(self.identities)}
        exclusion_budget=Reservation(self.config.data['sapiensid']['execution']['plan_bytes'], label='body-exclusions')
        hard={'person_copresence','face_contradiction'}
        def exclude(a,b):
            key=tuple(sorted((a,b)))
            if key not in excluded:
                exclusion_budget.set((len(excluded)+1)*512+size(positions))
                excluded.add(key)
                x,y=positions[a],positions[b]
                blocked_owners.setdefault(x,set()).add(y)
                blocked_owners.setdefault(y,set()).add(x)
        for (a,b),known in pairs.items():
            if hard.intersection(known['blockers']):exclude(a,b)
        def forbidden(a,b):
            key=tuple(sorted((a,b)))
            if key in excluded:return True
            known=pairs.get(key)
            blocked=bool(hard.intersection(known['blockers'])) if known else False
            if known is None or known.get('measurements')=='not_computed_metadata_veto':
                left,right=self.bank[a],self.bank[b]
                blocked=not left['cues'].isdisjoint(right['cues'])
                if not blocked and left['faces'] and right['faces']:
                    blocked=self.evidence.compare(left['faces'],right['faces'],'face')[1]<self.config.data['sapiensid']['matching']['face_floor']
            if blocked:exclude(a,b)
            return blocked
        def mask(g,index,other,width):
            allowed=g[other:other+width]!=g[index]
            blocked=blocked_owners.get(self.mode_owners[index])
            if blocked:
                allowed &= ~np.isin(self.mode_owners[other:other+width],tuple(blocked))
            return allowed
        def rows(i,j,values):
            yield i,j,values
            if i!=j:yield j,i,values.T
        try:
            # If the approximate maximum has an unmeasured hard contradiction,
            # discard that pair and find the next maximum. Weak/unknown rivals
            # remain eligible regardless of their positive matching thresholds.
            result=[{} for _ in lanes]
            pending=[{i for i,p in enumerate(self.identities) if lane.get(p,-1)>=0} for lane in lanes]
            while True:
                before=len(excluded)
                maxima=[np.full(len(self.identities),-np.inf) for _ in lanes]
                # One MiB of the existing scratch allowance. If too many values
                # tie, discard the shortlist and repeat the exact tiled scan.
                shortlist=[]
                def rival_floor(begin,end,other,stop):
                    owners=set(self.mode_owners[begin:end])|set(self.mode_owners[other:stop])
                    values=[maxima[lane][owner] for lane,wanted in enumerate(pending) for owner in owners if owner in wanted]
                    return min(values,default=float('inf'))-slack
                for i,j,values in self.tiles(active,floor=rival_floor):
                    for start,other,tile in rows(i,j,values):
                        for lane,g in enumerate(groups):
                            for r in np.flatnonzero(g[start:start+len(tile)]>=0):
                                index=start+r;allowed=mask(g,index,other,tile.shape[1])
                                owner=self.mode_owners[index]
                                if owner not in pending[lane]:continue
                                if allowed.any():
                                    maximum=max(maxima[lane][owner],float(tile[r,allowed].max()))
                                    maxima[lane][owner]=maximum
                                    if shortlist is not None:
                                        near=np.flatnonzero(allowed & (tile[r]+slack>=maximum))
                                        if len(shortlist)+len(near)>4096:
                                            shortlist=None
                                        else:
                                            shortlist.extend((lane,index,other+int(c),float(tile[r,c])) for c in near)
                def contenders():
                    if shortlist is not None:
                        self.stats['rival_passes_saved']=self.stats.get('rival_passes_saved',0)+1
                        for lane,index,column,value in shortlist:
                            if value+slack>=maxima[lane][self.mode_owners[index]]:
                                yield lane,index,column
                        return
                    for i,j,values in self.tiles(active,floor=rival_floor):
                        for start,other,tile in rows(i,j,values):
                            for lane,g in enumerate(groups):
                                for r in np.flatnonzero(g[start:start+len(tile)]>=0):
                                    index=start+r;owner=self.mode_owners[index]
                                    if owner not in pending[lane]:continue
                                    allowed=mask(g,index,other,tile.shape[1]) & (tile[r]+slack>=maxima[lane][owner])
                                    for c in np.flatnonzero(allowed):yield lane,index,other+c
                def requests():
                    for lane,index,column in contenders():
                        a=self.identities[self.mode_owners[index]]
                        b=self.identities[self.mode_owners[column]]
                        if forbidden(a,b):continue
                        known=pairs.get(tuple(sorted((a,b))))
                        if known is not None and known.get('score') is not None and self.owner_modes[a]==self.owner_modes[b]==1:
                            update(lane,a,b,known['score'],column)
                        else:
                            yield (lane,a,b,column),self.entries[index][1],self.entries[column][1],'body'
                def update(lane,a,b,score,column):
                    previous=result[lane].get(a)
                    if previous is None or (-score,b)<(-previous['score'],previous['rival']):
                        result[lane][a]=dict(identity=a,rival=b,score=score)
                        if getattr(self, 'trace_modes', False):
                            refs = self.entries[column][1]
                            result[lane][a].update(support=len(refs), witness_ids=[r['id'] for r in refs[:8]])
                from .body_parallel import comparisons
                for (lane,a,b,column),(score,_) in comparisons(self.evidence,requests()):
                    update(lane,a,b,score,column)
                if len(excluded)==before:return result
                pending=[{owner for owner in wanted if self.identities[owner] not in result[lane]
                          and np.isfinite(maxima[lane][owner])} for lane,wanted in enumerate(pending)]
                unresolved=set().union(*pending)
                if not unresolved:return result
                active=np.array([owner in unresolved for owner,_ in self.entries])
        finally:
            exclusion_budget.set(0)


def exact_pair(a,b,bank,config,evidence):
    return list(exact_pairs(((a,b),),bank,config,evidence))[0]


def exact_pairs(pairs,bank,config,evidence,*,compact=False,trace_focus=None):
    """Batch complete proofs across candidates, original cores and face vetoes."""
    if compact:
        from .body_certificates import pairs as certified_pairs
        yield from certified_pairs(pairs,bank,config,evidence)
        return
    from .body_parallel import comparisons
    def requests():
        for a,b in pairs:
            first,second=bank[a],bank[b]
            yield (a,b,'mean'),first['refs'],second['refs'],'body'
            for i,left in enumerate(first['cores']):
                for j,right in enumerate(second['cores']):
                    yield (a,b,(i,j)),left,right,'body'
            if first['faces'] and second['faces']:
                yield (a,b,'face'),first['faces'],second['faces'],'face'
    remaining = [min(100_000, evidence.limit)] if trace_focus else [0]
    def finish(a, b, source, values, indices):
        result = _pair_result(a,b,bank,config,evidence=evidence,**values)
        if trace_focus and a in trace_focus and b in trace_focus:
            from .body_domain_audit import global_minimum
            left, right = bank[a]['refs'],bank[b]['refs']
            if source is not None:
                left,right = bank[a]['cores'][source[0]], bank[b]['cores'][source[1]]
            if indices is not None:
                from .body_domain_audit import explain
                i, j = indices
                result['input_pair'] = dict(status='measured',
                    **explain(left[i], right[j], values['minimum'], evidence.mask_penalty))
            else:
                # Third-party or older two-number reductions have no argmin.
                result['input_pair'] = global_minimum(evidence,left,right,values['minimum'],remaining)
        return result

    current=None;summary=None
    for (a,b,kind),reduction in comparisons(evidence,requests()):
        mean, minimum = reduction
        if current != (a,b):
            if current is not None:
                yield finish(*current,source,summary,indices)
            current=(a,b)
            source=None
            indices=getattr(reduction, 'indices', None)
            summary=dict(mean=mean,minimum=minimum,face_min=None,core_blocked=False)
        if isinstance(kind,tuple):
            if minimum < summary['minimum']:
                summary['minimum'] = minimum
                source = kind
                indices = getattr(reduction, 'indices', None)
            settings=config.data['sapiensid']['global_matching']
            summary['core_blocked'] |= mean<settings['match_threshold'] or minimum<settings['cohesion_threshold']
        elif kind=='face':summary['face_min']=minimum
    if current is not None:
        yield finish(*current,source,summary,indices)


def _crowded_singleton(bank, *, small_only=False):
    """Only apply the extra margin to measured small boxes in crowded views."""
    from .body_identity import quality
    if bank['support'] != 1 or not bank['witnesses']:
        return False
    q = quality(bank['witnesses'][0])
    size = q.get('frame_size')
    if not isinstance(size, (list, tuple)) or len(size) != 2:
        return False
    w, h = q.get('width'), q.get('height')
    count = q.get('detected_people')
    if not all(type(v) in (int, float) and v > 0 for v in (w, h, count, *size)):
        return False
    return (small_only or count >= 3) and 8 * w * h <= size[0] * size[1]


def _crowd_check(first, second):
    from .body_identity import quality
    if not all(_crowded_singleton(side, small_only=True) for side in (first, second)):
        return False
    crowded = [s for s in (first, second) if _crowded_singleton(s)]
    if len(crowded) == 2:
        return True
    # A quiet partner cue cannot disprove a shoulder or hip assigned to
    # a neighbouring mask in the only view on the crowded side.
    for side in crowded:
        review = quality(side['witnesses'][0]).get('contact_review') or {}
        if any(type(k) is int and k in (5,6,11,12) for k in (review.get('peer_only_joints') or ())):
            return True
    return False


def _crowd_rivals(evidence, first, second):
    """Check both cues, including viable alternatives outside the anchor bank."""
    if evidence is None or any(len(side['refs']) != 1 for side in (first, second)):
        return None
    peak = -1.
    for source, target in ((first, second), (second, first)):
        # Keep the query on the scan/contract/cue index. Peers never vote.
        peers = evidence.db.execute("""
            SELECT p.id, json_extract(p.quality,'$.quality.embedding_foreground') AS embedding_foreground
            FROM body_observations b JOIN body_observations p
              ON p.scan=b.scan AND p.contract=b.contract AND p.cue=b.cue AND p.id<>b.id
            WHERE b.id=? AND p.rejected IS NULL AND p.embedding IS NOT NULL
            ORDER BY p.id LIMIT 17""", (target['refs'][0]['id'],)).fetchall()
        if not 1 <= len(peers) <= 16:
            return None
        for peer in peers:
            score, _ = evidence.compare(source['refs'], [peer])
            peak = max(peak, score)
    return peak


def _pair_result(a,b,bank,config,*,mean,minimum,face_min,core_blocked,evidence=None):
    rival = None
    first,second=bank[a],bank[b];settings=config.data['sapiensid']['global_matching']
    blockers=[]
    from .body_seed_competition import permissive
    local=config.data['sapiensid']['identities']
    # Two local groups can each meet the support count while every
    # cross-scene vote is weak. Counts do not corroborate a missing face.
    required = settings['match_threshold']
    weak = face_min is None and permissive(local)
    # Independent cues can still repeat incomplete close-ups. Neither an
    # empty rival list nor faces on just one side corroborate the body link.
    contact = (first.get('contact_support'), second.get('contact_support'))
    required_minimum = settings['cohesion_threshold']
    if face_min is None and (weak or any(n is not None for n in contact)):
        threshold = config.data['sapiensid']['matching']['person_threshold']
        required = max(required, threshold)
        # When neither an independent clear view on a flagged side nor a
        # facial comparison can corroborate the mean, check every core edge.
        if 0 in contact:
            required_minimum = max(required_minimum, threshold)
            if minimum is not None and minimum < required_minimum:
                core_blocked = True
    if mean is not None and mean < required:
        blockers.append('body_similarity')
    if core_blocked:blockers.append('body_cohesion')
    if first.get('provisional') or second.get('provisional'):
        from .body_identity import independent
        # Never let the pooled sample count stand in for support on the
        # singleton side. Without a face, every core view must independently
        # match the one new crop. Metadata-only planning has no scores yet.
        if mean is not None and face_min is None and min(first['support'], second['support']) == 1:
            floor = max(local['cohesion_threshold'], local['match_threshold'])
            if weak:
                # An anonymous singleton has no confirming face. Its weakest
                # direct edge must at least meet the configured body floor
                # used when an independent face would also be available.
                floor = max(floor, config.data['sapiensid']['matching']['person_threshold'])
            if (minimum < local['match_threshold'] + .15 and first['support'] == second['support']
                    and _crowd_check(first, second)):
                margin = max(.15, 2 * local['ambiguity_margin'])
                if minimum >= max(floor, local['match_threshold'] + .10) and not blockers:
                    rival = _crowd_rivals(evidence, first, second)
                if rival is None or minimum - rival < margin:
                    floor = max(floor, local['match_threshold'] + .15)
            if mean < local['match_threshold'] or minimum < floor:
                blockers.append('weak_singleton_pair')
        witnesses=independent(first['witnesses']+second['witnesses'],local)
        if (len({r['scan'] for r in witnesses})<2 or
                len(witnesses)<max(local['min_support'],settings['min_support']) or
                min(first['support'],second['support'])<local['attach_min_support']):
            blockers.append('independent_support')
    elif min(first['support'],second['support'])<settings['min_support']:blockers.append('independent_support')
    if first.get('foreground_query') or second.get('foreground_query'):
        from .foreground_returns import blocker
        veto = blocker(first, second, config, mean, minimum, face_min)
        if veto:
            blockers.append(veto)
    if not first['cues'].isdisjoint(second['cues']):blockers.append('person_copresence')
    if first['missing_original'] or second['missing_original']:blockers.append('missing_original_body_witness')
    if first.get('stale_policy') or second.get('stale_policy'):
        blockers.append('historical_body_policy_requires_rebuild')
    if face_min is not None and face_min<config.data['sapiensid']['matching']['face_floor']:blockers.append('face_contradiction')
    return dict(people=[a,b],score=mean,minimum=minimum,face_minimum=face_min,
        **({'required_body_mean': required} if required > settings['match_threshold'] else {}),
        **({'required_body_minimum': required_minimum} if required_minimum > settings['cohesion_threshold'] else {}),
        **({} if rival is None else dict(crowd_rival_maximum=rival)),
        support=[first['support'],second['support']],face_evidence='compared' if face_min is not None else 'unavailable',
        blockers=blockers)
