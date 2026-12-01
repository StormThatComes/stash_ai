"""Completed VTT rankings, conditional on exact current local dependencies."""
import hashlib
import json
import math
import sqlite3
import uuid

from .config import digest
from .database import encoded
from .clustering import matching_policy
from .profiling import count
from .visibility import cached as visible,required as needs_visible
from .expression import cached as expressive,required as needs_expression
from .portrait_admission import extra_measurements,reason as anchor_reason


class Ranking:
    def __init__(self,db,config,scope,target,namespace,context,policy_sha,enabled=True,category=None):
        self.db,self.config,self.scope,self.target=db,config,scope,target
        self.namespace,self.context,self.policy=namespace,context,policy_sha
        self.category=category
        self.limit=config.data['execution']['portrait_ranking_cache_bytes']
        self.enabled=enabled and self.limit>0
        from .portrait_precedence import pose_contract
        from .person_signal import available
        self.pose_contract=pose_contract(config) if category is not None and available(db) else None
        self.key='vtt-ranking-cache:'+digest([scope,target['person'],policy_sha,category,
            sorted(target['scans'],key=lambda s:(s['scene'],s['scan'])),target.get('matching',{})])
        self.hit=False

    def scene_rankings(self):
        """Compose independent scene caches under the exact same global context."""
        for item in self.target['scans']:
            target=dict(self.target,scans=[item],matching={item['scan']:self.target.get('matching',{}).get(item['scan'],{})})
            yield item['scan'],Ranking(self.db,self.config,self.scope,target,self.namespace,self.context,
                self.policy,enabled=self.enabled,category=self.category)

    def load_scenes(self):
        return {scan:ranks for scan,part in self.scene_rankings() if (ranks:=part.load()) is not None}

    def save_scenes(self,ranks):
        by_scene={}
        for rank in ranks:by_scene.setdefault(rank[3],[]).append(rank)
        for _,part in self.scene_rankings():part.save(by_scene.get(part.target['scans'][0]['scene'],[]))

    def scan_inputs(self,scan):
        from .dependencies import cached
        from .rebuild_cache import _hash_row
        policy=matching_policy(self.config)
        def compute():
            h=hashlib.sha256()
            for row in self.db.execute('SELECT o.id,o.scan,o.cue,o.seconds,o.source,o.rect,o.geometry,o.quality,'
                'o.dimensions,o.embedding,s.input_sha,s.policy_sha,s.status FROM observations o '
                'JOIN scans s ON s.id=o.scan JOIN members m ON m.observation=o.id '
                'WHERE m.person=? AND o.scan=? AND o.rejected IS NULL ORDER BY o.id',(self.target['person'],scan)):
                _hash_row(h,row)
            if self.pose_contract is not None:
                for row in self.db.execute('SELECT pe.observation,pe.status,pe.metadata FROM person_evidence pe '
                    'JOIN observations o ON o.id=pe.observation JOIN members m ON m.observation=o.id '
                    'WHERE m.person=? AND o.scan=? AND pe.contract=? ORDER BY pe.observation',
                    (self.target['person'],scan,self.pose_contract)):_hash_row(h,row)
            return h.hexdigest()
        def candidate_digest():
            h=hashlib.sha256()
            for row in self.db.execute('SELECT id,scan,person,status,payload FROM candidates '
                'WHERE policy=? AND scan=? ORDER BY id',(policy,scan)):_hash_row(h,row)
            return h.hexdigest()
        candidates=cached(self.db,'vtt-scan-decisions',scan,policy,candidate_digest,
                          dependency='scan',dependency_key=scan)
        owner=cached(self.db,'vtt-owner-inputs',digest([self.scope,self.namespace,self.target['person'],scan]),
                     digest([policy,self.pose_contract]),compute,dependency='scan',dependency_key=scan)
        inputs = [candidates, owner]
        if self.config.data['portraits']['weights'].get('face_isolation'):
            def cue_faces():
                h = hashlib.sha256()
                for row in self.db.execute('SELECT cue,id,geometry FROM observations WHERE scan=? ORDER BY cue,id', (scan,)):
                    _hash_row(h, row)
                return h.hexdigest()
            inputs.append(cached(self.db, 'portrait-cue-faces', scan, 'v1', cue_faces,
                                 dependency='scan', dependency_key=scan))
        return digest(inputs)


    def inputs(self,*,check_retry=False):
        from .rebuild_cache import _hash_row
        h=hashlib.sha256()
        _hash_row(h,[self.scope,self.namespace,self.context,self.policy,self.target['person'],self.target['performer'],
                     encoded(self.target.get('matching',{}))])
        selected=sorted(self.target['scans'],key=lambda s:(s['scene'],s['scan']))
        for start in range(0,len(selected),256):
            ids=encoded([s['scan'] for s in selected[start:start+256]])
            for item in selected[start:start+256]:
                _hash_row(h,[item['scan'],self.scan_inputs(item['scan'])])
            for row in self.db.execute('SELECT id,metadata FROM portraits WHERE scope=? AND person=? '
                "AND json_valid(metadata) AND json_extract(metadata,'$.policy_sha')=? "
                "AND json_extract(metadata,'$.scan') IN (SELECT value FROM json_each(?)) ORDER BY id",
                (self.scope,self.target['person'],self.policy,ids)):
                if check_retry:
                    metadata=json.loads(row['metadata'])
                    if (metadata.get('quality_errors') or metadata.get('source_warning') or metadata.get('fallback')
                            or metadata.get('source_type')=='recognition_crop'):
                        return None
                    if not metadata.get('reason'):
                        quality=metadata.get('quality',{})
                        policy=self.config.data['portraits']
                        if ((needs_visible(policy) or extra_measurements(self.config)) and not visible(quality, self.config.data['detection']['faceocc_logit_threshold'])
                                or needs_expression(policy) and not expressive(quality)
                                or anchor_reason(quality,self.config)
                                or any(v.get('source_type')=='recognition_crop'
                                       for v in quality.get('measurement_basis',{}).values())):
                            return None
                _hash_row(h,row)
        from .dependencies import cached
        def aliases():
            signature=hashlib.sha256()
            for row in self.db.execute('SELECT a.source,a.target FROM identity_merges a JOIN people p ON p.id=a.source '
                    'WHERE p.scope=? AND p.namespace=? ORDER BY a.source',(self.scope,self.namespace)):
                _hash_row(signature,row)
            return signature.hexdigest()
        _hash_row(h,[cached(self.db,'vtt-aliases',digest([self.scope,self.namespace]),'v1',aliases,dependency='bindings')])
        return h.hexdigest()

    def load(self):
        if not self.enabled:
            return None
        row=self.db.execute('SELECT value FROM metadata WHERE key=?',(self.key,)).fetchone()
        if row is None or len(row[0])>min(1048576,self.limit):
            return None
        try:
            document=json.loads(row[0]);checksum=document.pop('checksum')
            if document.get('format')!=2 or digest(document)!=checksum:
                return None
            ranks=document['ranks']
            if not isinstance(ranks,list) or len({rank[5] for rank in ranks})!=len(ranks):
                return None
            for rank in ranks:
                if (len(rank)!=6 or type(rank[0]) is not int or rank[0] not in (0,1)
                        or any(type(rank[i]) not in (int,float) or not math.isfinite(rank[i]) for i in (1,2,4))
                        or not isinstance(rank[3],str) or str(uuid.UUID(rank[5]))!=rank[5]):
                    return None
            if document.get('inputs')!=self.inputs(check_retry=True):
                return None
        except (ValueError,TypeError,KeyError,IndexError,AttributeError,sqlite3.Error):
            return None
        self.hit=True
        count('vtt_complete_ranking_hits')
        return [tuple(rank) for rank in ranks]

    def save(self,ranks):
        if not self.enabled or self.hit:
            return
        inputs=self.inputs(check_retry=True)
        if inputs is None:
            return
        document=dict(format=2,inputs=inputs,ranks=ranks)
        document['checksum']=digest(document)
        payload=encoded(document)
        if len(payload.encode())+len(self.key)+256>min(1048576,self.limit):
            return  # Never truncate ranking or spill a working set.
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)',(self.key,payload))
            total=0
            for key,size in self.db.execute("SELECT key,length(CAST(value AS BLOB)) FROM metadata "
                "WHERE key LIKE 'vtt-ranking-cache:%' ORDER BY rowid DESC"):
                total+=size+len(key)+256
                if total>self.limit:self.db.execute('DELETE FROM metadata WHERE key=?',(key,))
