"""Resumable supplementary inference; one invocation owns all GPU models."""
from .profiling import file_profile, pipeline_stage
from functools import cached_property
from io import BytesIO
import json

from .encoder_resize import BodyResize
from .models import checked_detection
from .person_signal import DIRECT_EVIDENCE, contract, has_direct, save
from .progress import work
from stash_ai.runtime.cleanup import closing, cleanup


class PersonCollector:
    def __init__(self, config, paths, factory=None):
        self.config, self.paths, self.factory = config, paths, factory
        self.model = None
        self.pipeline = None
        self.deferred = None
        self.deferred_bytes = 0
        self.pose_frames = []
        self.pose_bytes = 0
        self.quality_batch = None
        self.quality_bytes = 0
        self.resume_rows=None
        self.resume_bytes=self.resume_cues=0
        self.context_source = None

    @cached_property
    def person_contract(self):
        return contract(self.config)

    @cached_property
    def body_contract(self):
        from .body_observations import contract as body_contract
        return body_contract(self.config)

    def _close_pose_frames(self):
        frames, self.pose_frames = self.pose_frames, []
        self.pose_bytes = 0
        cleanup([lease.close for *_, lease in frames])

    def close(self):
        self.deferred = None
        self.deferred_bytes = 0
        self._release_quality()
        self._close_pose_frames()
        resources = [('stop person preparation', self.pipeline), ('close person model', self.model)]
        self.pipeline = self.model = None
        cleanup([(name, resource.close) for name, resource in resources if resource is not None])

    def missing_cues(self, db, scan, total):
        """Find sparse durable gaps for both face projections and independent body cues."""
        if not self.config.data['sapiensid']['enabled']:
            return set()
        expected=self.person_contract
        # Include every face in association, even if its identity evidence was
        # rejected. Otherwise a second face could disappear from ambiguity checks.
        from .body_observations import enabled
        route = '' if enabled(self.config) else ' AND ' + DIRECT_EVIDENCE
        missing={r[0] for r in db.execute('SELECT DISTINCT o.cue FROM observations o '
            'LEFT JOIN person_evidence p ON p.observation=o.id AND p.contract=?' + route +
            ' WHERE o.scan=? AND o.rejected IS NULL AND p.observation IS NULL',(expected,scan))}
        if enabled(self.config):
            complete={r[0] for r in db.execute('SELECT cue FROM body_cues WHERE scan=? AND contract=?',(scan,self.body_contract))}
            missing.update(set(range(total))-complete)
        return missing

    @pipeline_stage('body_enrichment')
    def enrich(self, db, scan, source):
        self.context_source = source
        if not self.config.data['sapiensid']['enabled']:
            return 0
        from .body_observations import enabled,repair_projections
        if enabled(self.config):
            with db:repair_projections(db,self.config,scan)
        missing = self.missing_cues(db, scan, len(source.cues) if enabled(self.config) else 0)
        if not missing:
            self._finish_enrichment(db, scan, source)
            return 0
        self._load()
        if self.config.data['execution'].get('rf_detector_prepass'):
            from .rf_detector_pass import prime
            prime(self.model, self.config, source, missing)
        from bisect import bisect_right
        from .body_perspectives import frame_signature
        saved_shots = next(iter(db.execute('SELECT value FROM metadata WHERE key=?', ('cue-view-shots:'+scan,))),None)
        shots = json.loads(saved_shots[0]) if saved_shots else []
        saved_motion = next(iter(db.execute('SELECT value FROM metadata WHERE key=?', ('cue-continuity:'+scan,))),None)
        motion = saved_motion[0] if saved_motion else ''
        # Old face scans have no durable cue-to-shot map. During their first
        # body backfill, traverse the VTT once but infer only missing poses.
        reconstruct = enabled(self.config) and (not shots or shots[0][0]!=0 or shots[0][1] is None)
        from .cue_origin import CueSequence
        indices = range(len(source.cues)) if reconstruct else sorted(missing)
        sequence = CueSequence(indices)
        if reconstruct:
            shots = []
            frames = source.frames(0)
        else:
            frames = (source.frames_indices(indices) if hasattr(source,'frames_indices')
                      else source.frames(min(missing)))
        starts = [item[0] for item in shots]
        shot = None
        self.resume_rows=[]
        # Read only narrow geometry columns; cap each ordered lookup to 64 cues.
        blocks={cue:cue//64 for cue in missing}
        loaded=None
        capture = file_profile.get()
        profile = capture.sapiens_pose if capture is not None else None
        if profile is not None:
            profile.start_collection(len(missing))
        try:
            from .deferred_body import separate
            with separate(self):
                with closing(frames,name='close person source frames') as stream:
                    with work('Collect SapiensID evidence', len(missing), unit='cue') as progress:
                        for index,cue,image in stream:
                            with image:
                                if reconstruct or index in missing:
                                    sequence.consume(index)
                                if reconstruct:
                                    from .perspective_shots import advance
                                    shot = advance(image,index,shot,evidence=True)
                                    image._recognition_cue_signature = shot
                                    if not shots or shots[-1][1]!=shot[1]:
                                        shots.append([index,shot[1]])
                                if index in missing:
                                    if loaded!=blocks[index]:
                                        loaded=blocks[index]
                                        cues=[i for i in range(loaded*64,(loaded+1)*64) if i in missing]
                                        lookup={i:[] for i in cues}
                                        for row in db.execute('SELECT cue,id,geometry,rejected FROM observations WHERE scan=? '
                                                'AND cue IN (SELECT value FROM json_each(?)) ORDER BY cue,id',(scan,json.dumps(cues))):
                                            lookup[row['cue']].append(row)
                                    which = bisect_right(starts,index)-1
                                    if which>=0:
                                        image._recognition_cue_signature = (index,shots[which][1],frame_signature(image),None,
                                            index<len(motion) and motion[index]=='1')
                                    rows=lookup[index]
                                    self.collect_records(db,scan,index,image,rows,seconds=cue.start,defer=False,fresh=False)
                                    progress.advance()
                                    if profile is not None:
                                        profile.advance(queued=bool(self.pose_frames))
                sequence.finish()
                self.flush()
            if reconstruct and shot is not None and shot[0]+1==len(source.cues):
                from .database import encoded
                from .body_observations import contract as body_contract
                with db:
                    for i,(first,number) in enumerate(shots):
                        end = shots[i+1][0] if i+1<len(shots) else len(source.cues)
                        args = (number,scan,first,end,number)
                        db.execute("UPDATE observations SET quality=json_set(quality,'$.view_shot',?) "
                                   "WHERE scan=? AND cue>=? AND cue<? AND json_extract(quality,'$.view_shot') IS NOT ?",args)
                        db.execute("UPDATE body_observations SET quality=json_set(quality,'$.quality.view_shot',?) "
                                   "WHERE scan=? AND cue>=? AND cue<? AND json_extract(quality,'$.quality.view_shot') IS NOT ? "
                                   "AND contract=?",(*args,self.body_contract))
                    db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)',('cue-view-shots:'+scan,encoded(shots)))
        except BaseException:
            if self.quality_batch is not None or self.pose_frames or self.pipeline is not None:
                self.abort()
            raise
        finally:
            # Only sealed, completely inferred cues enter this buffer. Preserve
            # them even when a later inference fails; never publish partial cues.
            try:
                cleanup([('save completed body cues', lambda: self._flush_resume(db))])
            finally:
                self.resume_rows = None
                if profile is not None:
                    profile.end_collection()
        self._finish_enrichment(db, scan, source)
        return len(missing)

    def _finish_enrichment(self, db, scan, source):
        from .future_crowd import recover
        from .person_crop_backfill import backfill
        from .body_mask_backfill import restore_masks
        recover(self, db, scan, source)
        restore_masks(self, db, scan, source)
        backfill(db, scan, source, self.config)

    def _load(self):
        if self.model is None:
            if self.factory is None:
                from .sapiensid_backend import SapiensIDFaces
                self.factory=lambda config,paths: SapiensIDFaces(config,paths,load_detector=False)
            from .profiling import pipeline_timing
            with pipeline_timing('sapiensid_model_load'):
                self.model=self.factory(self.config,self.paths)

    def abort(self):
        self.deferred=None
        self.deferred_bytes=0
        # Failed inference may leave CUDA/session state unusable. A later scene
        # must acquire a fresh owner, even if closing this owner also fails.
        resources=[('abort person preparation',self.pipeline),('close failed person model',self.model)]
        self.pipeline=self.model=None
        cleanup([('release pending quality frames',self._release_quality),
                 ('release queued pose frames',self._close_pose_frames),
                 *[(name,resource.close) for name,resource in resources if resource is not None]])

    def flush(self):
        try:
            self._flush_pose()
            self._finish_quality()
            if self.pipeline is not None:self.pipeline.flush()
        except BaseException:
            self.abort();raise

    def collect_frame(self,db,scan,index,image,*,seconds=0.):
        try:
            self._flush_pose()
            self._finish_quality()
            return self._collect_frame(db,scan,index,image,seconds=seconds)
        except BaseException:
            self.abort();raise

    def collect_records(self,db,scan,index,image,rows,*,seconds=0.,frame_owner=None,defer=True,fresh=True):
        """Prepare fresh faces without rereading or committing them per cue."""
        image._recognition_scan = scan
        if defer and self.deferred is None:self.deferred=[]
        try:
            if self.config.data['sapiensid']['enabled']:
                self._load()
                if self.context_source is not None:
                    image._recognition_pose_source = (self.context_source, self.model)
                if callable(getattr(self.model, 'detect_many', None)):
                    size = image.width*image.height*3+4096
                    limit = self.config.data['execution']['scan_queue_bytes']//4
                    if self.pose_frames and self.pose_bytes+size > limit:self._flush_pose()
                    if self.quality_bytes + self.pose_bytes + size > limit:
                        self._finish_quality()
                    if size <= limit:
                        from .frame_ownership import Lease
                        lease = frame_owner.retain(image) if frame_owner is not None else Lease(image.copy())
                        lease.image._recognition_scan = scan
                        if lease.image is not image and hasattr(image,'_recognition_cue_signature'):
                            lease.image._recognition_cue_signature = image._recognition_cue_signature
                        if hasattr(image,'_recognition_pose_source'):
                            lease.image._recognition_pose_source = image._recognition_pose_source
                        self.pose_frames.append((db, scan, index, lease.image, rows, seconds, fresh, lease))
                        self.pose_bytes += size
                        # The adapter still chunks its own detector forwards.
                        frames = getattr(self.model, 'pose_window', self.config.data['sapiensid']['pose']['batch_size'])
                        if len(self.pose_frames) >= frames:
                            self._flush_pose()
                        return
            self._finish_quality()
            return self._collect_frame(db,scan,index,image,rows=rows,fresh=fresh,seconds=seconds)
        except BaseException:
            self.abort();raise

    def _flush_pose(self):
        if not self.pose_frames:return
        try:
            from .body_observations import enabled, repair_projections
            if enabled(self.config) and any(not frame[6] for frame in self.pose_frames):
                # A completed body cue may only be missing its face projection.
                # Repair these before invoking the detector on the remaining batch.
                pending = []
                for frame in self.pose_frames:
                    db, scan, cue, image, rows, seconds, fresh, lease = frame
                    done = not fresh and db.execute('SELECT 1 FROM body_cues WHERE scan=? AND contract=? AND cue=?',
                                                   (scan,self.body_contract,cue)).fetchone()
                    if done:
                        self._finish_quality()
                        with db:
                            repair_projections(db,self.config,scan,cue=cue)
                    else:
                        pending.append((db,scan,cue,image,rows,seconds,True,lease))
                completed = {id(frame[7]) for frame in pending}
                for frame in self.pose_frames:
                    if id(frame[7]) not in completed:
                        frame[7].close()
                self.pose_frames = pending
                if not pending:
                    return
            frames = [(image, [checked_detection(json.loads(r['geometry'])) for r in rows])
                      for _, _, _, image, rows, _, _, _ in self.pose_frames]
            from .review_inference import observe
            with observe((f[1],f[2],f[3]) for f in self.pose_frames):
                self._consume_pose_batch(frames)
        finally:
            self._close_pose_frames()

    def _consume_pose_batch(self,frames):
        from .body_observations import enabled
        self.model.detect_many(frames)
        # Only the owner runs models and records cues. Consume all CPU
        # results for the previous window before activating these frames.
        ready = enabled(self.config) and all(frame[6] for frame in self.pose_frames)
        self._finish_quality(gather=ready)
        if ready:
            self._collect_body_batch()
            return
        for db, scan, index, image, rows, seconds, fresh, _ in self.pose_frames:
            self._collect_frame(db, scan, index, image, rows=rows,fresh=fresh, seconds=seconds)

    def _collect_body_batch(self):
        from .body_collection import quality
        resize = BodyResize.from_data(self.config.data)
        settings = self.config.data['sapiensid']['collection']
        frames = []
        for db, scan, cue, image, rows, seconds, fresh, _ in self.pose_frames:
            faces, people, matches = self._collect_frame(db, scan, cue, image, rows=rows,
                fresh=fresh, seconds=seconds, capture=True)
            frames.append((db, scan, cue, image, rows, seconds, faces, people, matches))
        from .body_overlap import cue_masks
        masks = [cue_masks(frame[7]) for frame in frames]
        jobs = ((frame[3], (index, person, frame[7])) for index, frame in enumerate(frames)
                for person in frame[7])
        offset = len(self.quality_batch[1]) if self.quality_batch else 0
        def measure(image, task):
            index, person, people = task
            return offset + index, quality(image, person, people, settings, resize, masks=masks[index])
        from collections import deque
        measured = list(self.quality_batch[3]) if self.quality_batch else []
        measured.extend([] for _ in frames)
        pending = deque()
        stage = self.pipeline.stage
        for image, task in jobs:
            while pending and (len(pending) >= 2 * stage.workers or not stage.can_submit(image, extra=16384)):
                index, value = pending.popleft().result()
                measured[index].append(value)
            if stage.can_submit(image, extra=16384):
                pending.append(stage.submit(measure, image, task, extra=16384))
            else:
                index, value = measure(image, task)
                measured[index].append(value)
        # Transfer frame leases to a single bounded window. CpuStage owns
        # independent worker copies and handles cancellation on failure.
        previous = self.quality_batch
        if previous is None:
            self.quality_batch = (self.pose_frames, frames, masks, measured, pending)
        else:
            self.quality_batch = (previous[0] + self.pose_frames, previous[1] + frames,
                                  previous[2] + masks, measured, pending)
        self.quality_bytes += self.pose_bytes + sum(
            item[0].nbytes for group in masks for item in group.values() if item is not None)
        self.pose_frames, self.pose_bytes = [], 0
        if not pending or stage.workers <= 1 or self.quality_bytes >= self.config.data['execution']['scan_queue_bytes']//4:
            self._finish_quality(gather=True)

    def _release_quality(self):
        batch, self.quality_batch = self.quality_batch, None
        self.quality_bytes = 0
        if batch is not None:
            cleanup([lease.close for *_, lease in batch[0]])

    def _finish_quality(self, *, gather=False):
        if self.quality_batch is None:
            return
        from .body_collection import collect
        from . import kim_window
        _, frames, masks, measured, pending = self.quality_batch
        retain = False
        try:
            while pending:
                index, value = pending.popleft().result()
                measured[index].append(value)
            if gather:
                target = kim_window.window(self.config, self.model)
                # Retain only complete same-scan CPU windows. Pressure, checkpoints
                # and the end of a scene always drain a partial group.
                if (len(frames) < target and len(frames) + len(self.pose_frames) <= target
                        and self.quality_bytes + self.pose_bytes < self.config.data['execution']['scan_queue_bytes']//4
                        and all(frame[1] == frames[0][1] for frame in self.pose_frames)):
                    retain = True
                    return
            scores = kim_window.measurements(self.config, self.model, self.pipeline.stage, frames, masks)
            for frame, values, frame_masks, records in zip(frames, measured, masks, scores, strict=True):
                db, scan, cue, image, rows, seconds, faces, people, matches = frame
                collect(self.pipeline, db, self.model, self.config, scan, cue, seconds, image, rows, faces,
                        expected=self.body_contract, captured=(people, matches, values, frame_masks),
                        kim_records=records)
        finally:
            if not retain:
                self._release_quality()

    def pending_bytes(self):
        # Completed inference waits for the same atomic face/body checkpoint.
        return self.pose_bytes+self.quality_bytes+self.deferred_bytes

    def take_records(self):
        self.flush()
        records,self.deferred=self.deferred or [],None
        self.deferred_bytes=0
        return records

    @pipeline_stage('body_sqlite_checkpoint')
    def _flush_resume(self,db):
        self.resume_bytes=self.resume_cues=0
        if self.resume_rows:
            # Detach sealed rows before writing. A failed transaction must
            # resume from durable evidence, never retry during cleanup.
            rows, self.resume_rows = self.resume_rows, []
            with db:
                self.write_records(db, rows)

    def _write(self,db,rows):
        if self.deferred is not None:
            for row in rows:
                _,metadata,vector,crop=row
                self.deferred_bytes+=(len(crop or b'')+getattr(vector,'nbytes',len(vector) if isinstance(vector,bytes) else 0)
                                      +len(str(metadata))+256)
                self.deferred.append(row)
        elif self.resume_rows is not None:
            self.resume_rows.extend(rows);self.resume_cues+=1
            self.resume_bytes+=sum(len(crop or b'')+getattr(vector,'nbytes',0)+len(str(metadata))+256
                                   for _,metadata,vector,crop in rows)
            if (self.resume_cues>=self.config.data['execution']['checkpoint_cues'] or
                    self.resume_bytes>=self.config.data['execution']['scan_queue_bytes']//4):
                self._flush_resume(db)
        else:
            with db:
                self.write_records(db,rows)

    @pipeline_stage('body_sqlite_write')
    def write_records(self,db,rows):
        from .body_observations import save_records
        save_records(db,self.config,rows)

    def _collect_frame(self,db,scan,index,image,*,rows=None,fresh=False,seconds=0.,capture=False):
        if not self.config.data['sapiensid']['enabled']:return
        from .body_observations import enabled,repair_projections
        if enabled(self.config) and not fresh and db.execute(
                'SELECT 1 FROM body_cues WHERE scan=? AND contract=? AND cue=?',
                (scan,self.body_contract,index)).fetchone():
            with db:repair_projections(db,self.config,scan,cue=index)
            return
        self._load();expected=self.person_contract
        if rows is None:rows=list(db.execute('SELECT id,geometry,rejected FROM observations WHERE scan=? AND cue=? ORDER BY id',(scan,index)))
        faces=[checked_detection(json.loads(r['geometry'])) for r in rows]
        from .body_observations import enabled
        if enabled(self.config):
            from .crowd_context import attach_context
            attach_context(self.model,image,scan,index,seconds,db=db,contract=self.body_contract)
            from .review_inference import observe
            with observe([(scan,index,image)]):
                self.model.detect(image,faces=faces)
            from .body_collection import collect
            if self.pipeline is None:
                from .person_pipeline import PreparedCollector
                self.pipeline=PreparedCollector(self.config,self.model,writer=self._write)
            if capture:
                return faces, tuple(self.model.frame_people), tuple(self.model.face_matches)
            collect(self.pipeline,db,self.model,self.config,scan,index,seconds,image,rows,faces, expected=self.body_contract)
            return
        from .review_inference import observe
        with observe([(scan,index,image)]):
            self.model.detect(image,faces=faces)
        if callable(getattr(self.model,'person_input',None)) and callable(getattr(self.model,'embed_inputs',None)):
            if self.pipeline is None:
                from .person_pipeline import PreparedCollector
                self.pipeline=PreparedCollector(self.config,self.model,writer=self._write)
            self.pipeline.collect(db,image,rows,faces,fresh=fresh)
            return
        pending=[];eligible=[]
        for row,face in zip(rows,faces):
            if row['rejected'] is not None:
                continue
            if not fresh and has_direct(db, row['id'], expected):
                continue
            metadata=self.model.observation_quality(image,face)
            vector=crop=None
            if metadata['identity_rejection'] is None:
                eligible.append((len(pending),face))
                if self.config.data['sapiensid']['storage']['retain_person_crops'] and self.config.data['storage']['crop_policy']=='all':
                    with image.crop(metadata['person']['bounds']) as person:
                        output=BytesIO();person.save(output,format='PNG')
                        if output.tell()<=self.config.data['storage']['max_crop_bytes']:
                            crop=output.getvalue()
                        else:
                            metadata=dict(metadata,crop_status='byte_budget_exceeded')
            pending.append([row['id'],metadata,vector,crop])
        size=self.config.data['sapiensid']['execution']['batch_size']
        for start in range(0,len(eligible),size):
            batch=eligible[start:start+size]
            batch_faces=[face for _,face in batch]
            embed_batch=getattr(self.model,'embed_faces',None)
            vectors=(embed_batch(image,batch_faces) if embed_batch else
                     [self.model.embed(image,face) for face in batch_faces])
            if len(vectors)!=len(batch):
                raise ValueError('SapiensID batch returned an invalid feature count.')
            for (index,_),vector in zip(batch,vectors):
                pending[index][2]=vector
        # Nothing from a partially failed cue becomes durable.
        self._write(db,pending)


def audit_input(detector,image,face,path):
    """Export exact pre-normalization RGB input and measured model geometry."""
    details=detector.observation_quality(image,face)
    if details['identity_rejection'] is not None:return details
    resize = getattr(detector, 'resize', BodyResize())
    return _audit_prepared(image,face,details,detector.audit_input(image,face),path,resize)


def audit_person(detector,image,person,path,*,face=None,details=None):
    from .sapiensid_v1 import prepare_person_input
    resize = getattr(detector, 'resize', BodyResize())
    bounds,points=detector.person_geometry(image,person,face)
    from .person_geometry import encoder_crop
    mask = person.get('pose_refinement', {}).get('encoder_mask')
    with encoder_crop(image,bounds,mask) as crop:prepared=prepare_person_input(crop,points,resize)
    return _audit_prepared(image,face,dict(details or {},person=person),prepared,path,resize)


def _audit_prepared(image,face,details,prepared,path,resize):
    from PIL import Image
    from .alignment_audit import _png
    from .person_audit import export as export_annotations
    batch,points,mask=prepared
    pixels=((batch[0].detach().cpu().permute(1,2,0).numpy()+1)*127.5).clip(0,255).round().astype('uint8')
    target=path.with_name(path.name+'-person-input.png')
    normalized_points=points[0].detach().cpu().tolist()
    with Image.fromarray(pixels) as png:
        _png(png,target)
        annotations=export_annotations(image,png,face,details['person'],normalized_points,path,resize)
    mask_path=path.with_name(path.name+'-person-mask.png')
    with Image.fromarray(mask[0].detach().cpu().numpy().astype('uint8')*255) as png:_png(png,mask_path)
    return dict(details,input_file=target.name,mask_file=mask_path.name,
                normalized_keypoints=normalized_points,**annotations)


def retained_report(db,observation,config,directory,name,*,geometry,crops=None):
    from .person_signal import read
    from .identity_report import _image
    from .retained_annotations import export as annotate
    expected=contract(config)
    row=read(db,observation,expected)
    if row is None:
        return dict(status='missing_current_evidence',contract=expected)
    metadata=json.loads(row['metadata'])
    if row['crop'] is None and crops is not None:
        from .body_observations import contract as body_contract
        source=db.execute('SELECT id FROM body_observations WHERE face=? AND contract=? ORDER BY id LIMIT 1',(observation,body_contract(config))).fetchone()
        if source:
            row=dict(row);row['crop']=crops.body(source[0])
    from .person_anchor import pixel_gate
    def annotations(rgb,path):
        person=metadata.get('person')
        if not isinstance(person,dict):
            return dict(status='missing_person_geometry',file=None)
        return annotate(rgb,path,geometry,person.get('bounds'),pose=True,keypoints=person.get('keypoints'))
    return dict(status=row['status'],contract=expected,metadata=metadata,
                anchor_pixel_gate=pixel_gate(metadata,config.data['sapiensid']['identities']),
                image=_image(row['crop'],directory/('person-'+name),annotate=annotations))
