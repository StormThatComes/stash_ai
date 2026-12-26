"""Bounded CPU preparation/JPEG work around one caller-owned inference stage."""
from .encoder_resize import face_filter
from .profiling import pipeline_bind, pipeline_stage, file_stage, pipeline_timing
from contextlib import contextmanager
from contextvars import ContextVar
from collections import deque
from concurrent.futures import ThreadPoolExecutor, Future
import threading
from itertools import islice

from stash_ai.runtime.cancellation import Cancellation, use
from stash_ai.runtime.cleanup import cleanup
from stash_ai.runtime import shutdown


_executor = ContextVar('recognition_pixel_executor', default=None)
_VISIBILITY_BYTES = 4*256*256*4 + 25*112*112 + 3*120*120  # FaceOcc, encoder maps and optional profile input.


@contextmanager
def shared_workers(workers):
    with ThreadPoolExecutor(workers, thread_name_prefix='recognition-pixels') as executor:
        token = _executor.set(executor)
        try:
            yield
        finally:
            _executor.reset(token)


_PIXEL_TASKS = dict(measure='body_quality', _prepare_job='body_prepare',
                    prepare='face_prepare', prepare_face='face_prepare',
                    align='face_align', encode='face_encode', pixels='visibility',
                    visibility_pixels='visibility')


class OwnedFuture(Future):
    """The reservation follows the result until its consumer takes it."""
    def __init__(self,stage,function=None):
        super().__init__();self.stage=stage
        self.task = _PIXEL_TASKS.get(getattr(function, '__name__', ''), 'other')

    @pipeline_stage('pixel_result_wait')
    def result(self,timeout=None):
        try:
            with pipeline_timing('pixel_wait/' + self.task):
                return super().result(timeout)
        finally:
            if self.done():self.stage.retire(self)

    def cancel(self):
        # The executor owns cancellation and the lifetime of copied images.
        return False


class CpuStage:
    def __init__(self, workers, limit):
        self.workers, self.limit = workers, limit
        self.executor = None
        self.cancel = Cancellation()
        self.pending = {}
        self.images = {}
        self.bytes = self.peak_bytes = 0
        self.lock = threading.Lock()
        from .host_memory import current
        self.host=current()

    def _acquire_image(self, image):
        key=id(image)
        with self.lock:
            if key not in self.images:
                size=image.width*image.height*3*8
                if self.host is not None:self.host.replace(('pixels',id(self)),self.bytes+size,required=True)
                try:self.images[key]=[image,image.copy(),0,size]
                except BaseException:
                    if self.host is not None:self.host.replace(('pixels',id(self)),self.bytes)
                    raise
                self.bytes+=size
                self.peak_bytes=max(self.peak_bytes,self.bytes)
            entry=self.images[key];entry[2]+=1
            return key,entry[1]

    def _release_image(self, key):
        with self.lock:
            entry=self.images[key];entry[2]-=1
            if not entry[2]:
                del self.images[key];self.bytes-=entry[3];entry[1].close()
                if self.host is not None:self.host.replace(('pixels',id(self)),self.bytes)

    @pipeline_stage('pixel_prepare')
    def _call(self, function, image, value, key, cache):
        try:
            from .inference_cache import using
            task = _PIXEL_TASKS.get(getattr(function, '__name__', ''), 'other')
            with use(self.cancel),using(cache),file_stage('pixel_work/' + task):
                return function(image, value)
        finally:
            self._release_image(key)

    def submit(self, function, image, value, *, extra=0):
        """Submit owned CPU pixels; inference and database work stay on caller."""
        size = image.width*image.height*3*8 + extra + 4096
        self.cancel.check()
        if self.workers <= 1 or size > self.limit:
            future = Future()
            future.set_result(function(image,value))
            return future
        if self.executor is None:
            shutdown.require_idle()
            self.executor = _executor.get() or ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix='recognition-pixels')
            self.shared = self.executor is _executor.get()
        if not self.can_submit(image,extra=extra):
            raise BufferError('Consume recognition CPU results before submitting another job.')
        key,owned = self._acquire_image(image)
        future=OwnedFuture(self,function)
        try:
            with self.lock:
                if self.host is not None:self.host.replace(('pixels',id(self)),self.bytes+extra+4096,required=True)
                self.pending[future]=extra+4096
                self.bytes+=extra+4096
                self.peak_bytes=max(self.peak_bytes,self.bytes)
        except BaseException:
            self._release_image(key)
            raise
        try:
            from .inference_cache import current
            job = self.executor.submit(pipeline_bind(self._call),function,owned,value,key,current())
        except BaseException:
            self._release_image(key)
            self.retire(future)
            raise
        def completed(done):
            if done.cancelled():
                self._release_image(key)
                Future.cancel(future);self.retire(future)
            else:
                try:value=done.result()
                except BaseException as error:future.set_exception(error)
                else:future.set_result(value)
        job.add_done_callback(completed)
        return future

    def can_submit(self,image,*,extra=0):
        with self.lock:
            image_size=0 if id(image) in self.images else image.width*image.height*3*8
            return (self.bytes+image_size+extra+4096<=self.limit and
                    (self.host is None or image_size+extra+4096<=self.host.available()))

    def retire(self,future):
        with self.lock:
            self.bytes-=self.pending.pop(future,0)
            if self.host is not None:self.host.replace(('pixels',id(self)),self.bytes)

    def ordered(self, function, image, values, *, extra=0):
        size = image.width*image.height*3*8 + extra + 4096
        capacity = max(1,min(self.workers*2,self.limit//size))
        pending = deque()
        try:
            for value in values:
                while pending and (len(pending)>=capacity or not self.can_submit(image,extra=extra)):
                    yield pending.popleft().result()
                # Nested preparation may share a stage with an outer iterator.
                # Its results stay reserved; use the existing scalar fallback.
                if not self.can_submit(image,extra=extra):
                    yield function(image,value)
                    continue
                pending.append(self.submit(function,image,value,extra=extra))
            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                try:future.result()
                except BaseException:pass

    def ordered_frames(self, function, jobs, *, extra=0):
        """Bound independent pixel jobs across cue boundaries, preserving input order."""
        pending = deque()
        try:
            for image, value in jobs:
                while pending and (len(pending) >= 2*self.workers or not self.can_submit(image, extra=extra)):
                    yield pending.popleft().result()
                if self.can_submit(image, extra=extra):
                    pending.append(self.submit(function, image, value, extra=extra))
                else:
                    yield function(image, value)
            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                try:
                    future.result()
                except BaseException:
                    pass

    def close(self):
        self.cancel.cancel()
        if self.executor is not None and self.shared:
            from concurrent.futures import wait
            with self.lock:
                futures = list(self.pending)
            if futures:
                wait(futures)
        elif self.executor is not None:
            shutdown.call(lambda: self.executor.shutdown(wait=True, cancel_futures=True), self)
        with self.lock:
            self.pending.clear();self.bytes=0
            if self.host is not None:self.host.replace(('pixels',id(self)),0)


# Only the non-Kim compatibility path fills gaps from the initial ellipse.
_ELLIPSE_FIELDS = frozenset("""
    sharpness sharpness_normalized sharpness_pixels sharpness_contrast sharpness_noise
    regional_sharpness regional_sharpness_regions regional_detail
    directional_sharpness directional_sharpness_angle directional_sharpness_tiles
    detail_sharpness detail_sharpness_method detail_sharpness_tiles sharpness_preview
    sharpness_algorithm focus_sharpness motion_sharpness sharpness_confidence sharpness_split_method
    sharpness_split_status sharpness_split_reason sharpness_split_diagnostics face_edge_retry
    sharpness_space sharpness_input_size sharpness_method portrait_sharpness face_sharpness_256
""".split())
_ELLIPSE_SCORES = _ELLIPSE_FIELDS | {'texture_sharpness', 'texture_sharpness_regions', 'face_texture',
                                      'legacy_tile_supported'}


def finish_ellipse(image, entry, config):
    if entry['ellipse_pending']:
        from .foreground_quality import diagnostics
        from .quality import assess
        with diagnostics(config.data['detection'].get('quality_diagnostics', False)):
            entry['quality'].update(assess(image, entry['face'], face_filter(config.data)))
        entry['ellipse_pending'] = False


def apply_visibility(image, entry, measurement, config):
    quality = entry['quality']
    if config.data['detection'].get('measure_kim_blur'):
        # The masked and ellipse scores cover different pixels. Do not fill
        # gaps with the ellipse, even if a custom assessor already measured it.
        if not entry['ellipse_pending']:
            for key in _ELLIPSE_SCORES:
                quality.pop(key, None)
        entry['ellipse_pending'] = False
        quality.update(measurement)
        quality.setdefault('texture_sharpness', None)
        quality.setdefault('texture_sharpness_regions', 0)
        return

    if entry['ellipse_pending'] and not _ELLIPSE_FIELDS.issubset(measurement):
        finish_ellipse(image, entry, config)
    quality.update(measurement)
    # A visibility-only provider cannot substitute ellipse texture for a required masked score.
    texture_measured = isinstance(measurement.get('face_texture'), dict) and {
        'texture_sharpness', 'texture_sharpness_regions'} <= measurement.keys()
    if not texture_measured:
        quality.update(texture_sharpness=None, texture_sharpness_regions=0, face_texture=None)
    preview = quality.get('sharpness_preview')
    if (preview and 'texture_layout' in preview
            and (not texture_measured or not measurement.get('sharpness_preview'))):
        quality['sharpness_preview'] = {k:v for k,v in preview.items() if k != 'texture_layout'}
    if measurement.get('sharpness_method') == 'faceocc_mask' and 'regional_detail' not in measurement:
        # Older/custom providers can supply a semantic score without its regional evidence.
        # The ellipse replay cannot supply regions for that different input.
        quality.update(regional_sharpness=None, regional_sharpness_regions=0, regional_detail=None)
        preview = quality.get('sharpness_preview')
        if preview and 'regional_layout' in preview:
            quality['sharpness_preview'] = {k:v for k,v in preview.items() if k != 'regional_layout'}


def prepare_record(image,pair,config,cue,assess,rejection,geometry_contract):
    index,face=pair
    from .foreground_quality import diagnostics
    from .quality import assess as standard_assess, assess_geometry
    from .pose_policy import measurement_required
    defer = assess is standard_assess and measurement_required(config)
    evaluate = assess_geometry if defer else assess
    with diagnostics(config.data['detection'].get('quality_diagnostics',False)):
        quality=evaluate(image,face,face_filter(config.data))
    quality['mesh_isolated'] = getattr(face, 'mesh_isolated', False)
    quality['geometry_contract']=geometry_contract(face,cue)
    policy=config.data['detection']
    # Admission uses the prepared encoder pixels, after optional FaceOcc masks.
    policy=dict(policy,min_sharpness=0.,profile_min_sharpness=0.,sharpness_mode='legacy')
    floor=policy.get('candidate_score_threshold')
    if floor is not None and face.score<=policy['score_threshold']:
        quality['query_only']=True
        quality['query_only_reason']='weak_face_detection'
    reason=('face_detection_score' if face.score<=(policy['score_threshold'] if floor is None else floor)
            else rejection(quality,policy))
    if reason=='face_too_small' and policy.get('small_query_min_pixels') is not None:
        from .face_recovery import small_query
        if small_query(quality,policy,rejection):
            reason=None
    entry = dict(index=index,face=face,quality=quality,reason=reason,tensor=None,
                 visibility_input=None,vector=None,crop=None,
                 ellipse_pending=defer and 'sharpness' not in quality)
    if reason is not None:
        finish_ellipse(image, entry, config)
    return entry


class CueVisibility:
    """Small inference results keyed by owned cue pixels and original detection."""
    def __init__(self,values):self.values=values
    def measure_many(self,items):return [self.values[id(image),id(face)] for image,face in items]
    def measure(self,image,face):return self.values[id(image),id(face)]


def recognition_pixels(image, entry, backend):
    """Prepare the real encoder input once; reuse its tensor for inference."""
    pixels = getattr(backend, 'embedding_pixels', None)
    if not callable(pixels):return None
    if entry['tensor'] is None:
        entry['tensor'] = backend.prepare_embedding(image, entry['face'])
    return pixels(entry['tensor'])


def needs_visibility(entry, backend, config):
    if entry['reason'] is None:
        return True
    # Retain semantic Kim scores for geometrically valid faces rejected by earlier gates.
    return (config.data['detection'].get('measure_kim_blur') and getattr(backend, 'kim_blur', None) is not None
            and entry['quality'].get('alignment_valid', False))


def _visibility_pixels(image, entry, config, backend):
    from .visibility import prepare_measurement, VisibilityGeometryError
    try:
        rgb = recognition_pixels(image, entry, backend)
        policy = config.data['detection']
        return prepare_measurement(image, entry['face'], policy['min_face_source_fraction'],
                                   recognition_pixels=rgb, defer_source_check=True,
                                   region_mode=policy['visibility_region'], method=face_filter(config.data))
    except VisibilityGeometryError as error:
        return error


def _early_visibility(visibility, config, stage):
    # supports_prepared() may open ONNX sessions. Never probe it on a worker
    # or open a lazy session just to plan optional input preparation.
    from .visibility import LazyVisibility, FaceVisibility
    from .pose_policy import measurement_required
    if stage.workers <= 1 or visibility is None or not measurement_required(config):
        return 0
    if isinstance(visibility, LazyVisibility):
        provider = visibility.model if visibility.model is not None else visibility.factory
        if provider is not FaceVisibility and not isinstance(provider, FaceVisibility):
            return 0
    elif callable(getattr(visibility, 'supports_prepared', None)):
        return 0
    if not callable(getattr(visibility, 'measure_prepared_many', None)):
        return 0
    return min(8, stage.limit // (4 * (_VISIBILITY_BYTES + 4096)))


def cue_visibility(frames,prepared,visibility,config,stage,backend=None):
    from .pose_policy import measurement_required
    from .visibility import VisibilityGeometryError, VisibilityError
    if not measurement_required(config) or visibility is None:return visibility
    requests=[(image,e) for (_,_,image),entries in zip(frames,prepared) for e in entries if needs_visibility(e, backend, config)]
    if not requests:return visibility
    values={}
    many=getattr(visibility,'measure_many',None)
    prepared_many=getattr(visibility,'measure_prepared_many',None)
    supports=getattr(visibility,'supports_prepared',None)
    use_prepared=callable(prepared_many) and (not callable(supports) or supports())
    step=max(1,min(8,stage.limit//(_VISIBILITY_BYTES+4096)))
    def pixels(image, entry):
        return _visibility_pixels(image, entry, config, backend)

    # Keep one bounded producer active during inference. The iterator owns
    # worker futures and drains them if an earlier model call fails.
    from contextlib import closing, nullcontext
    missing = [(image, entry) for image, entry in requests if entry.get('visibility_input') is None]
    batches = closing(stage.ordered_frames(pixels, missing, extra=_VISIBILITY_BYTES)) if use_prepared else nullcontext()
    with batches as stream:
        for start in range(0,len(requests),step):
            chunk=requests[start:start+step]
            if use_prepared:
                inputs = []
                for _, entry in chunk:
                    item, entry['visibility_input'] = entry.get('visibility_input'), None
                    inputs.append(next(stream) if item is None else item)
                measured = prepared_many(inputs)
            elif callable(many):measured=many([(image,entry['face']) for image,entry in chunk])
            else:
                measured=[]
                for image,entry in chunk:
                    try:measured.append(visibility.measure(image,entry['face']))
                    except VisibilityGeometryError as error:measured.append(error)
            if len(measured)!=len(chunk):raise VisibilityError('Recognition visibility returned an incompatible batch.')
            if use_prepared:
                from .face_recovery import retry
                measured = [retry(image,entry,v,config,backend,prepared_many) for (image,entry),v in zip(chunk,measured)]
            values.update(((id(image),id(entry['face'])),value) for (image,entry),value in zip(chunk,measured))
    return CueVisibility(values)


def process(image, faces, backend, visibility, config, cue, *, assess, rejection, crop_bytes, geometry_contract, stage=None, defer_embeddings=False, defer_encoding=False, prepared_records=None, mesh_peer_boxes=()):
    """Yield complete face records; caller checkpoints only after the whole cue."""
    from .quality import blur_rejection
    from .models import normalized_embedding
    from .pose_policy import measurement_required
    from .visibility import VisibilityError, VisibilityGeometryError, cached
    from stash_ai.runtime.cleanup import closing
    from .models import with_mesh_context
    if prepared_records is None:
        faces = with_mesh_context(faces, check_wide=config.data['detection'].get('mesh_crop_retry',False),
                                  peer_boxes=mesh_peer_boxes)
    settings = config.data['execution']
    owned_stage = stage is None
    stage = stage or CpuStage(settings['scan_cpu_workers'], settings['scan_queue_bytes']//2)
    prepare_embedding = getattr(backend, 'prepare_embedding', None)
    embed_prepared = getattr(backend, 'embed_prepared_many', None)
    prepared_supported = callable(prepare_embedding) and callable(embed_prepared)
    prepared_visibility = callable(getattr(visibility,'measure_prepared_many',None))

    def prepare(pixels, pair):
        return prepare_record(pixels,pair,config,cue,assess,rejection,geometry_contract)

    def visibility_pixels(pixels, entry):
        if entry['visibility_input'] is None:
            entry['visibility_input'] = _visibility_pixels(pixels, entry, config, backend)
        return entry

    def align(pixels, entry):
        if entry['tensor'] is None:
            entry['tensor'] = prepare_embedding(pixels, entry['face'])
        if not measurement_required(config) and callable(getattr(backend,'embedding_pixels',None)):
            from .foreground_quality import face_geometry
            entry['quality'].update(face_geometry(pixels, entry['face'],
                recognition_pixels=backend.embedding_pixels(entry['tensor']), method=face_filter(config.data),
                diagnostics=config.data['detection'].get('quality_diagnostics',False)))
        return entry

    @pipeline_stage('face_crop_encode')
    def encode(pixels, entry):
        if entry['reason'] is None:
            details = {}
            options={'retain':False} if config.data['storage']['crop_policy']=='selected' else {}
            entry['crop'], bounds = crop_bytes(pixels, entry['face'], limit=config.data['storage']['max_crop_bytes'], details=details,**options)
            entry['quality'].update({key: details.pop(key) for key in tuple(details) if key.startswith('evidence_')})
            entry['quality'].update(crop_bounds=bounds, crop_encoding=details)
            import hashlib
            if entry['crop'] is not None:entry['quality']['evidence_crop_sha256'] = hashlib.sha256(entry['crop']).hexdigest()
            else:entry['quality']['crop_status']='on_demand'
        return entry

    def encode_jobs(entries):
        pending=[];consumed=0
        extra=config.data['storage']['max_crop_bytes']
        for entry in entries:
            while consumed<len(pending) and not stage.can_submit(image,extra=extra):
                pending[consumed].result();consumed+=1
            if stage.can_submit(image,extra=extra):
                pending.append(stage.submit(encode,image,entry,extra=extra))
            else:
                # An outer preparation iterator owns the remaining reservations.
                # This entry is consumed directly into the caller's cue batch.
                future=Future();future.set_result(encode(image,entry));pending.append(future)
                consumed=len(pending)
        return pending

    try:
        with closing((entry for entry in prepared_records) if prepared_records is not None else stage.ordered(prepare, image, enumerate(faces), extra=_VISIBILITY_BYTES if prepared_visibility else 0), name='close scan preparation') as stream:
            batch_size = max(1, min(32, max(settings['scan_cpu_workers']*2, settings['recognizer_batch_size']),
                stage.limit//(3*112*112*4 + config.data['storage']['max_crop_bytes'] + 4096)))
            while batch := list(islice(stream, batch_size)):
                visible = [entry for entry in batch if needs_visibility(entry, backend, config)]
                if visible and measurement_required(config):
                    if visibility is None:
                        raise VisibilityError('Recognition visibility gate requires a visibility model.')
                    supports = getattr(visibility,'supports_prepared',None)
                    use_prepared = prepared_visibility and (not callable(supports) or supports())
                    if use_prepared:
                        with closing(stage.ordered(visibility_pixels,image,visible,extra=_VISIBILITY_BYTES),
                                     name='close visibility preparation') as prepared:
                            visible = list(prepared)
                    for offset in range(0,len(visible),8):
                        chunk = visible[offset:offset+8]
                        many = getattr(visibility,'measure_many',None)
                        if use_prepared:
                            measurements = visibility.measure_prepared_many([e['visibility_input'] for e in chunk])
                        elif callable(many):
                            measurements = many([(image,e['face']) for e in chunk])
                        else:
                            measurements = []
                            for entry in chunk:
                                try:
                                    measurements.append(visibility.measure(image,entry['face']))
                                except VisibilityGeometryError as error:
                                    measurements.append(error)
                        if len(measurements) != len(chunk):
                            raise VisibilityError('Recognition visibility returned an incompatible batch.')
                        for entry, measurement in zip(chunk,measurements):
                            entry['visibility_input'] = None
                            if isinstance(measurement,VisibilityGeometryError):
                                from .face_recovery import retry, subreason
                                if use_prepared:
                                    measurement=retry(image,entry,measurement,config,backend,visibility.measure_prepared_many)
                                else:
                                    entry['quality'].setdefault('visibility_failure',subreason(measurement))
                            if isinstance(measurement,VisibilityGeometryError):
                                finish_ellipse(image, entry, config)
                                entry['reason'] = entry['reason'] or 'face_visibility_unmeasurable'
                                entry['quality'].update(measurement.diagnostics)
                                continue
                            if isinstance(measurement,BaseException):
                                raise measurement
                            if not isinstance(measurement,dict) or not cached(measurement, config.data['detection']['faceocc_logit_threshold']):
                                raise VisibilityError('Recognition visibility gate received an invalid measurement.')
                            if measurement.get('sharpness_method') == 'faceocc_mask':
                                entry['kim_support'] = measurement.get('sharpness_preview')
                            if entry['reason'] is not None:
                                continue
                            apply_visibility(image, entry, measurement, config)
                            if measurement['visible_face_fraction'] < config.data['detection']['min_visible_face_fraction']:
                                entry['reason'] = 'face_occluded'
                if config.data['detection'].get('measure_kim_blur'):
                    from . import kim_blur, kim_policy
                    masked = measurement_required(config)
                    records = kim_blur.grouped(getattr(backend, 'kim_blur', None), batch,
                        lambda model, item: kim_blur.face(model, image, item['face'], item.get('kim_support'), masked=masked))
                    for entry, record in zip(batch, records, strict=True):
                        entry['quality']['kim_blur'] = record
                        failed = kim_policy.failure(record, config.data['detection'])
                        if failed:
                            entry['reason'] = entry['reason'] or 'face_' + failed
                accepted = [entry for entry in batch if entry['reason'] is None]
                # JPEG workers can overlap owner-thread inference. Their owned
                # copies stay alive through cancellation and deferred cue commits.
                if prepared_supported:
                    with closing(stage.ordered(align, image, accepted, extra=3*112*112*4),
                                 name='close face alignment preparation') as aligned:
                        accepted = list(aligned)
                # Kim is authoritative. Only compare other scores once, on
                # the final encoder support and after the Kim checks pass.
                for entry in accepted:
                    entry['reason'] = blur_rejection(entry['quality'], config.data['detection'])
                accepted = [entry for entry in accepted if entry['reason'] is None]
                encoded = encode_jobs(batch)
                if prepared_supported:
                    step = settings['recognizer_batch_size']
                    if defer_embeddings:
                        for entry in accepted:
                            entry['vector'] = entry['tensor']
                    for offset in range(0, 0 if defer_embeddings else len(accepted), step):
                        chunk = accepted[offset:offset+step]
                        vectors = embed_prepared([e['tensor'] for e in chunk])
                        if len(vectors) != len(chunk):
                            raise ValueError('Face recognizer returned an incompatible output batch.')
                        for entry, value in zip(chunk, vectors):
                            entry['vector'] = normalized_embedding(value, backend.dimensions).astype('<f4').tobytes()
                else:
                    for entry in accepted:
                        entry['vector'] = normalized_embedding(backend.embed(image, entry['face']), backend.dimensions).astype('<f4').tobytes()
                for entry, future in zip(batch,encoded):
                    crop = future if defer_encoding else future.result()['crop']
                    yield (entry['index'], entry['face'], entry['quality'], entry['reason'], entry['vector'], crop)
    finally:
        if owned_stage:
            cleanup([('stop recognition pixel workers', stage.close)])


def cue_batches(frames, maximum, limit):
    """Transfer prefetched images, or own one copy of an expiring source crop."""
    from .frame_ownership import CueBatch
    pending, size = CueBatch(), 0
    transferred = getattr(frames, 'transfers_images', False)
    try:
        for index, cue, image in frames:
            required = image.width*image.height*3*8 + 4096
            if transferred:
                owned = image
            else:
                try:owned = image.copy()
                finally:image.close()
            try:
                if pending and (len(pending) >= maximum or size+required > limit):
                    yield pending
                    pending.close()
                    pending, size = CueBatch(), 0
                pending.add(index, cue, owned)
                owned = None
                size += required
                if required > limit:
                    yield pending
                    pending.close()
                    pending, size = CueBatch(), 0
            finally:
                # The next transferred frame can already be in hand when a
                # caller stops while consuming the previous microbatch.
                if owned is not None:owned.close()
        if pending:
            yield pending
    finally:
        pending.close()


def process_cues(batch, backend, visibility, config, *, stage, **callbacks):
    """Cross-cue embedding batches; the coordinator remains the inference owner."""
    from .models import normalized_embedding
    supported = (callable(getattr(backend,'prepare_embedding',None)) and
                 callable(getattr(backend,'embed_prepared_many',None)))
    records, positions, tensors = [], [], []
    step=config.data['execution']['recognizer_batch_size']
    def infer():
        if not tensors:
            return
        vectors=backend.embed_prepared_many(tensors)
        if len(vectors)!=len(tensors):
            raise ValueError('Face recognizer returned an incompatible output batch.')
        for row,value in zip(positions,vectors):
            row[4]=normalized_embedding(value,backend.dimensions).astype('<f4').tobytes()
        positions.clear();tensors.clear()
    def finished():
        for index,cue,values in records:
            for row in values:
                if isinstance(row[5],Future):
                    row[5] = row[5].result()['crop']
            yield index,cue,values
    retained=0
    detect_many = getattr(backend, 'detect_faces_many', None)
    maximum = config.data['execution']['detector_batch_size']
    detector = getattr(backend, 'ort_detector', None)
    if detector is not None and getattr(detector, 'dynamic_batch', None) is False:
        maximum = max(maximum, min(4, len(batch)))
    faces_by_frame = []
    prepared = [None] * len(batch)
    pending = deque()

    early = _early_visibility(visibility, config, stage) if len(batch) > 1 else 0

    def prepare_face(pixels, task):
        cue, pair, ahead = task
        entry = prepare_record(pixels, pair, config, cue, callbacks['assess'],
                               callbacks['rejection'], callbacks['geometry_contract'])
        if ahead and needs_visibility(entry, backend, config):
            from .profiling import pipeline_count
            with pipeline_timing('visibility_prepare_ahead'):
                entry['visibility_input'] = _visibility_pixels(pixels, entry, config, backend)
            pipeline_count('visibility_prepared_ahead')
        return entry

    def consume():
        position, future = pending.popleft()
        prepared[position].append(future.result())

    retained_faces = 0
    for start in range(0, len(batch), maximum):
        chunk = batch[start:start+maximum]
        images = [image for _, _, image in chunk]
        if len(batch)>1 and maximum>1 and callable(detect_many):
            detections = detect_many(images)
            if len(detections) != len(images):
                raise ValueError('Face detector returned an incompatible output batch.')
        else:
            detections = [backend.detect(image) for image in images]
        # CPU preparation for this detector block overlaps inference of the next.
        for offset, faces in enumerate(detections):
            position = start + offset
            faces = sorted(faces, key=lambda face: tuple(face.row))
            faces_by_frame.append(faces)
            retained_faces += len(faces)
            if len(batch) == 1 or retained_faces*(3*112*112*4+4096) > config.data['execution']['scan_queue_bytes']//4:
                continue
            from .models import with_mesh_context
            faces = faces_by_frame[position] = with_mesh_context(faces, check_wide=config.data['detection'].get('mesh_crop_retry',False))
            prepared[position] = []
            _, cue, image = chunk[offset]
            for pair in enumerate(faces):
                while pending and (len(pending) >= 2*stage.workers or not stage.can_submit(image)):
                    consume()
                ahead = early > 0 and stage.can_submit(image, extra=_VISIBILITY_BYTES)
                if ahead:
                    early -= 1
                future = stage.submit(prepare_face, image, (cue, pair, ahead),
                                      extra=_VISIBILITY_BYTES if ahead else 0)
                pending.append((position, future))
    while pending:
        consume()
    if all(entries is not None for entries in prepared):
        visibility = cue_visibility(batch, prepared, visibility, config, stage, backend)
    for position,(index, cue, image) in enumerate(batch):
        faces=faces_by_frame[position]
        values=[]
        from stash_ai.runtime.cleanup import closing
        with closing(process(image,faces,backend,visibility,config,cue,
                     stage=stage,defer_embeddings=supported,defer_encoding=True,prepared_records=prepared[position],**callbacks),name='close deferred cue') as cue_records:
            for result in cue_records:
                row=list(result);values.append(row)
                retained+=(config.data['storage']['max_crop_bytes'] if row[3] is None else 0)+4096
                if supported and row[3] is None:
                    positions.append(row);tensors.append(row[4])
                    if len(tensors)>=step:
                        infer()
        records.append((index,cue,values))
        if retained >= config.data['execution']['scan_queue_bytes']//2:
            infer()
            yield from finished()
            records=[];retained=0
    infer()
    yield from finished()
