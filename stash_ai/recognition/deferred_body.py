"""One sequential scene's private, bounded spool of complete cues and encoder inputs."""
from contextlib import ExitStack, contextmanager
import hashlib
from io import BytesIO
from tempfile import NamedTemporaryFile

import numpy as np

from . import disk_budget, host_memory, inference_cache
from .models import body_embedding
from .profiling import pipeline_count, pipeline_timing


def _freeze(value):
    # The cache codec understands typed arrays. Keep binary masks and PNGs lossless.
    if isinstance(value, bytes):
        return {'__vtt_bytes__': np.frombuffer(value, np.uint8)}
    if isinstance(value, dict):
        return {key: _freeze(v) for key, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_freeze(v) for v in value)
    return value


def _thaw(value):
    if isinstance(value, dict):
        if set(value) == {'__vtt_bytes__'}:
            return value['__vtt_bytes__'].tobytes()
        return {key: _thaw(v) for key, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_thaw(v) for v in value)
    return value


class Spool:
    """Append-only blocks. Cues point to input blocks with integer file offsets."""
    def __init__(self, limit):
        self.limit = limit
        self.resources = ExitStack()
        self.stream = self.resources.enter_context(BytesIO())
        self.host = host_memory.current()
        self.owner = ('deferred_body', id(self))
        self.spilled = False
        self.size = 0

    def close(self):
        try:
            self.resources.close()
        finally:
            if self.host is not None:
                self.host.replace(self.owner, 0)

    def put(self, kind, value):
        raw = inference_cache.pack(value)
        header = kind + len(raw).to_bytes(8, 'big') + hashlib.sha256(raw).digest()
        start = self.size
        end = start + len(header) + len(raw)
        if not self.spilled and (end > self.limit or
                (self.host is not None and not self.host.replace(self.owner, end))):
            file = self.resources.enter_context(NamedTemporaryFile(prefix='recognition-body-'))
            self.resources.enter_context(disk_budget.temporary(file.name))
            disk_budget.check(start, file.name)
            with self.stream.getbuffer() as data:
                file.write(data)
            self.stream.close()
            self.stream = file
            self.spilled = True
            if self.host is not None:
                self.host.replace(self.owner, 0)
            pipeline_count('deferred_body_spills')
        if self.spilled:
            disk_budget.check(end-start, self.stream.name)
        self.stream.write(header)
        self.stream.write(raw)
        self.size = end
        pipeline_count('deferred_body_bytes', end-start)
        return start

    def read(self, offset, *, skip_inputs=False):
        self.stream.seek(offset)
        header = self.stream.read(41)
        if len(header) != 41 or header[:1] not in (b'I', b'C'):
            raise ValueError('Invalid deferred body block.')
        size = int.from_bytes(header[1:9], 'big')
        end = offset + len(header) + size
        if end > self.size:
            raise ValueError('Truncated deferred body block.')
        if skip_inputs and header[:1] == b'I':
            return end, None
        raw = self.stream.read(size)
        if hashlib.sha256(raw).digest() != header[9:]:
            raise ValueError('Invalid deferred body payload.')
        return end, inference_cache.unpack(raw)


class EncoderPass:
    def __init__(self, pipeline, limit):
        self.pipeline = pipeline
        self.spool = Spool(limit)
        self.misses = 0

    def stage(self, inputs):
        """Keep exact cache hits. Only missing CPU tensors need storage."""
        store = inference_cache.current()
        encoder = self.pipeline.model.encoder
        if store is not None:
            prefix = inference_cache.cache_prefix('body_embedding', [encoder.contract, str(encoder.device)])
            keys = [prefix + ':' + inference_cache.fingerprint(v) for v in inputs]
            hits = store.get_many(list(dict.fromkeys(keys)))
            pipeline_count('inference_body_embedding_hits', len(hits))
        else:
            keys, hits = [None] * len(inputs), {}
        result = []
        for key, tensors in zip(keys, inputs, strict=True):
            if key in hits:
                result.append(body_embedding(hits[key]))
            else:
                result.append(self.spool.put(b'I', tuple(t.detach().cpu().numpy() for t in tensors)))
                self.misses += 1
        return result

    def seal(self, rows):
        if not self.misses:
            self.pipeline.publish(rows)
        else:
            self.spool.put(b'C', _freeze(rows))

    def replay(self):
        import torch
        pending, jobs = [], []
        retained = 0
        pipeline = self.pipeline

        def infer():
            if not jobs:
                return
            vectors = pipeline.model.embed_inputs([v for _, _, v in jobs])
            if len(vectors) != len(jobs):
                raise ValueError('Invalid deferred SapiensID feature count.')
            for (record, key, _), vector in zip(jobs, vectors, strict=True):
                record[key] = body_embedding(vector)
            jobs.clear()

        def publish():
            infer()
            for rows in pending:
                if any('_review_vectors' in r[1] for r in rows):
                    from .review_domains import restore
                    restore(self,rows)
                pipeline.publish(rows)
            pending.clear()

        position = 0
        while position < self.spool.size:
            start = position
            position, rows = self.spool.read(start, skip_inputs=True)
            if rows is None:
                continue
            rows = _thaw(rows)
            for record in rows:
                for target, key in ((record, 2), (record[1], '_probe')):
                    if key == '_probe' and key not in target:
                        continue
                    if type(target[key]) is int:
                        _, arrays = self.spool.read(target[key])
                        jobs.append((target, key, tuple(torch.from_numpy(a) for a in arrays)))
                        if len(jobs) == pipeline.step:
                            infer()
            pending.append(rows)
            retained += position - start
            if not jobs or len(pending) >= 2*pipeline.step or retained >= pipeline.stage.limit // 2:
                publish()
                retained = 0
        publish()


@contextmanager
def separate(collector):
    """Only reopenable sequential PMPose stages can be dropped mid-window."""
    from .body_observations import enabled
    from .resident_models import Encoder, Stage
    from .person_pipeline import PreparedCollector
    from . import gpu_memory
    from stash_ai.runtime.shutdown import require_idle
    config, model = collector.config, collector.model
    ex = config.data['execution']
    limit = ex.get('deferred_body_bytes', 0)
    if not (limit and ex['gpu_model_policy'] == 'sequential' and enabled(config)
            and config.data['sapiensid']['pose']['backend'] == 'pmpose'
            and isinstance(getattr(model, 'encoder', None), Encoder)
            and isinstance(getattr(model, 'pose', None), Stage)
            and isinstance(getattr(getattr(model, 'pose_refiner', None), 'model', None), Stage)):
        yield
        return
    if collector.pipeline is None:
        collector.pipeline = PreparedCollector(config, model, writer=collector._write)
    pipeline = collector.pipeline
    work = EncoderPass(pipeline, limit)
    pipeline.deferred = work
    try:
        # A previous scene's exceptional backfill may have reacquired the encoder.
        if model.encoder.model is not None:
            require_idle()
            model.encoder.close()
            gpu_memory.reclaim()
        yield
        pipeline.deferred = None
        if work.misses:
            require_idle()
            with pipeline_timing('deferred_body_release_pose'):
                model.pose.close()
                model.pose_refiner.close()
                model.kim_blur.close()
                gpu_memory.reclaim()
            with pipeline_timing('deferred_body_replay'):
                work.replay()
            model.encoder.close()
            gpu_memory.reclaim()
    finally:
        pipeline.deferred = None
        work.spool.close()
