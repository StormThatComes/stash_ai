from collections import deque
from types import SimpleNamespace
import numpy as np
import pytest
from stash_ai.recognition.person_pipeline import PreparedCollector


def collector(model):
    pipeline=PreparedCollector.__new__(PreparedCollector)
    pipeline.db=None
    pipeline.step=2
    pipeline.model=SimpleNamespace(embed_inputs=model)
    pipeline.cues=deque()
    pipeline.jobs=[]
    pipeline.probes=[]
    return pipeline


def test_cross_cue_batches_keep_local_rivals_and_flush_partial():
    calls, written=[],[]
    def embed(inputs):
        calls.append(len(inputs))
        return inputs
    p=collector(embed)
    p.writer=lambda db,records:written.extend(records)
    for i,v in enumerate(np.eye(3,4096,dtype=np.float32)):
        meta=dict(_body=dict(cue=i),quality=dict(foreground_probe=dict(mode='audit')),
                  _pending_probe=p.queue_probe(v))
        p.cues.append(dict(remaining=0,sealed=True,rows=[[str(i),meta,v,None]]))
        p.commit()
    assert len(written)==2
    p.flush()
    assert calls==[2,1] and len(written)==3
    for _,m,_,_ in written:
        assert '_pending_probe' not in m and '_probe' not in m
        assert m['quality']['foreground_probe']['rival_score'] is None


def test_invalid_result_never_partially_releases_a_batch():
    p=collector(lambda items:items[:1])
    v=np.ones(4096,dtype=np.float32)
    ticket=p.queue_probe(v)
    with pytest.raises(ValueError,match='feature count'):
        p.queue_probe(v)
    assert ticket==[]


def test_read_sweep_exercises_each_setting_without_mutation(tmp_path):
    import json
    from zipfile import ZipFile
    from benchmarks.body_read_sweep import sweep, key
    from stash_ai.recognition.database import FaceDatabase
    from tests.test_recognition_body_identity import configuration, scene
    c=configuration(tmp_path)
    with FaceDatabase(c.database) as state:
        scan=scene(state.connection,c)[0]['scan']
        state.connection.commit()
    with ZipFile(tmp_path/'sample.zip','w') as archive:
        archive.writestr('scenes.json',json.dumps([{'scan':key('s',scan)}]))
    before=c.database.read_bytes()
    reports=list(sweep(c,tmp_path/'sample.zip'))
    assert len(reports)==6 and all(item['identical'] for item in reports)
    assert c.database.read_bytes()==before


def test_cpu_reuse_requires_live_exact_match_and_invocation_scope():
    from stash_ai.recognition.runtime import shared_cpu_sessions,session
    class Session:
        def __init__(self,*args,**kwargs):pass
        def get_providers(self):return ['CPUExecutionProvider']
    ort=SimpleNamespace(SessionOptions=SimpleNamespace,InferenceSession=Session)
    config=SimpleNamespace(data=dict(models=dict(device='cpu')))
    def get(model=b'same',threads=1):
        return session(config,model,runtime_info=(ort,['CPUExecutionProvider']),cpu_threads=threads)[0]
    with shared_cpu_sessions():
        first=get()
        assert get() is first
        assert get(threads=2) is not first
        assert get(b'other') is not first
    assert get() is not first
