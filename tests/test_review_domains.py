import json
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from stash_ai.recognition.review_inference import recording
from stash_ai.recognition.review_domains import write
from stash_ai.recognition.body_observations import contract
from tests.test_deferred_body import (FaceDatabase, MediaClient, SpriteInput, Backend, gpu_memory,
    resident_models, setup, scan_scene, settings)


@pytest.mark.parametrize('deferred,extra',[(False,False),(False,True),(True,True)])
def test_challenge_is_separate_and_supports_spilled_encoder_pass(tmp_path,monkeypatch,deferred,extra):
    pytest.importorskip('torch')
    pytest.importorskip('torchvision')
    c=settings(tmp_path)
    c.data['execution'].update(gpu_model_policy='sequential', deferred_body_bytes=int(deferred))
    monkeypatch.setattr(gpu_memory,'reclaim',lambda:None)
    events,client=[],MediaClient()
    with resident_models.scope(c), FaceDatabase(c.database) as state, SpriteInput(client,client.scene,c) as source:
        scan,_=scan_scene(state,'scope',client.scene,c,'ns',source,Backend)
        db=state.connection
        run=state.start_run('scope',[],{})
        collector,_=setup(c,events)
        with recording(True,state,run,c,variants=extra):
            assert collector.enrich(db,scan,source)==3
        collector.close()
        if deferred:
            assert events.index('pose closed')<min(i for i,e in enumerate(events) if isinstance(e,tuple))
        rows=list(db.execute('SELECT quality,embedding FROM body_observations'))
        assert len(rows)==3 and all('_review_vectors' not in q and len(v)==4096*4 for q,v in rows)
        assert not db.execute('SELECT 1 FROM body_input_pairs').fetchone()
        dest=tmp_path/'scores.zip'
        with ZipFile(dest,'w') as z:
            counts=write(z,SimpleNamespace(db=db,contract=contract(c),has_body=True),{'1':dict(id=scan)})
        with ZipFile(dest) as z:
            data=list(map(json.loads,z.open('body-variants.jsonl')))
        if extra:
            assert counts==dict(observations=3,full=3,masked=3,exclusive=3)
            assert all(len(r['cosines'])==3 and not r['nearest_peer'] for r in data)
            assert sum(e[1] for e in events if isinstance(e,tuple))==9
        else:
            assert not counts and not data
            assert sum(e[1] for e in events if isinstance(e,tuple))==3
