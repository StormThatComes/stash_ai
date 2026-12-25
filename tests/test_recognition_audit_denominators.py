import json
import numpy as np
import pytest
from stash_ai.recognition import detection_comparison as compare, pose_mask_capture as capture


def test_replacement_is_atomic(monkeypatch):
    masks = capture.FrameMasks(None)
    p={}
    a=np.ones((480,640),bool)
    monkeypatch.setattr(capture,'MAX_BYTES',76800)
    for k in ('raw','cleaned','cleaned'):
        masks.save(p,k,a)
    assert masks.bytes==76800
    for stage in ('raw','cleaned'):
        with pytest.raises(ValueError):
            masks.save(p,stage,np.ones((1000,1000),bool))
        assert masks.bytes==76800 and masks.mask(p,'cleaned').all()
    masks.save(p,'raw',~a)
    assert masks.bytes==38400 and list(masks.stages(p))==['raw']


def test_body_only_and_missing_points(tmp_path):
    pair=dict(body_only=True,body=[0,0,10,10],mask=[[1,2,True],[14,2,False]])
    path=tmp_path/'labels.json'
    row=dict(scene='01',cue=7,pairs=[pair])
    path.write_text(json.dumps([row]))
    assert compare.labels(path)[0]['scene']=='1'
    record=dict(source_dimensions=[15,20],cue_index=7,faces=[])
    item,=compare.evaluate(record,[],[pair])
    assert (item['samples'],item['unavailable'],item['scored'],item['mask_correct'])==(2,2,0,0)
    assert compare.evaluate(record,[dict(bounds=pair['body'])],[pair])[0]['outcome']=='body_found'
    for sample in ([9999,9999,False],[1,2,False]):
        with pytest.raises(ValueError,match='Cue 7'):
            compare.evaluate(record,[],[dict(pair,mask=pair['mask']+[sample])])
    path.write_text(json.dumps([row,dict(row,scene='1')]))
    with pytest.raises(ValueError,match='duplicate'):
        compare.labels(path)
