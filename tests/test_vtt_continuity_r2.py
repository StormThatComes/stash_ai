import json
from types import SimpleNamespace as NS
import numpy as np
from PIL import Image

from stash_ai.inference.sprites import evenly_sample
from stash_ai.recognition import cue_origin, perspective_shots as shots, separated_probe, pose_context, rf_workflow
from stash_ai.recognition.refinement_budget import budget
from tests.test_vtt_bank_top50 import inputs


def test_vtt_indices_survive_sampling_and_queued_crops():
    source=NS(cues=[NS(start=i) for i in range(300)])
    source.origins=cue_origin.origins(source.cues,evenly_sample(range(300),30))
    assert source.origins[:3]==[(0,0,False),(10,10,True),(21,21,True)]
    rows, bank, decisions = inputs()
    with Image.new('RGB',(48,48)) as image:
        state=None
        for i,row in enumerate(rows):
            cue_origin.stamp(source,i,image)
            with image.copy() as im:
                state=shots.advance(im,i,state,evidence=True)
                assert state[1]==i and not state[4]
                data=json.loads(row['quality'])
                cue_origin.record(im,data['quality'])
                row['quality']=json.dumps(data)
    separated_probe.verify(rows,decisions,bank,bank.settings,[],[],scores=NS(face_similarity=np.dot))
    assert decisions['1']['status']=='withheld'
    assert cue_origin.origins([NS(start=i) for i in (0,1,2,14,15)],range(5))[3][2]


def test_fine_cut_survives_coarse_aliasing_and_ignores_exposure():
    check=(np.indices((48,48)).sum(axis=0)%2*255).astype('uint8')
    with Image.fromarray(check) as first, Image.fromarray(255-check) as last:
        before=shots.advance(first,0,None,evidence=True)
        after=shots.advance(last,1,before,evidence=True)
        assert not after[4] and after[1]==1
    assert not shots.fine_discontinuity('00'*2304,'90'*2304)


def test_uncertain_transitions_skip_both_directions_and_unknown_shot_costs_zero(monkeypatch):
    source=NS(cues=range(3))
    source.frames_indices=lambda wanted: ((c,None,Image.new('RGB',(48,48),(50,50,50))) for c in wanted)
    monkeypatch.setattr(pose_context,'capture',lambda *a:None)
    monkeypatch.setattr(pose_context,'eligible',lambda *a:(None,None))
    with Image.new('RGB',(48,48)) as im:
        im._recognition_scan='s'
        im._recognition_pose_source=(source,NS())
        im._recognition_cue_signature=(1,0,*shots.advance(im,1,None,evidence=True)[2:])
        ctx=pose_context.contexts(NS(settings={}),[(im,[])],[(None,)])
        assert ctx=={('s',0):None,('s',2):None}
        im._recognition_cue_signature=(1,None,*im._recognition_cue_signature[2:])
        s=NS(image=im,neighbours=None,settings=dict(max_retry_jobs_per_cue=2))
        rf_workflow._prepare_neighbours(None,[s])
        assert budget(im,s.settings).remaining==2
