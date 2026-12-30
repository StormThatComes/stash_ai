import json
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import detection_phases as phases
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.refinement_budget import Budget
from stash_ai.recognition.review_inference import recording, observe, project
from tests.test_extended_review import Catalogue, example, export
from tests.test_recognition_detection_phases import BOX, Pose, RefinedPMPose, Segmenter, defaults
from tests.test_recognition_rf_workflow import mask, rf, pipeline


def test_inference_round_trip_and_cache_independence(tmp_path):
    cfg, plan=example(tmp_path)
    def predict(image):
        pose=Pose(drift=True)
        out=RefinedPMPose(pose,Segmenter(),defaults()).predict(image,[BOX])
        return out,pose.calls
    with Image.new('RGB',(160,100)) as image:
        control,calls=predict(image)
    with FaceDatabase(cfg.database) as state, Image.new('RGB',(160,100)) as image:
        scan=state.connection.execute('SELECT id FROM scans LIMIT 1').fetchone()[0]
        run=state.start_run('scope',[],{})
        with recording(True,state,run,cfg), observe([(scan,1,image)]):
            actual,jobs=predict(image)
            assert phases.active(image) is None
            assert np.array_equal(control[0],actual[0]) and control[3]==actual[3]
            assert jobs==calls
            b=Budget(image,dict(max_retry_jobs_per_cue=2))
            assert b.admit('mask',2) and not b.admit('pose')
            phases.rf_pool(image,0,[rf.Proposal(7,mask(),.91),rf.Proposal(8,mask(60,100),.9)],
                           {7},description='initial assignment')
            phases.rf_mesh(image,[BOX],[np.array([[10.,0.],[0.,10.],[20.,20.]])],
                           np.array([[0,1,2]]),[mask()],'SAM 3D Body')
        assert not hasattr(image,'_review_phases')
        state.connection.commit()
    dest=tmp_path/'trace.zip'
    export(cfg,Catalogue(cfg).context, plan,dest,mode='extended')
    with ZipFile(dest) as z:
        row=json.loads(z.read('inference.jsonl'))
        assert row['cue']==1 and not row['same_run']
        events=row['events']
        people=events[-2]['people']
        assert [p['rejected'] for p in people]==[False,True]
        assert events[-3]['reason']=='shared_retry_budget'
        assert events[-4]['after']==0
        mesh=events[-1]['people'][0]['mesh']
        assert mesh['triangles']==[[[10,0],[0,10],[20,20]]]
        assert mesh['silhouette']==people[0]['mask']
        assert all(sum(x['runs'])==16000 for x in row['masks'])
        names=[s['stage'] for s in events if s.get('stage')]
        for title in ('Masked pose pass','After refinement acceptance','| raw','| islands','| cleaned','| result'):
            assert any(title in name for name in names),names


def test_two_rf_images_and_error_cleanup(tmp_path):
    cfg,_=example(tmp_path)
    with FaceDatabase(cfg.database) as state, Image.new('RGB',(160,100)) as a, a.copy() as b:
        with pytest.raises(RuntimeError,match='simulated'),recording(True,state,'unused',cfg),observe([('a',1,a),('a',2,b)]):
            pipe=pipeline([(7,mask(),.91)])
            pipe.predict(a,[BOX])
            assert any('RF-Seg' in s.title for s in a._review_phases.phases)
            assert len(b._review_phases.phases)==1
            raise RuntimeError('simulated')
        assert not hasattr(a,'_review_phases') and not hasattr(b,'_review_phases')
        assert project(dict(note='https://private',path='secret',mask=b'private'))==dict(note=None,mask=None)
