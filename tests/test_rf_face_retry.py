import json
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest

from benchmarks.kim_retry_review import cohort
from stash_ai.recognition import rf_workflow
from stash_ai.recognition.prompt_recovery import face_inputs
from stash_ai.recognition.rf_selection import Decoder, Replay
from tests.test_recognition_rf_workflow import BOX, pipeline, pose_points, rf


@pytest.mark.parametrize('case', ['ok','no_face','two_faces','budget','missing_joint','negative',
                                  'overlap','cleaned','weak','unresolved'])
def test_distinct_face_crop_with_original_guards_and_replay(monkeypatch, case):
    model = pipeline(rf_sam_fallback=False, rf_roi_padding=.1,
                     max_retry_jobs_per_cue=1 if case == 'budget' else 4)
    collection = dict(enabled=True, measure_kim_blur=True, min_person_pixels=10, min_keypoints=3)
    model.config = SimpleNamespace(data=dict(sapiensid=dict(collection=collection,pose=dict(refinement=model.settings))))
    face = SimpleNamespace(box=[30,15,12,12], landmarks=[])
    faces = [] if case == 'no_face' else [face]
    if case == 'two_faces':
        faces.append(SimpleNamespace(box=[40,25,10,10], landmarks=[]))
    calls = []
    raw = np.zeros((100,160),bool)
    raw[12:65,22:55] = True
    if case == 'missing_joint':
        raw[21,36] = False
    def extract(workflow, image, roi):
        calls.append(roi)
        return [] if len(calls) == 1 else [rf.Proposal(7, raw.copy(), .98)]
    monkeypatch.setattr(rf_workflow, 'extract', extract)
    def assess(value):
        mask, score = value
        if case == 'cleaned':
            mask[21,36] = False
        return (True,score), mask, BOX, None, {}
    with Image.new('RGB',(160,100)) as image, face_inputs([(image,faces)]):
        boxes = [BOX, [48,10,120,90]] if case in ('unresolved','overlap') else [BOX]
        state = rf_workflow.Frame(model,image,boxes)
        state.pool, state.matches = [], {}
        state.kim_faces = {0:face} if faces else {}
        if case == 'overlap':
            peer = np.zeros_like(raw)
            peer[40:80,49:90] = True
            state.matches[1] = rf.Proposal(2,peer,.9)
        record = dict(first_pass_pixels=pose_points().tolist(), support_indices=[0,5] if case=='weak' else [0,5,6,11,12])
        positive = pose_points()[[0,5]]
        negative = [[40,32]] if case=='negative' else []
        _, checks, _ = Decoder(state).select(0,assess,positive,negative,record)
        if case != 'ok':
            assert checks[0][3] and 'rf_roi' not in record
            assert len(calls) == (0 if case=='unresolved' else 1 if case in ('no_face','two_faces','budget','weak') else 2)
            return
        assert len(calls) == 2 and calls[1] not in [BOX, calls[0]]
        assert state.trace[0]['local_retry']['kind'] == 'kim_face_crop'
        assert state.trace[0]['local_retry']['result'] == 'matched'
        details = dict(record, rf_pose=state.trace[0], **checks[0][4])
        replay = Replay(model, image)
        assert np.array_equal(replay.predict_record(details, [], [])[0], raw)
        raw[30,30] = False
        assert Replay(model,image).predict_record(details, [], []) is None


def test_frozen_cohort_counts_only_accepted_same_owner_with_valid_kim(tmp_path):
    face = dict(id='f', scene='1', cue=1, member='p', kind='face')
    reason = 'person_kim_blur_unavailable'
    body = dict(id='b',scene='1',cue=1,face='f',kind='body',rejection=reason,
                quality=dict(rf_quality=dict(reason='no_person_instances'),collection_failures=[reason]))
    def save(name, *rows):
        path = tmp_path/name
        with ZipFile(path,'w') as archive:
            archive.writestr('observations.jsonl','\n'.join(map(json.dumps,[face,*rows])))
        return path
    old = save('old.zip',body)
    body.update(member='p',rejection=None, decision=dict(status='accepted'),
                quality=dict(rf_local_retry=dict(kind='kim_face_crop',face_crop='candidate',face_linked=True,
                    result='matched',mask_valid=True,kim_available=True),rf_quality=dict(foreground=True)))
    assert cohort(old,save('new.zip',body))['recovered_owners']==['p']
    assert cohort(old,save('dup.zip',body,body))['counts']['ambiguous_or_missing']==1
    body['member']='other'
    assert cohort(old,save('other.zip',body))['counts']['different_owner']==1
    body['quality']['rf_quality']['fallback']=True
    assert cohort(old,save('fallback.zip',body))['counts']['not_recovered']==1


def test_missing_instance_replay_across_fresh_scan_requires_unique_face_measurements(tmp_path):
    reason = 'person_kim_blur_unavailable'
    def save(name, duplicate=False):
        face = dict(id=name, scene='1', cue=4, seconds=2, member='p', kind='face',
                    quality=dict(pixels=60., alignment_error=.02, pose_deviation=.1))
        body = dict(id='b'+name, scene='1', cue=4, seconds=2, face=name, kind='body', rejection=reason,
                    quality=dict(rf_quality=dict(reason='no_person_instances'), collection_failures=[reason]))
        rows = [face,body]
        if duplicate:
            rows.append(dict(face,id='other'))
        path = tmp_path/(name+'.zip')
        with ZipFile(path,'w') as archive:
            archive.writestr('observations.jsonl','\n'.join(map(json.dumps,rows)))
        return path
    old = save('old')
    assert cohort(old,save('new'))['cases'][0]['match'] == 'unique_face_measurement'
    assert cohort(old,save('duplicate',True))['counts']['ambiguous_or_missing'] == 1
