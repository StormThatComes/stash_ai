import json
from zipfile import ZipFile

import pytest

from benchmarks.contact_calibration import review
from stash_ai.recognition.contact_attachment import assessment, attach
from tests.test_contact_anatomy import candidate, temporal


@pytest.mark.parametrize('trial',['face_contact','shoulder_axis'])
def test_new_paths_stay_auxiliary_and_require_temporal_evidence(trial):
    check = candidate('confirmed' if trial=='face_contact' else 'head_shoulder_mismatch')
    upper = check['same_frame']['upper_body']
    if trial=='face_contact':
        upper['peers'][0].update(face_edge_only=False,face_fraction=.067)
    else:
        upper['head_error']=.125
    assert 'independent_neighbour' in assessment(check)['calibration']['blockers']
    assert not assessment(check)['eligible']
    check['temporal']=temporal()
    assert assessment(check)['reason']=='corroborated_'+trial
    d={1:dict(status='withheld',person=None,reason='unconfirmed_contact_face')}
    attach([dict(id=1,scan='s',cue=1,face_person='a')],d,{1:check},{'a':'p'})
    assert d[1]['reference_scope']=='none' and d[1]['role']=='auxiliary'
    check['temporal']['neighbours'][0]['credible_rival']=True
    upper['peers'][0]['landmark_contact']=True
    upper['mask']['max_gap']=.01
    result=assessment(check)
    assert not result['eligible']
    assert set(result['calibration']['blockers']) >= {'peer_landmarks','mask_continuity','independent_neighbour'}


@pytest.mark.parametrize('field',['face_fraction','pose_fraction'])
def test_partial_peer_geometry_does_not_pass(field):
    check = candidate('confirmed')
    check['same_frame']['upper_body']['peers'][0][field]=None
    result = assessment(check)
    assert not result['eligible'] and result['reason']=='missing_contact_fraction'
    assert field.replace('fraction','contact') in result['calibration']['blockers']


def test_missing_local_geometry_is_unknown():
    result=assessment({'same_frame':{'reason':'same_frame_evidence_unavailable'}})
    assert not result['eligible'] and result['head_points'] is None
    assert result['reason']=='local_measurement_missing'


def test_review_does_not_infer_labels_from_omissions(tmp_path):
    path=tmp_path/'report.zip'
    with ZipFile(path,'w') as archive:
        archive.writestr('goals.json', json.dumps(dict(groups=[])))
        rows=[dict(scene='s',cue=1,id='f',kind='face',member='p')]
        rows.extend(dict(scene='s',cue=1,id=k,kind='body',face='f',
                         decision=dict(reason='unconfirmed_contact_face')) for k in 'ab')
        archive.writestr('observations.jsonl','\n'.join(map(json.dumps,rows)))
    out=review(path,{'a':'wrong'},controls=1)
    assert out['reviewed']=={'wrong':1} and len(out['observations'])==2
    assert sum(bool(r.get('sampled')) for r in out['observations'])==1
    with pytest.raises(ValueError):
        review(path,{'stale':'correct'})
