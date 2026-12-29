"""Non-winning views must agree with the retained owner, including partial torsos."""
from types import SimpleNamespace
import base64

import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import rf_head_retry as retry
from stash_ai.recognition.limb_selection import View
from stash_ai.recognition.prompt_recovery import face_inputs
from stash_ai.recognition.pose_refinement_config import defaults
from tests.test_rf_head_retry import FACE, BOX, pose_points, prediction


def packed(mask):
    return base64.b64encode(np.packbits(mask).tobytes()).decode()


def exercise(anchors, *, peer=None, head=(0, 1, 2), drift=0, conflict=False, reverse=False):
    points = pose_points()
    points[1:3] = points[[2,1]]
    body = prediction(points.copy())
    body[1][:] = .01
    body[1][0, anchors] = .95
    trial = prediction(points.copy())
    trial[1][:] = .01
    trial[1][0, [*anchors, *head]] = .95
    trial[0][0,5,0] += drift
    trial[0][0,0,0] += 1
    trace = dict(variants=[dict(head=0)])
    main = dict(bounds=list(BOX), rf_pose=trace, status='masked', mask_valid=True,
                mask_conflict=conflict, overlap_mask=packed(np.ones((80,40), bool)))
    records = [main]
    if peer:
        mask = np.zeros((80,40), bool)
        mask[-20:] = True
        if peer == 'face':
            mask[8,12] = True
        if peer == 'neck':
            mask[22,16] = True
        records.append(dict(main, rf_pose={}, mask_valid=peer != 'invalid', overlap_mask=packed(mask)))
        def extra(values):
            pair = np.concatenate((values, np.zeros_like(values)))
            return pair[::-1] if reverse else pair

        body = extra(body[0]), extra(body[1]), {k:extra(v) for k,v in body[2].items()}
        if reverse:
            records.reverse()
    cfg = dict(defaults(), max_retry_jobs_per_cue=0)
    workflow = SimpleNamespace(settings=cfg, config=None, refined=SimpleNamespace(joint_quality=cfg))
    before = body[0].copy()
    with Image.new('RGB',(100,100)) as im, face_inputs([(im, [FACE])]):
        im._rf_state = SimpleNamespace(trace=[trace], head_views={0:[(90,View(trial))]})
        retry.recover_heads(workflow, [(im, [])], [(*body, records)])
    np.testing.assert_array_equal(body[0][:,3:], before[:,3:])
    return trace.get('head_retry', {}).get('joints', [])


@pytest.mark.parametrize('anchors', [[5,6], [5,7,11], [5,6,11,12]])
@pytest.mark.parametrize('reverse', [False, True])
def test_one_connected_owner_even_inside_two_boxes(anchors, reverse):
    assert exercise(anchors, peer='clear', reverse=reverse) == [0,1,2]


@pytest.mark.parametrize('peer', ['face', 'neck', 'invalid'])
def test_competing_mask_vetoes_face_or_neck(peer):
    assert not exercise([5,6,11], peer=peer)


def test_partial_support_requires_full_head_and_stable_body():
    assert exercise([5,6]) == [0,1,2]
    assert exercise([5,7,11]) == [0,1,2]
    assert not exercise([5,6], head=[0,1])
    assert not exercise([5,7])
    assert not exercise([5,7,11], drift=12)
    assert not exercise([5,6], conflict=True)
    assert not exercise([5,6], head=[1,2])
    assert exercise([5,6,11], head=[1,2]) == [1,2]


def test_previous_retry_is_a_rival_and_never_a_cache_hit():
    from stash_ai.recognition.config import defaults as config_defaults
    from stash_ai.recognition import body_observations, pose_refinement_config
    from stash_ai.recognition.inference_contracts import pose as key

    config = SimpleNamespace(data=config_defaults())
    pose = config.data['sapiensid']['pose']
    pose.update(backend='pmpose', detector='rfdetr_xl')
    pose['refinement'].update(enabled=True, backend='rfdetr_seg_large', rf_mask_first=True,
                              rf_contact_recovery=True, rf_rotation='adaptive')
    with pose_refinement_config.previous_frame_ownership(16):
        previous = body_observations.contract(config)
        old_key = key(config)
    assert old_key != key(config)
    assert previous != body_observations.contract(config)
    assert previous in body_observations.compatible_contracts(config)[1:]


def overlapping_candidates(count, *, reverse=False):
    from stash_ai.recognition.models import checked_detection
    width=60*count
    bodies,records,faces=[],[],[]
    for i in range(count):
        offset=50*i
        points=pose_points()+[offset,0]
        body=prediction(points)
        body[1][:,:5]=.01
        bodies.append(body)
        values=list(FACE.row)
        for k in (0,4,6,8,10,12):
            values[k]+=offset
        faces.append(checked_detection(values))
        mask=np.zeros((96,width),bool)
        mask[:,offset+8:offset+56]=True
        records.append(dict(bounds=[0,0,width,96],status='masked',mask_valid=True,
                            rf_pose=dict(variants=[{}]),overlap_mask=packed(mask)))
    row=(np.concatenate([r[0] for r in bodies]),np.concatenate([r[1] for r in bodies]),
         {k:np.concatenate([r[2][k] for r in bodies]) for k in bodies[0][2]},records)
    return list(retry._candidates(row,faces[::-1] if reverse else faces,defaults()))


@pytest.mark.parametrize('count',[2,4,8,12])
def test_decode_each_mask_once_and_never_share_across_cues(count):
    first=overlapping_candidates(count)
    second=overlapping_candidates(count,reverse=True)
    for choices in (first,second):
        assert [x[0] for x in choices]==list(range(count))
        owners=[item[2] for item in choices]
        for i,_,mask,_,rivals,_ in choices:
            assert len(rivals)==count-1
            assert {id(m) for _,m in rivals}=={id(m) for m in owners if m is not mask}
    assert not {id(r[2]) for r in first} & {id(r[2]) for r in second}
