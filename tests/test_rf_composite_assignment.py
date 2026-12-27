"""A lower-ranked composite competes for both detector boxes."""
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import pose_refinement_config as rules, rf_instances as rf
from stash_ai.recognition.body_observations import compatible_contracts, contract
from stash_ai.recognition.config import defaults
from stash_ai.recognition.rf_workflow import Frame
from tests.test_recognition_rf_workflow import pipeline


def scene():
    a = np.zeros((100, 140), bool)
    b, bystander = a.copy(), a.copy()
    a[:, 40:100] = True
    a[80:82, 20:41] = True
    b[:75, :40] = True
    b[74:, :10] = True
    b[:2, 40:96] = True
    union = a.copy()
    union[8:26, :40] = True
    bystander[10:90, 110:] = True
    pool = [rf.Proposal(11, a, .81), rf.Proposal(23, b, .69),
            rf.Proposal(0, union, .52), rf.Proposal(45, bystander, .94)]
    return [[7, 0, 100, 100], [0, 0, 97, 100], [110, 10, 140, 90]], pool


def prepare(boxes, pool, **options):
    with Image.new('RGB', (140, 100)) as im:
        state = Frame(pipeline(mode='all', **options), im, boxes)
        state.initial_pool = pool
        state.prepare({})
        return state


@pytest.mark.parametrize('reverse', [False, True])
def test_one_composite_cannot_block_both_stronger_noncompeting_masks(reverse):
    boxes, pool = scene()
    if reverse:
        boxes.reverse()
        pool.reverse()
    state = prepare(boxes, pool)
    assert [state.matches[i].query for i in range(3)] == ([45, 23, 11] if reverse else [11, 23, 45])
    assert state.pool is pool
    for i, record in enumerate(state.trace):
        if state.matches[i].query == 45:
            assert 'composite_query' not in record
        else:
            assert record['composite_query'] == 0
            assert state.margins[i] > state.settings['rf_match_margin']


@pytest.mark.parametrize('variant', ['equal', 'duplicate', 'extra', 'tie', 'opt_out', 'distinct', 'strong'])
def test_preserve_ambiguity_and_existing_assignments(variant):
    boxes, pool = scene()
    if variant == 'equal':
        pool[2].score = pool[1].score
    elif variant == 'duplicate':
        pool[2].mask = pool[0].mask.copy()
    elif variant == 'extra':
        pool.append(rf.Proposal(32, pool[1].mask.copy(), .6))
    elif variant == 'tie':
        boxes[1] = boxes[0]
    elif variant == 'distinct':
        pool[2].mask[20:75, 50:90] = False
    elif variant == 'strong':
        pool[2].score = .98
    state = prepare(boxes, pool, rf_local_retry=variant != 'opt_out')
    expected = rf.separate(rf.match(boxes, pool, state.settings)[0])
    assert {i:p.query for i,p in state.matches.items()} == {i:p.query for i,p in expected.items()}
    assert not any('composite_query' in t for t in state.trace)


def test_composite_policy_preserves_old_measurements_as_rivals_only():
    cfg = SimpleNamespace(data=defaults())
    pose = cfg.data['sapiensid']['pose']
    pose.update(backend='pmpose', detector='rfdetr_xl')
    settings = pose['refinement']
    settings.update(enabled=True, backend='rfdetr_seg_large', rf_mask_first=True, mode='all')
    with rules.previous_frame_ownership(12):
        prior = contract(cfg)
    assert prior != contract(cfg) and prior in compatible_contracts(cfg)[1:]
    settings['rf_local_retry'] = False
    with rules.previous_frame_ownership(12):
        old = contract(cfg)
    assert old == contract(cfg)


def test_projection_includes_query_zero():
    from stash_ai.recognition.fragmentation_records import quality_record
    from stash_ai.recognition.rf_mask_lifecycle import trace
    report = trace(dict(rf_pose=dict(query=4, composite_query=0), mask_instance=4), None, None)
    assert quality_record(dict(rf_quality=report))['rf_quality']['composite_query'] == 0
