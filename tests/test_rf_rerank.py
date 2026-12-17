"""RF candidate reconsideration with actual masks, pose admission and replay."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import rf_workflow
from stash_ai.recognition.config import load
from stash_ai.recognition.pose_refinement_config import contract
from stash_ai.recognition.prompt_recovery import face_inputs
from stash_ai.recognition.rf_instances import Proposal
from stash_ai.recognition.rf_single_box import protect
from stash_ai.recognition.tune_editor import Settings, parameter_help
from tests.test_recognition_rf_workflow import pipeline, mask

WIDE = [20, 10, 100, 90]
BOTH = (10, mask(20, 100), .99)
LEFT = (20, mask(), .87)
RIGHT = (30, mask(60, 100), .88)


@pytest.mark.parametrize('reverse', [False, True])
def test_revisit_accepted_assignment_without_extra_segmentation(reverse):
    pool = [BOTH, LEFT, RIGHT]
    model = pipeline(pool[::-1] if reverse else pool, rf_rerank_candidates=True, rf_rotation='off')
    with Image.new('RGB', (160, 100)) as image:
        row = model.predict(image, [WIDE])[3][0]
        assert model.refined.segmenter.frames == 1
        assert row['rf_pose']['query'] == 10 and row['mask_instance'] == 20
        assert row['rf_pose']['separate_queries'] == [20]
        assert row['mask_candidates_evaluated'] == 3 and row['separated']
        assert row['rf_spill'] == 0 and row['mask_pixels'] == int(mask().sum())
        with model.mask_frame(image) as replay:
            raw, _ = replay.predict_record(row, [], [])
            np.testing.assert_array_equal(raw, mask())
        quality = {}
        protect(row, quality)
        assert quality['query_only']  # A rectangular encoder still sees both subjects.


def test_distinct_heads_without_second_pose_or_second_separate_mask():
    model = pipeline([BOTH, LEFT], rf_rerank_candidates=True, rf_local_retry=False, rf_rotation='off')
    faces = [SimpleNamespace(box=[x, 13, 12, 12], landmarks=[]) for x in (29, 68)]
    with Image.new('RGB', (160, 100)) as image, face_inputs([(image, faces)]):
        row = model.predict(image, [WIDE])[3][0]
        assert row['mask_instance'] == 20
        assert not row['separated']  # Two heads alone cannot certify the peer mask.


def test_local_match_does_not_stop_at_highest_iou(monkeypatch):
    original = rf_workflow.extract
    def extract(workflow, image, roi):
        if roi is None:
            return original(workflow, image, roi)
        return [Proposal(*p) for p in (BOTH, RIGHT, LEFT)]
    monkeypatch.setattr(rf_workflow, 'extract', extract)
    model = pipeline([BOTH], rf_rerank_candidates=True, rf_rotation='off')
    faces = [SimpleNamespace(box=[x, 13, 12, 12], landmarks=[]) for x in (29, 68)]
    with Image.new('RGB', (160, 100)) as image, face_inputs([(image, faces)]):
        row = model.predict(image, [WIDE])[3][0]
        assert row['rf_pose']['local_retry']['result'] == 'matched'
        assert row['mask_instance'] == 20 and row['rf_roi'] and row['separated']


def test_do_not_reward_a_smaller_duplicate_or_change_default_selection():
    with Image.new('RGB', (160, 100)) as image:
        for enabled, pool in [(False, [BOTH, LEFT, RIGHT]), (True, [BOTH, LEFT])]:
            model = pipeline(pool, rf_rerank_candidates=enabled, rf_local_retry=False)
            row = model.predict(image, [WIDE])[3][0]
            assert row['mask_instance'] == 10


def test_tune_detection_round_trip_and_cache_identity():
    editor = Settings(load(Path(__file__).resolve().parents[1] / 'facial_recognition.yml'))
    path = 'pose.mask.rf_rerank_candidates'
    assert 'Run detection' in parameter_help(path, editor)
    editor.edit(path, 'true')
    assert editor.effective().data['sapiensid']['pose']['refinement']['rf_rerank_candidates']
    settings = pipeline().settings.copy()
    assert 'rf_rerank_candidates' not in contract(settings)
    assert contract(dict(settings, rf_rerank_candidates=True)) != contract(settings)


def test_reversed_box_reservations_release_only_confirmed_other_cores():
    from stash_ai.recognition.rf_rerank import prepare
    from tests.test_recognition_pose_refinement import pose_points
    left, right = Proposal(*LEFT), Proposal(*RIGHT)
    state = SimpleNamespace(indices=[1, 0], matches={1: right, 0: left}, active={0, 1},
                            image=object(), pool=[left, right], trace=[{}, {}])
    points = np.array([pose_points(), pose_points() + [40, 0]])
    prepare(state, points, [np.array([0, 5, 6])] * 2)
    assert state.matches == {}
    assert state.trace == [{'released_query': 20}, {'released_query': 30}]


def test_two_poses_choose_separate_instances_without_sam():
    model = pipeline([BOTH, LEFT, RIGHT], rf_rerank_candidates=True, rf_local_retry=False,
                     rf_rotation='off', max_foreign_coverage=1., max_negative_prompt_points_per_neighbor=0)
    with Image.new('RGB', (160, 100)) as image:
        rows = model.predict(image, [WIDE, [60, 10, 100, 90]])[3]
        assert [row['mask_instance'] for row in rows] == [20, 30]
        assert all(row['mask_valid'] and not row.get('mask_conflict') for row in rows)
