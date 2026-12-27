"""Over-limit frames keep their normal detector slots, even on a failed retry."""
from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import pose_refinement_config as rules
from stash_ai.recognition.body_observations import compatible_contracts, contract
from stash_ai.recognition.config import defaults
from tests.test_recognition_rf_workflow import pipeline, prediction, pose_points, mask


def crowded(*, score=.98, shared=0, learned=True, original=False, displaced=None, **options):
    a, b = mask(), mask(60-shared, 110)
    boxes = [[20, 10, 78, 90], [48, 10, 110, 90], [120, 10, 159, 90]]
    first = pose_points()
    second = first + [50, 0]
    raw = prediction([first, second, first+[100,0]])
    if not original:
        raw[1][1] = 0
    calls = []

    def predict(frames):
        calls.append(len(frames))
        if len(calls) == 1:
            return [raw]
        view, (box,) = frames[0]
        assert view.getpixel((40, 50)) == (255,)*3
        assert view.getpixel((74, 50)) == (0,)*3
        trial = prediction(second if learned else first)
        if displaced is not None:
            trial[0][0, displaced] = [52, 50]
        return [trial]

    workflow = pipeline([(31, a, .99), (44, b, score)], SimpleNamespace(batch_size=2, predict_many=predict),
                        rf_max_instances=2, mode='all', min_prompt_points=1, **options)
    with Image.new('RGB', (160, 100)) as image:
        result = workflow.predict(image, boxes)
        assert not hasattr(image, '_rf_overflow')
        assert not hasattr(image, '_rf_exclusions')
        if shared:
            row = result[3][1]
            assert row['mask_valid'] and row['mask_instance'] == 44
            with workflow.mask_frame(image) as replay:
                rebuilt, _ = replay.predict_record(row, [], [])
                assert not (rebuilt & a).any()
                assert np.array_equal(rebuilt, b & ~a)
                assert replay.predict_record(dict(row, rf_overflow_peers=[999]), [], []) is None
    if displaced is not None:
        assert result[1][1, displaced] == 0
    assert not raw[1][1].any() or original
    return result[3], calls


def test_only_the_empty_contact_pose_is_remeasured():
    rows, calls = crowded()
    assert rows[1].get('mask_valid') and rows[1]['mask_instance'] == 44
    assert rows[0]['mask_instance'] == 31 and len(rows) == 3
    assert rows[1]['rf_mask_first_bypass']['pose_retry'] == 'recovered'
    assert calls == [1, 1]


@pytest.mark.parametrize('changes', [dict(score=.60), dict(rf_local_retry=False),
                         dict(max_retry_jobs_per_cue=1), dict(rf_soft_masks=False),dict(original=True)])
def test_overflow_never_relaxes_gates_or_replaces_existing_pose(changes):
    rows, calls = crowded(**changes)
    assert calls == [1]
    assert rows[1]['rf_mask_first_bypass']['reason'] == 'instance_limit'
    if not changes.get('original'):
        assert not rows[1].get('mask_valid')


def test_copied_pose_does_not_restore_prompts():
    rows, calls = crowded(learned=False)
    assert not rows[1].get('mask_valid')
    assert calls == [1, 1]
    assert rows[1]['rf_mask_first_bypass']['pose_retry'] == 'unsupported'


def test_older_overflow_is_only_a_rival():
    cfg = SimpleNamespace(data=defaults())
    pose = cfg.data['sapiensid']['pose']
    pose.update(backend='pmpose', detector='rfdetr_xl')
    pose['refinement'].update(enabled=True, backend='rfdetr_seg_large', rf_mask_first=True,
                              recover_prompt_points=True, mode='all')
    with rules.previous_frame_ownership(3):
        prior = contract(cfg)
    assert prior != contract(cfg)
    assert prior in compatible_contracts(cfg)[1:]


def test_displaced_knee_is_withheld_but_does_not_veto_measured_torso():
    rows, _ = crowded(displaced=13)
    assert rows[1].get('mask_valid')


def test_displaced_shoulder_vetoes_recovery():
    rows, _ = crowded(displaced=5)
    assert not rows[1].get('mask_valid')


def test_retry_diagnostics_report_the_measurement_only():
    from stash_ai.recognition.fragmentation_records import quality_record
    assert quality_record(dict(rf_overflow_pose='unsupported'))['rf_overflow_pose'] == 'unsupported'
    assert 'rf_overflow_pose' not in quality_record(dict(rf_overflow_pose='arbitrary'))


def test_overflow_mask_keeps_the_same_exclusion_as_its_pose():
    rows, _ = crowded(shared=5)
    assert rows[1]['rf_overflow_peers'] == [31]
    assert 'rf_overflow_peers' not in rows[0]
    assert rows[0]['mask_instance'] == 31


def test_pre_exclusion_contract_only_supplies_rivals():
    cfg = SimpleNamespace(data=defaults())
    pose = cfg.data['sapiensid']['pose']
    pose.update(backend='pmpose', detector='rfdetr_xl')
    pose['refinement'].update(enabled=True, backend='rfdetr_seg_large', rf_mask_first=True, mode='all')
    with rules.previous_frame_ownership(5):
        prior = contract(cfg)
    assert prior != contract(cfg)
    assert prior in compatible_contracts(cfg)[1:]
