from pathlib import Path

import pytest
import yaml

from stash_ai.recognition import detection_phases as phases
from stash_ai.recognition.config import load
from stash_ai.recognition.pose_refinement_config import RF_DEFAULTS
from stash_ai.recognition.tune_editor import Settings, bounds, parameter_help
from tests.test_recognition_detection_tuner import root
from tests.test_recognition_rf_workflow import pipeline
from tests.test_rf_pair_recovery import SPLIT, WIDE
from tests.test_rf_rerank import BOTH, LEFT, RIGHT
from tests.test_rf_seg_rotation import frame


def test_tune_contact_yaml_roundtrip_and_bounds():
    editor = Settings(load(Path(__file__).resolve().parents[1] / 'facial_recognition.yml'))
    names = [name for name in RF_DEFAULTS if name.startswith('rf_contact_')]
    assert len(names) >= 10
    for name in names:
        path = 'pose.mask.' + name
        if name in ('rf_contact_mesh_trigger', 'rf_contact_mesh_preview'):
            from stash_ai.recognition.tune_editor import CHOICES
            choices = ('strict', 'sensitive') if name.endswith('trigger') else ('auto', 'always')
            assert editor.value(path) == choices[0] and CHOICES[path] == choices
            assert len(parameter_help(path, editor).splitlines()) >= 2
            editor.edit(path, 'unknown')
            with pytest.raises(ValueError, match=name):
                editor.effective()
            editor.edit(path, choices[1])
            continue
        if name == 'rf_contact_mesh_mode':
            assert editor.value(path) == 'single' and parameter_help(path, editor)
            from stash_ai.recognition.tune_editor import CHOICES
            assert CHOICES[path] == ('single', 'adaptive', 'dual')
            editor.edit(path, 'unknown')
            with pytest.raises(ValueError, match='rf_contact_mesh_mode'):
                editor.effective()
            editor.edit(path, 'dual')
            continue
        assert not editor.value(path)
        assert len(parameter_help(path, editor).splitlines()) >= 2
        editor.edit(path, '12' if name == 'rf_contact_reserve_jobs' else 'true')
    path = 'pose.mask.rf_contact_reserve_jobs'
    assert bounds(path) == (0, 1024)
    for invalid in ('-1', '1.2', '1025'):
        with pytest.raises(ValueError):
            editor.edit(path, invalid)
    config = editor.effective()
    mask = yaml.safe_load(config.source)['pose']['mask']
    for name in names:
        assert mask[name] == config.data['sapiensid']['pose']['refinement'][name] == editor.value('pose.mask.' + name)


def test_tune_previews_and_budget_do_not_change_pair_selection():
    model = pipeline(SPLIT, rf_contact_recovery=True, rf_contact_rank=True, rf_rotation='quarter',
                     rf_local_retry=False, max_retry_jobs_per_cue=2, rf_contact_reserve_jobs=2)
    with frame() as image, phases.capture(image, backend='pmpose') as history:
        result = model.predict(image, [WIDE])
        assert len(result[3]) == 2
        assert result[3][0]['retry_budget']['used'] == {'rf_pair_pose': 2}
        assert any('contact pair for pose verification' in p.title for p in history.phases)
        assert 'local pair accepted' in history.people[0].note
        assert 'reserved jobs=2' in history.people[0].note
        assert 'ranked pairs=' in history.people[0].note
        assert 'jobs left=0' in history.people[0].note
        with history.render(image, len(history.phases)-1) as rendered:
            assert rendered.height > image.height
    with frame() as image:
        assert model.predict(image, [WIDE])[3] == result[3]


def test_budget_reason_and_preservation_are_visible():
    model = pipeline(SPLIT, rf_contact_recovery=True, rf_rotation='off',
                     max_retry_jobs_per_cue=1, rf_local_retry=False)
    with frame() as image, phases.capture(image) as history:
        model.predict(image, [WIDE])
        assert 'local pair kept original (budget)' in history.people[0].note


def test_rerank_remeasures_selected_mask(monkeypatch):
    from stash_ai.recognition import rf_pose_risk
    calls = []
    def unsupported(mask, points, valid, *, diagnostic=None):
        calls.append(int(mask.sum()))
        return .25 if mask.sum() == LEFT[1].sum() else 0
    monkeypatch.setattr(rf_pose_risk, 'unsupported', unsupported)
    model = pipeline([BOTH, LEFT, RIGHT], rf_rerank_candidates=True, rf_contact_roi_retry=True, rf_rotation='off')
    with frame() as image:
        row = model.predict(image, [WIDE])[3][0]
        assert row['mask_instance'] == LEFT[0]
        assert calls[0] == BOTH[1].sum() and calls[-1] == LEFT[1].sum()
        assert 'unsupported_area' in row['rf_pose']['contact_signals']


def test_multi_person_weak_hints_are_crops_only():
    from stash_ai.recognition.rf_detector_retry import candidates
    from stash_ai.recognition.rf_contact_roi import nearby
    from stash_ai.recognition.rf_instances import Proposal
    from stash_ai.recognition.rf_workflow import Frame
    from tests.test_rf_detector_retry import model
    owner = model(rf_contact_recovery=True)
    pose = owner.config.data['sapiensid']['pose']
    boxes = [[20, 10, 60, 90], [110, 30, 150, 70], [42, 30, 80, 85]]
    hints = candidates(pose, (160, 100), boxes, [.96, .91, .5], [0, 1], boxes[:2])
    assert hints == [(boxes[2], .5)]
    with frame() as image:
        image._rf_detector_candidates = hints
        state = Frame(owner.pose_refiner, image, boxes[:2])
        roi, hint = nearby(state, Proposal(*SPLIT[0]))
        assert hint['box'] == boxes[2] and roi[2] >= 80
    pose['refinement']['rf_contact_recovery'] = False
    assert candidates(pose, (160, 100), boxes, [.96, .91, .5], [0, 1], boxes[:2]) is None


def test_recheck_keeps_an_equivalent_already_separated_pair():
    from stash_ai.recognition.rf_contact_rank import improves
    workflow = pipeline(SPLIT, rf_rotation='off', rf_recover_pair=True)
    with frame() as image:
        row = workflow.predict(image, [WIDE])
    report = {}
    assert not improves(row, row, [0, 1], workflow.settings, report)
    assert report['previous_support'] == report['proposed_support'] > 0
    assert improves(row, row, [0], workflow.settings, {})


def test_rtmo_crop_restores_source_coordinates_and_reserves_jobs():
    from types import SimpleNamespace
    import numpy as np
    import torch
    from stash_ai.recognition.rf_contact_rtmo import cropped
    from stash_ai.recognition.rf_workflow import Frame
    from stash_ai.recognition.refinement_budget import budget
    workflow = pipeline(rf_contact_roi_retry=True, max_retry_jobs_per_cue=8)
    def predict(im, **kwargs):
        return [SimpleNamespace(keypoints=SimpleNamespace(xy=torch.ones(1,17,2), conf=torch.ones(1,17)),
                                boxes=SimpleNamespace(conf=torch.ones(1)))]
    workflow.contact_rtmo = SimpleNamespace(predict=predict)
    mask = np.zeros((100, 160), bool)
    mask[30:70, 65:85] = True
    with frame() as image:
        state = Frame(workflow, image, [WIDE])
        trace = {}
        (_, xy, _, _), = cropped(state, mask, trace)
        assert xy[0, 0].tolist() == [n + 1 for n in trace['rtmo_crop'][:2]]
        assert not list(cropped(state, mask, trace))
        assert budget(image, state.settings).remaining == 7


def test_detector_only_appends_weak_hints_when_requested_and_space_remains():
    from stash_ai.recognition.rfdetr_detector import RFDETRDetector
    from tests.test_recognition_rfdetr import detections
    def scores(contact, maximum):
        result = RFDETRDetector._decode(detections(), [(100, 100)], .55, .7, maximum, True,
                                        retry_score=.45, contact_retry=contact)
        return result[0].boxes.conf.tolist()
    assert scores(False, 3) == pytest.approx([.95, .85])
    assert scores(True, 3) == pytest.approx([.95, .85, .5])
    assert scores(True, 2) == pytest.approx([.95, .85])


@pytest.mark.parametrize('jobs', [4, 8])
def test_ranking_can_verify_a_second_pair_after_failed_pose(monkeypatch, jobs):
    from stash_ai.recognition import rf_pair_recovery, rf_contact
    from stash_ai.recognition.rf_seg_rotation import Pair
    from stash_ai.recognition.rf_instances import Proposal
    workflow = pipeline(SPLIT, rf_contact_recovery=True, rf_contact_rank=True,
                        rf_local_retry=False, rf_rotation='off', max_retry_jobs_per_cue=jobs)
    def proposals(*args):
        for angle in (90, 0, 180):
            yield Pair(angle, tuple(Proposal(*s) for s in SPLIT), 1., .9)
    original = rf_pair_recovery._attempt
    def trial(model, image, pair, boxes, allowance):
        if pair.angle:
            assert allowance.admit('rf_pair_pose', 2)
            while allowance.admit('rf_rotation'):
                pass
            return
        return original(model, image, pair, boxes, allowance)
    monkeypatch.setattr(rf_contact, 'candidates', proposals)
    monkeypatch.setattr(rf_pair_recovery, '_attempt', trial)
    with frame() as image:
        records = workflow.predict(image, [WIDE])[3]
        assert len(records) == 2
        report = records[0]['rf_contact_check']
        assert [x['result'] for x in report['attempts']] == ['unconfirmed', 'recovered']
        used = records[0]['retry_budget']['used']
        assert used['rf_pair_pose'] == 4
        assert used.get('rf_rotation', 0) == jobs - 4
        assert records[0]['retry_budget']['remaining'] == 0


def test_reservation_does_not_starve_unmatched_primary_or_use_unrelated_pose():
    from types import SimpleNamespace
    from stash_ai.recognition.rf_rotation import _reserve
    settings = pipeline(rf_contact_recovery=True, rf_contact_reserve_jobs=12).settings
    weak = dict(core=1, supported=2)
    strong = dict(core=3, supported=8)
    state = SimpleNamespace(trace=[dict(variants=[strong]),dict(variants=[weak])],
                            bounds=[[110, 10, 155, 90], WIDE])
    assert _reserve(state, settings, WIDE, 0, None, weak) == 0
    assert _reserve(state, settings, WIDE, 2, None, weak) == 0
    state.trace[1]['variants'] = [strong]
    assert _reserve(state, settings, WIDE, 2, None, weak) == 12
    assert _reserve(state, settings, WIDE, 0, None, strong) == 12
    assert _reserve(state, settings, WIDE, 0, object(), weak) == 12
    state.retry_budget = object()
    assert _reserve(state, settings, WIDE, 2, None, weak) == 0


def test_tune_mesh_switches_and_mode_clipboard(root):
    from stash_ai.recognition.tune_editor import ParameterEditor
    settings = Settings(load(Path(__file__).resolve().parents[1] / 'facial_recognition.yml'))
    editor = ParameterEditor(root, settings, lambda *args: None, pytest.fail)
    editor.pack()
    switches = ('mesh_pose_ranking', 'limb_width_check', 'mesh_keypoint_prompt',
                'mesh_rgb_verification', 'mesh_joint_ranking', 'mesh_multi_candidates',
                'parts_limb_check', 'contour_edge_check', 'mesh_temporal')
    expected = {'rf_contact_' + key: True for key in switches}
    expected['rf_contact_mesh_mode'] = 'dual'
    expected.update(rf_contact_mesh_trigger='sensitive', rf_contact_mesh_preview='always')
    for name, value in expected.items():
        path = 'pose.mask.' + name
        editor.tree.selection_set(path)
        editor.show_value()
        assert editor.path == path and editor.help.get()
        if value is True:
            assert editor.toggle.grid_info()
            editor.toggle.invoke()
        else:
            from stash_ai.recognition.tune_editor import CHOICES
            assert tuple(editor.value_input.cget('values')) == CHOICES[path]
            editor.commit(value)
    editor.copy_diff()
    assert yaml.safe_load(root.clipboard_get()) == {'pose': {'mask': expected}}
    assert settings.effective().data['sapiensid']['pose']['refinement']['rf_contact_mesh_mode'] == 'dual'
