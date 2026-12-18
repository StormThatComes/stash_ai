"""Desktop RF previews use the original coordinates and stay out of cached rows."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from stash_ai.recognition import detection_phases as phases
from stash_ai.recognition.config import load
from stash_ai.recognition.tune_editor import Settings, bounds, parameter_help
from tests.test_recognition_rf_workflow import pipeline
from tests.test_rf_rerank import BOTH, LEFT, RIGHT, WIDE
from tests.test_rf_seg_rotation import BOXES, frame, proposals


def test_recovery_controls_are_editable_and_serialize_to_the_public_yaml():
    editor = Settings(load(Path(__file__).resolve().parents[1] / 'facial_recognition.yml'))
    expected = dict(rf_seg_rotation_retry=True, rf_recover_pair=True, rf_single_box_risk=True,
                    rf_detector_retry_score=.45, rf_limb_guard=True)
    for name, value in expected.items():
        path = 'pose.mask.' + name
        assert not editor.value(path)
        assert len(parameter_help(path, editor).splitlines()) >= 2
        editor.edit(path, str(value).lower())
    assert bounds('pose.mask.rf_detector_retry_score') == (0, 1)
    with pytest.raises(ValueError):
        editor.edit('pose.mask.rf_detector_retry_score', '1.1')
    config = editor.effective()
    doc = yaml.safe_load(config.source)
    for key, value in expected.items():
        assert doc['pose']['mask'][key] == config.data['sapiensid']['pose']['refinement'][key] == value


def test_rotations_in_source_space_and_final_selection_without_another_inference(monkeypatch):
    calls = proposals(monkeypatch)
    model = pipeline(rf_seg_rotation_retry=True, rf_local_retry=False, rf_rotation='off')
    with frame() as image:
        with phases.capture(image, backend='pmpose') as history:
            model.predict(image, BOXES)
        for angle in (0, 90, 180, 270):
            phase = next(p for p in history.phases if p.title.startswith(f'RF-Seg {angle}°'))
            assert all(p.mask[0] == (100, 160) for p in phase.people)
            if angle:
                assert phase.people[0].bounds == (20, 10, 60, 90)
        assert any('RF-Seg=180°' in person.note for person in history.people)
        for i in range(len(history.phases)):
            with history.render(image, i) as result:
                assert result.height > image.height
        assert calls == [0, 90, 180, 270]


def test_empty_frame_can_preview_unconfirmed_views_without_ghost_people(monkeypatch):
    from stash_ai.recognition import rf_pair_recovery
    model = pipeline([LEFT, RIGHT], rf_recover_pair=True, rf_rotation='off')
    from stash_ai.recognition import rf_workflow
    from stash_ai.recognition.rf_instances import Proposal
    monkeypatch.setattr(rf_workflow, 'extract', lambda *args: [Proposal(*x) for x in (LEFT, RIGHT)])
    monkeypatch.setattr(rf_pair_recovery, 'supported', lambda *args: False)
    with frame() as image, phases.capture(image) as history:
        assert not model.predict(image, [])[3]
        assert any('pair search' in p.title and len(p.people) == 2 for p in history.phases)
        assert not history.people


def test_rejected_instances_and_negative_skip_are_visible_but_do_not_change_inference():
    model = pipeline([BOTH, LEFT, RIGHT], rf_rerank_candidates=True, rf_negative_enabled=True,
                     rf_negative_use_unassigned_instances=False, rf_rotation='off', rf_local_retry=False)
    with frame() as image:
        before = model.predict(image, [WIDE])
        with phases.capture(image) as history:
            after = model.predict(image, [WIDE])
        np.testing.assert_array_equal(before[0], after[0])
        assert before[3] == after[3]
        assert any('Negative Mask skipped' in p.title and 'no independent rival' in p.title
                   for p in history.phases)
        rejected = next(p for p in history.phases if 'RF candidate Q30' in p.title)
        assert rejected.people[0].rejected and rejected.people[0].mask
        assert 'eligible for ranking' not in rejected.people[0].note
        assert len(history.people) == 1
        assert history.bytes <= phases.MAX_BYTES


def test_final_deduplication_audit_describes_the_recovered_people():
    from stash_ai.recognition.pose_deduplication import DeduplicatedPMPose
    from stash_ai.recognition.pose_deduplication_config import defaults
    from stash_ai.recognition.pose_deduplication_audit import capture
    from tests.test_rf_pair_recovery import detector
    model = pipeline([LEFT, RIGHT], rf_recover_pair=True, rf_rotation='off', rf_local_retry=False)
    owner = detector()
    owner.config.data['sapiensid']['pose']['deduplication']['enabled'] = True
    model.pipeline = DeduplicatedPMPose(model.refined.pose, defaults(), model.refined)
    with frame() as image, capture(image) as reports, phases.capture(image, backend='pmpose'):
        output = model.predict(image, [WIDE])
        people = owner._people([WIDE], [.99], *output)
        assert len(people) == 2 and len(reports) == 1
        assert reports[0]['kept_indices'] == [0, 1]
        assert [d['segmentation_score'] for d in reports[0]['detections']] == [LEFT[2], RIGHT[2]]
        assert all('detector_score' not in d for d in reports[0]['detections'])
