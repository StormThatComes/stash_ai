"""SAM rival subtraction with synthetic RF proposals and recorded prompt pairs."""
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition.config import load
from stash_ai.recognition.config_layout import v2_document
from stash_ai.recognition.detection_phases import capture
from stash_ai.recognition.pose_refinement_config import contract, validate
from stash_ai.recognition.prompt_recovery import face_inputs
from stash_ai.recognition.tune_editor import Settings, parameter_help, bounds
from tests.test_recognition_rf_workflow import pipeline, mask

WIDE = [20, 10, 100, 90]
BOTH = (10, mask(20, 100), .99)
FACES = [SimpleNamespace(box=[x, 13, 12, 12], landmarks=[]) for x in (29, 68)]


class SAM:
    def __init__(self):
        self.left = mask()
        self.right = mask(60, 100)
        self.scores = [.91, .94]
        self.calls = []
        self.encodings = 0

    @contextmanager
    def frame(self, image):
        self.encodings += 1
        yield self

    def predict(self, positive, negative):
        self.calls.append((np.array(positive), np.array(negative)))
        right = positive[0][0] >= 60
        return self.right if right else self.left, self.scores[int(right)]


def workflow(proposals=(BOTH,), **opts):
    settings = dict(rf_negative_enabled=True, rf_sam_fallback=False, rf_rotation='off', rf_local_retry=False)
    settings.update(opts)
    model = pipeline(proposals, **settings)
    model.sam = SAM()
    return model


def predict(model, faces=FACES, boxes=(WIDE,)):
    with Image.new('RGB', (160, 100)) as image, face_inputs([(image, faces)]):
        return model.predict(image, list(boxes))[3]


def test_admitted_merged_mask_without_second_pose_and_verified_replay():
    model = workflow()
    # The partner also covers one strip of the target. Shared SAM foreground stays.
    model.sam.right[:, 57:60] = model.sam.left[:, 57:60]
    model.sam.left[90:, 10:50] = True  # SAM cannot add pixels outside RF.
    with Image.new('RGB', (160, 100)) as image, face_inputs([(image, FACES)]), capture(image, backend='pmpose') as history:
        row = model.predict(image, [WIDE])[3][0]
        assert row['mask_valid'] and row['mask_instance'] == 10 and row['mask_score'] == .99
        assert 'rf_sam' not in row and 'rf_fallback' not in row
        assert row['rf_negative']['source'] == 'unassigned_face'
        assert row['rf_negative']['removed_fraction'] == .5
        assert row['mask_pixels'] == int(mask().sum())
        assert row['retry_budget']['used'] == {'rf_negative_mask': 2}
        assert model.sam.encodings == 1
        (a,b), (c,d) = model.sam.calls
        np.testing.assert_array_equal(a, d)
        np.testing.assert_array_equal(b, c)
        assert any('Negative Mask' in p.note for phase in history.phases for p in phase.people)
        stored = json.loads(json.dumps({key: row[key] for key in
                                       ('rf_negative', 'rf_pose', 'rf_peers', 'mask_instance')}))
        with model.mask_frame(image) as replay:
            raw, score = replay.predict_record(stored, [], [])
            assert score == .99 and model.sam.encodings == 2
            np.testing.assert_array_equal(raw, mask())
            model.sam.right[69, 70] = False
            assert replay.predict_record(stored, [], []) is None
        assert not hasattr(image, '_rf_state')
        np.testing.assert_array_equal(BOTH[1], mask(20, 100))


@pytest.mark.parametrize('change', ['disabled', 'no_faces', 'ambiguous', 'face_off', 'rejected_only', 'budget'])
def test_avoid_speculative_sam_work(change):
    settings = dict(disabled={'rf_negative_enabled': False}, no_faces={}, ambiguous={},
                    face_off={'rf_negative_use_unassigned_faces': False},
                    rejected_only={'rf_negative_mode': 'rejected'}, budget={'max_retry_jobs_per_cue': 1})
    model = workflow(**settings[change])
    faces = [] if change == 'no_faces' else FACES
    if change == 'ambiguous':
        faces = FACES + [SimpleNamespace(box=[82, 13, 12, 12], landmarks=[])]
    row, = predict(model, faces)
    assert row['mask_pixels'] == BOTH[1].sum() and 'rf_negative' not in row
    assert not model.sam.calls and not model.sam.encodings
    if change == 'budget':
        assert row['rf_negative_check']['result'] == 'shared_retry_budget'


@pytest.mark.parametrize('guard', ['low_sam_score', 'ambiguous_ownership', 'unsafe_area', 'lost_own_keypoints'])
def test_guards_preserve_an_admitted_rf_mask(guard):
    model = workflow(rf_negative_max_removed_fraction=.49 if guard == 'unsafe_area' else .6)
    if guard == 'low_sam_score':
        model.sam.scores[1] = .6
    elif guard == 'ambiguous_ownership':
        model.sam.left = BOTH[1]
    elif guard == 'lost_own_keypoints':
        model.sam.left[55, 55] = False
        model.sam.right[55, 55] = True
    row, = predict(model)
    assert row['rf_negative_check']['result'] == guard and 'rf_negative' not in row
    assert row['mask_valid'] and row['mask_pixels'] == BOTH[1].sum()


def test_unused_instance_is_a_prompt_only():
    model = workflow([BOTH, (11, mask(65, 98), .92)])
    row, = predict(model, [])
    assert row['rf_negative']['source'] == 'unassigned_instance'
    assert row['mask_pixels'] == mask().sum()
    assert model.sam.calls[1][0][0, 0] > 65
    model = workflow([BOTH, (11, mask(45, 98), .92)])
    predict(model, [])
    assert not model.sam.calls  # The second proposal contains reliable target joints.


def test_foreign_pose_can_rescue_rejection_without_sam_fallback():
    model = workflow(rf_negative_mode='rejected')
    rows = predict(model, [], [WIDE, [60, 10, 100, 90]])
    assert rows[0]['mask_pixels'] == mask().sum()
    assert rows[0]['rf_negative']['source'] == 'peer_keypoints'
    assert rows[0]['rf_negative']['rf_reason'] == 'foreign_core_in_mask'
    assert model.sam.encodings == 1


def test_settings_group_numeric_validation_and_cache_identity():
    editor = Settings(load(Path(__file__).resolve().parents[1] / 'facial_recognition.yml'))
    group = 'pose.mask.rf_negative_mask'
    assert group in editor.groups()
    for key, value in [('enabled', 'true'), ('mode', 'rejected'), ('min_mask_score', '.91'),
                       ('use_unassigned_faces', 'false'), ('max_removed_fraction', '.35')]:
        path = group + '.' + key
        assert 'Run detection' in parameter_help(path, editor)
        editor.edit(path, value)
    cfg = editor.effective()
    settings = cfg.data['sapiensid']['pose']['refinement']
    public = v2_document(cfg.data)['pose']['mask']['rf_negative_mask']
    assert public['enabled'] and public['mode'] == 'rejected' and not public['use_unassigned_faces']
    assert settings['rf_negative_min_mask_score'] == .91 and public['max_removed_fraction'] == .35
    assert bounds(group + '.min_mask_score') == (0,1)
    with pytest.raises(ValueError):
        editor.edit(group + '.max_removed_fraction', '1.1')
    on = workflow().settings
    off = dict(on, rf_negative_enabled=False)
    assert contract(on) != contract(off)
    assert contract(off) == contract(dict(off, rf_negative_min_mask_score=.25))
    for key, value in [('mode','all'), ('enabled',1), ('backend','bogus'), ('max_removed_fraction',-1)]:
        with pytest.raises(ValueError):
            validate(dict(backend='pmpose', refinement=dict(on, **{'rf_negative_' + key: value})))
