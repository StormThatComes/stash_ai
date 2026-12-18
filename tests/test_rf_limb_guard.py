from stash_ai.recognition.pose_refinement import retain_quality_mask
from stash_ai.recognition.rf_limb_guard import conflicts, verify
from stash_ai.recognition.rf_single_box import protect
from tests.test_recognition_rf_workflow import pose_points, pipeline, mask
from tests.test_rf_seg_rotation import frame, BOXES


def records():
    rows = []
    for i, box in enumerate(BOXES):
        xy = (pose_points() + [40*i, 0]).astype(int)
        record = dict(bounds=box, first_pass_pixels=xy.tolist(), separated=True, rf_pose={},
                      support_indices=[5, 6, 11, 12])
        retain_quality_mask(record, mask(20+40*i, 60+40*i), box)
        record['encoder_mask'] = record['overlap_mask']
        rows.append(record)
    return rows


def test_single_hand_or_ambiguous_boundary_is_not_a_stolen_limb():
    pair = records()
    pair[0]['first_pass_pixels'][10] = [62, 58]
    assert not conflicts(pair)
    pair[0]['first_pass_pixels'][8] = [64, 51]
    pair[0]['first_pass_pixels'][10] = [68, 61]
    assert conflicts(pair) == [dict(owner=0, joint=10, foreign=9, evidence='segment')]


def test_two_uncertain_segments_need_opposite_limb_evidence():
    pair = records()
    pair[0]['first_pass_pixels'][12] = [61, 58]
    pair[0]['first_pass_pixels'][14] = [65, 73]
    pair[0]['first_pass_pixels'][16] = [68, 84]
    pair[0]['point_exclusions'] = dict(flip=(1 << 14) | (1 << 16))
    assert conflicts(pair)[0]['evidence'] == 'uncertain_chain'
    pair[0]['point_exclusions']['score'] = 1 << 13
    assert not conflicts(pair)


def test_uncorrected_limb_conflict_withdraws_both_encoder_masks_only():
    rows = records()
    rows[0]['first_pass_pixels'][8] = [62, 48]
    rows[0]['first_pass_pixels'][10] = [68, 61]
    model = pipeline(rf_limb_guard=True)
    with frame() as image:
        result = verify(model, image, BOXES, (None, None, None, rows))
    for row in result[3]:
        assert row['mask_valid'] and 'overlap_mask' in row
        assert 'encoder_mask' not in row and not row['separated']
        quality = {}
        protect(row, quality)
        assert quality == dict(query_only=True, query_only_reason='rf_limb_conflict')


def test_replacement_checks_original_forearm_again_after_a_new_pose(monkeypatch):
    from stash_ai.recognition import rf_seg_rotation as rotation, rf_workflow
    from stash_ai.recognition.rf_instances import Proposal
    model = pipeline(rf_limb_guard=True, rf_seg_rotation_retry=True, rf_rotation='off',
                     rf_local_retry=False)
    initial = [Proposal(1, mask(), .95), Proposal(2, mask(60, 100), .95)]
    for restored in (False, True):
        rows = records()
        rows[0]['first_pass_pixels'][8] = [62, 59]
        rows[0]['first_pass_pixels'][10] = [68, 68]
        left, right = mask(), mask(60, 100)
        if restored:
            left[58:69, 60:70] = True
            right[58:69, 60:70] = False
        def rotated(*args):
            return [Proposal(1, left, .95), Proposal(2, right, .95)]
        monkeypatch.setattr(rotation, 'oriented', rotated)
        with frame() as image:
            state = image._rf_state = rf_workflow.Frame(model, image, BOXES)
            state.pool = initial
            result = verify(model, image, BOXES, (None, None, None, rows))
            assert image._rf_state is state
            assert result[3][0]['rf_limb_check']['result'] == ('recovered' if restored else 'unresolved')
