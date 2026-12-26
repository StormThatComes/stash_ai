from PIL import Image

from stash_ai.recognition import body_diagnostics, inspection_diagnostics
from tests.test_recognition_rf_workflow import BOX, pipeline, mask


def test_native_4k_limit_distinguishes_capacity_and_box_count():
    from stash_ai.recognition.rf_frame_limits import bypass
    assert bypass((4096, 2160), 2, 12) == dict(
        reason='pixel_limit', configured_instances=12, capacity=3, boxes=2, frame_pixels=8847360)
    assert bypass((4096, 2160), 2, 3) is None
    assert bypass((1920, 1080), 12, 12) is None
    assert bypass((1920, 1080), 13, 12)['reason'] == 'instance_limit'
    assert bypass((4096, 2160), 13, 12)['reason'] == 'both_limits'
    assert bypass((2048, 2048), 8, 8) is None


def test_bypass_survives_fallback_but_not_next_frame():
    model = pipeline([(1, mask(), .95)], rf_rotation='off', rf_max_instances=1)
    with Image.new('RGB', (160, 100)) as image:
        rows = model.predict_many([(image, [BOX, [80, 10, 120, 90]]), (image, [BOX])])
    first, second = rows[0][3], rows[1][3]
    assert len(first) == 2 and all(r['rf_mask_first_bypass']['reason'] == 'instance_limit' for r in first)
    assert 'rf_mask_first_bypass' not in second[0] and 'rf_pose' in second[0]
    assert 'rf_pose' not in first[0]
    diag = body_diagnostics.diagnosis(None, {}, {'pose_refinement': first[0]}, linked=True)
    assert diag['rf_mask_first_bypass']['boxes'] == 2
    assert diag['primary'] is None
    detail = dict(admission=dict(diagnosis=diag), trace=dict(decisions=[], status='', evidence_status='', role=''))
    row = inspection_diagnostics.stages(detail)[0]['children'][0]
    assert row['label'] == 'RF mask first' and row['value'] == 'instance_limit'


def test_budget_diagnosis_is_per_observation():
    shared = dict(remaining=0, used={'rf_rotation': 16}, skipped={'sam_decoder': 1})
    record = dict(retry_budget=shared, reason='missing_hip_region')
    def explain():
        return body_diagnostics.diagnosis('person_kim_blur_unavailable',
            {'kim_blur': {'status': 'mask_unavailable'}}, {'pose_refinement': record}, linked=False)
    assert 'retry_budget' not in explain()
    record['retry_skip_reason'] = 'shared_retry_budget'
    assert explain()['retry_budget'] == shared
    assert explain()['mask_reason'] == 'missing_hip_region'


def test_overlap_mode_without_contact_does_not_claim_a_limit():
    model = pipeline(rf_rotation='off', mode='overlap', rf_max_instances=1)
    with Image.new('RGB', (160, 100)) as image:
        rows = model.predict(image, [BOX, [80, 10, 120, 90]])[3]
    assert rows and not any('rf_mask_first_bypass' in row for row in rows)
