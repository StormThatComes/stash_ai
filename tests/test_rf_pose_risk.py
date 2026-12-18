import numpy as np

from stash_ai.recognition.rf_pose_risk import unsupported, check_recovered
from stash_ai.recognition.rf_single_box import protect
from tests.test_recognition_rf_workflow import pipeline, mask, pose_points
from tests.test_rf_pair_recovery import WIDE, frame


def test_ignore_scattered_outliers_or_too_little_pose_evidence():
    points = pose_points()
    valid = np.ones(17, bool)
    assert unsupported(mask(), points, valid) < .2
    assert unsupported(mask(20, 100), points, valid) > .2
    valid[5:] = False
    assert unsupported(mask(20, 100), points, valid) is None


def test_continuous_foreign_region_without_a_second_pose_is_query_only_when_enabled():
    for enabled in (False, True):
        model = pipeline([(31, mask(20, 100), .98)], rf_rotation='off',
                         rf_single_box_risk=enabled, rf_local_retry=False)
        with frame() as image:
            record = model.predict(image, [WIDE])[3][0]
        quality = {}
        protect(record, quality)
        assert bool(quality.get('query_only')) == enabled
        if enabled:
            assert quality['merged_pose_risk'] == 'unsupported_area'
            assert record['rf_pose']['unsupported_fraction'] > .2
            assert record['mask_valid']  # preserve the actual mask for inspection


def test_partial_pair_does_not_certify_the_contact_boundary():
    rows = [dict(support_indices=core, rf_pose={}) for core in ([5, 11], [6, 12])]
    check_recovered(rows)
    assert all(not row['rf_pose'] for row in rows)
    rows[1]['support_indices'] = [11, 12]
    check_recovered(rows)
    for row in rows:
        quality = {}
        protect(row, quality)
        assert quality['query_only'] and quality['merged_pose_risk'] == 'partial_pair_torso'
