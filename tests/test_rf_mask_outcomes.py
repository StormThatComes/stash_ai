from PIL import Image

from benchmarks.rf_mask_outcomes import compare, match
from stash_ai.recognition.fragmentation_records import quality_record
from stash_ai.recognition.rf_mask_lifecycle import trace
from tests.test_rf_rerank import BOTH, LEFT, RIGHT, WIDE, pipeline


def test_ranked_query_and_final_selection_are_distinct():
    model = pipeline([BOTH, LEFT, RIGHT], rf_rerank_candidates=True, rf_rotation='off')
    with Image.new('RGB', (160, 100)) as image:
        row, = model.predict(image, [WIDE])[3]
    report = quality_record(dict(rf_quality=trace(row, object(), dict(status='measured'))))['rf_quality']
    assert report['ranking']['changed'] and report['ranking']['split_signal']
    assert report['ranking']['core_hits'] == report['ranking']['core_points']
    assert report['ranked_retained'] and 'selected' not in report['ranking']
    lost = trace(dict(row, mask_valid=False, mask_conflict=True), None, None)
    assert not lost['ranked_retained'] and lost['stage'] == 'owner_conflict'


def test_common_cohort_and_cache_are_independent_of_kim():
    def row(width, measured=True):
        return dict(id='sample', scene='scene', cue=1, seconds=5, kind='body',
                    mask_stats=dict(detector_bounds_area=123),
                    quality=dict(width=width, height=2, kim=dict(status='measured' if measured else 'failed')))
    assert not match([row(1), row(1)], [row(3)])
    result = compare([([row(1, False)], {'hits': 1}), ([row(3)], {'hits': 2}), ([row(1)], {})])
    assert result['matched'] == 1
    assert result['variants'][0]['counts']['measured_gained'] == 1
    assert result['variants'][0]['equal_cache_counts'] is False
    assert result['variants'][1]['equal_cache_counts'] is None
