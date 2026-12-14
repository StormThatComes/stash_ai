from benchmarks.compare_fragmentation import compare
from stash_ai.recognition.contact_review import signals, describe_signals


def test_conflict_retains_both_signals_and_unknowns():
    data = dict(same_frame=dict(upper_body=dict(peers=[dict(face_fraction=0., pose_fraction=.002)])),
                temporal=dict(reason='temporal_identity_conflict'))
    result = signals(data)
    assert result['temporal_conflict'] and result['competing_head'] is None
    assert result['face_fraction'] == 0 and result['nearest_head_error'] is None
    assert '0.200%' in describe_signals(data)[0]


def test_label_drift_does_not_emit_apples_to_oranges_deltas():
    baseline = dict(plan='a', missing_labels=0, incomplete=0, metrics={'covered_cues':5}, contact={})
    assert compare(baseline, dict(baseline, metrics={'covered_cues':6}))['delta']['metrics']['covered_cues']==1
    for changes in (dict(missing_labels=1), dict(incomplete=1), dict(plan='b')):
        assert 'delta' not in compare(baseline, dict(baseline, **changes))
