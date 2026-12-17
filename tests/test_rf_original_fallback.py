"""Cross-person arbitration after a validated negative correction."""
import numpy as np
import pytest

from stash_ai.recognition.mask_candidates import _pack, resolve_options
from tests.test_rf_negative_mask import predict, workflow


def option(start, end, **edits):
    mask = np.zeros((10, 30), bool)
    mask[:, start:end] = True
    return _pack(mask, (start, 0, end, 10), [5, 6], int(bool(edits.get('rf_original_fallback'))),
                 .95, edits)


@pytest.mark.parametrize('edge,expected', [(12, True), (13, False)])
def test_restore_disjoint_cleaned_original_only(edge, expected):
    options = {0: [option(0, edge, rf_original_fallback=True, mask_instance=1)]}
    selected = {0: option(0, 17, rf_negative={'query': 1}), 1: option(12, 24)}
    evidence = [np.array([[2, 2], [3, 5]]), np.array([[20, 2], [20, 5]])]
    conflicts = resolve_options(selected, options, evidence)
    assert (not conflicts) == expected
    assert ('rf_original_fallback' in selected[0].edits) == expected
    assert ('rf_negative' in selected[0].edits) != expected


def test_larger_or_higher_ranked_original_cannot_displace_safe_correction():
    selected = {0: option(0, 10, rf_negative={'query': 1}), 1: option(12, 24)}
    evidence = [np.array([[2, 2]]), np.array([[20, 2]])]
    backup = option(0, 12, rf_original_fallback=True, rf_core_hits=30)
    assert not resolve_options(selected, {0: [backup]}, evidence)
    assert 'rf_negative' in selected[0].edits
    result, = predict(workflow())
    assert result['mask_valid'] and 'rf_negative' in result and 'rf_original_fallback' not in result
