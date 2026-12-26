import pytest

from stash_ai.recognition.foreground_fragments import supported_context
from stash_ai.recognition.foreground_returns import blocker
from tests.test_foreground_identity import sample, change
from tests.test_foreground_scenes import configured_cohort


@pytest.mark.parametrize('bad', [None, 'resolution', 'clock', 'unordered', 'multiple', 'missing'])
def test_cut_bracket_needs_consistent_capture_context(bad):
    a, q, b = [sample(i)[0] for i in range(3)]
    if bad == 'resolution':
        change(a, frame_size=[1280, 960])
    if bad == 'clock':
        b['seconds'] = 300
    if bad == 'unordered':
        b['seconds'] = .5
    extras = [(q, [.26, .32])] * (2 if bad == 'multiple' else 0 if bad == 'missing' else 1)
    assert supported_context([a], [b], extras) == (bad is None)


def test_crop_and_unrelated_singleton_cannot_form_a_permanent_alias(tmp_path):
    cfg = configured_cohort(tmp_path)
    row = sample(0)[0]
    change(row, contact_review=dict(signals=['incomplete_close_view']))
    one = dict(foreground_query=True, cues={('a', 1)}, support=1)
    many = dict(foreground_query=True, cues={('b', 0), ('b', 1)}, support=2, witnesses=[row])
    for a, b in ((one, many), (many, one)):
        assert blocker(a, b, cfg, .7, .61, None) == 'foreground_incomplete_singleton'
        assert not blocker(a, b, cfg, .7, .61, .95)
    change(row, contact_review=dict(signals=[]))
    assert not blocker(one, many, cfg, .7, .61, None)
