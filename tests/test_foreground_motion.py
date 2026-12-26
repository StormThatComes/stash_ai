import pytest

from tests.test_foreground_cohort import RECORD, group
from tests.test_foreground_identity import change, trial


def moving():
    a, b = group(0), group(1, offset=10)
    for r, _ in a + b:
        change(r, transition_verified=bool(r['cue']), view_shot=0)
    return a, b


def test_reciprocal_continuity_beats_matching_uniforms():
    a, b = moving()
    result = trial(a + b[::-1], record=RECORD)
    assert all(d['status'] == 'accepted' for d in result.values())
    assert len({d['person'] for d in result.values()}) == 4
    for (x, _), (y, _) in zip(a, b):
        d = result[y['id']]
        assert d['person'] == result[x['id']]['person']
        assert d['reason'] == 'cohort_motion'
        assert d['mask_cohort']['adjacent'] == x['id']


@pytest.mark.parametrize('bad', ['cut', 'signature', 'missing', 'duplicate', 'weak', 'teleport'])
def test_all_or_nothing_motion(bad):
    a, b = moving()
    if bad == 'cut':
        change(b[0][0], view_shot=1)
    if bad == 'signature':
        change(b[0][0], frame_signature='ff' * 48)
    if bad == 'missing':
        change(b[0][0], frame_signature='xx' * 48)
    if bad == 'duplicate':
        change(b[2][0], pixel_digest=a[2][0]['id'])
    if bad == 'weak':
        a[0][0]['scores'] = {b[0][0]['id']: .1}
    if bad == 'teleport':
        b = group(1, offset=60)
        for r, _ in b:
            change(r, transition_verified=True, view_shot=0)
    assert sum(d['status'] == 'accepted' for d in trial(a + b, record=RECORD).values()) == 4


def test_appearance_must_also_beat_simultaneous_rivals():
    a, b = group(0), group(3)
    a[0][0]['scores'] = {b[2][0]['id']: .95}
    a[1][0]['scores'] = {b[3][0]['id']: .91, a[2][0]['id']: .92}
    result = trial(a + b, record=RECORD)
    assert result[b[2][0]['id']]['reason'] == 'cohort_reappearance'
    assert result[b[3][0]['id']]['person'] is None
