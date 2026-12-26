import pytest

from stash_ai.recognition import foreground_boundary as boundary
from tests.test_foreground_identity import crossing, change, sample
from tests.test_foreground_partners import context


@pytest.mark.parametrize('bad', [None, 'reset', 'camera', 'unverified', 'missing', 'gap', 'duplicate', 'head', 'rival'])
def test_boundary_path_requires_both_motion_and_context(monkeypatch, bad):
    items, record = crossing()
    for i in range(2):
        before, after = sample(1, name=f'a{i}'), sample(2, name=f'b{i}')
        before[0]['scores'] = {f'b{i}': .8}
        if i and bad == 'rival':
            before[0]['scores']['b0'] = .8
        items.append(before)
        if not i or bad != 'missing':
            items.append(after)
    for r, _ in items:
        r.setdefault('linked_geometry', None)
        change(r, transition_verified=r['cue'] != 2, frame_signature='20' * 48)
        if r['cue'] >= 2:
            r['scene_offset'] = 2
        if bad == 'reset':
            r['local_clock'] = True
            r['seconds'] = float(r['cue'] % 2)
    if bad == 'camera':
        change(items[2][0], frame_signature='f0' * 48)
    if bad == 'unverified':
        change(items[3][0], transition_verified=False)
    if bad == 'gap':
        change(items[2][0], source_gap=True)
    if bad == 'duplicate':
        change(items[2][0], pixel_digest='r3')
    if bad == 'head':
        record['face_regions'].pop(3)

    def faces(db, scan, expected, *, face_regions):
        offset = 2 if scan == 'right' else 0
        face_regions.update({i - offset: heads for i, heads in record['face_regions'].items()
                             if offset <= i < offset + 2})
    monkeypatch.setattr(boundary, 'blockers', faces)
    scene = context(items, 2)
    a, b = ([r for r, _ in items if r['scan'] == s] for s in ('left', 'right'))
    matches = list(boundary.crossings(None, scene, a, b, 'contract'))
    if bad not in (None, 'reset'):
        assert not matches
    else:
        (reason, ((owner, path), (separate, others)), proof), = matches
        assert reason == 'mask_boundary_path' and owner == 'solo' and separate == 'pair'
        assert [r['id'] for r in path] == ['r0', 'r1', 'r3']
        assert others[0]['id'] == 'control' and 'r2' in proof['witness_ids']
