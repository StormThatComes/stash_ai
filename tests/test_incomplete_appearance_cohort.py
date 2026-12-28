"""Losing a rival cannot turn a multi-person collision into three anchors."""
import pytest

from tests.test_foreground_cohort import group, RECORD
from tests.test_foreground_identity import change, trial


def interrupted():
    items = []
    for cue, count in enumerate([3, 4, 4, 5, 2]):
        current = group(cue, count=count, score=.33 if cue < 2 else .75)
        for i, (row, d) in enumerate(current):
            change(row, detected_people=5)
            d.update(status = 'accepted', person=f'body-{i}', reason='body_scene_core', role='anchor')
        items.extend(current)
    return items


@pytest.mark.parametrize('loose', [True, False])
def test_incomplete_views_must_not_erase_repeated_crowd_conflicts(loose):
    items = interrupted()
    if loose:
        # Without its rival in the incomplete cue, a third subject
        # resembles two different people in the complete one.
        items[0][0].update(score = .1, scores={'3-0': .8, '3-1': .7})
    ds = trial(items, record=RECORD)
    assert all(v.get('person') is None and v['status'] == 'withheld' for v in ds.values())
    assert all(v['reason'] == 'indistinguishable_bodies' for v in ds.values())
    assert ds['0-0']['mask_cohort']['collision_cues'] == 2
    assert ds['0-0']['mask_cohort']['subjects'] == 0


@pytest.mark.parametrize('mode', ['outlier', 'one_rival', 'face', 'locked', 'low', 'no_gap', 'support'])
def test_preserve_discriminable_people_and_ordinary_coverage(mode):
    items = interrupted()
    r = items[0][0]
    meta = dict(RECORD)
    if mode == 'outlier':
        r.update(score = .1)
    if mode == 'one_rival':
        r.update(score = .1, scores={'3-0': .8, '2-1': .7})
    if mode == 'face':
        r['face_person'] = 'confirmed'
    if mode == 'locked':
        meta['masked_face_claims'] = [(0, 'person', 'face')]
    if mode == 'low':
        for row, d in items:
            if row['cue'] == 2:
                row['score'] = .33
    if mode == 'no_gap':
        for row, d in items:
            change(row, detected_people=[3, 4, 4, 5, 2][row['cue']])
    out = trial(items, record=meta, min_support=3 if mode == 'support' else 2)
    assert out['0-0']['status'] == 'accepted'
    assert not any(d.get('mask_cohort') for d in out.values())


def repeated():
    items = group(0) + group(1, offset=8)
    for r, _ in items:
        change(r, detected_people=5, view_shot=0, transition_verified=bool(r['cue']))
    return items


def test_a_repeated_partial_layout_preserves_only_the_subjects_in_one_exposure():
    from stash_ai.recognition.assignment_explanation import BODY_REASONS, foreground
    decisions = trial(repeated(), record=RECORD)
    accepted = {k: d for k, d in decisions.items() if d['status'] == 'accepted'}
    assert set(accepted) == {'0-0', '0-1', '0-2', '0-3'}
    assert len({d['person'] for d in accepted.values()}) == 4
    for d in accepted.values():
        assert d['reason'] == 'partial_visible_subject' and BODY_REASONS[d['reason']]
        assert d['reference_scope'] == 'scene' and d['role'] == 'auxiliary'
        assert foreground(d)['subjects'] == 4 and foreground(d)['detected_people'] == 5
    assert all(not d.get('person') for k, d in decisions.items() if k.startswith('1-'))


@pytest.mark.parametrize('bad', ['repeat', 'clock', 'cut', 'weak', 'count', 'hidden', 'mixed', 'view', 'support'])
def test_partial_layout_needs_independent_consistent_all_person_evidence(bad):
    items = repeated()
    row = items[4][0]
    if bad == 'repeat':
        change(row, pixel_digest='0-0')
    if bad == 'clock':
        row['seconds'] = 0.
    if bad == 'cut':
        change(row, transition_verified=False)
    if bad == 'weak':
        change(row, keypoints=6)
    if bad == 'count':
        change(row, detected_people=6)
    if bad == 'mixed':
        change(row, mask_overlap_peak=.6)
    if bad == 'view':
        change(row, view_shot=1)
    if bad == 'hidden':
        for r, _ in items:change(r, detected_people=9)
    out = trial(items, record=RECORD, contact_birth_support=3 if bad == 'support' else 2)
    assert not any(d.get('person') for d in out.values())


def test_widest_independent_pair_preserves_short_lived_subject():
    items = []
    for cue, count in enumerate([3, 3, 4, 4]):
        for row, d in group(cue, count=count, offset=cue * 2):
            change(row, detected_people=5, view_shot=0, transition_verified=bool(cue))
            items.append((row, d))
    result = trial(items, record=RECORD)
    assert {k for k, v in result.items() if v['status'] == 'accepted'} == {'2-0', '2-1', '2-2', '2-3'}


@pytest.mark.parametrize('bad', ['overlap', 'pixels'])
def test_double_detection_is_not_two_simultaneous_rivals(bad):
    items = interrupted()
    items[0][0].update(score = .1, scores={'3-0': .8, '3-1': .7})
    if bad == 'overlap':
        items[12][0]['geometry'] = items[11][0]['geometry']
    else:
        change(items[12][0], pixel_digest='3-0')
    out = trial(items, record=RECORD)
    assert out['0-0']['status'] == 'accepted'


@pytest.mark.parametrize('bad', ['owner', 'borrowed', 'occluded', 'mask', 'shot', 'transition', 'size', 'time'])
def test_partial_support_requires_measured_torsos_and_one_camera(bad):
    import json
    items = repeated()
    row = items[6][0]
    g = json.loads(row['geometry'])
    if bad == 'owner':
        g['pose_refinement']['joint_ownership_withheld'] = [5, 6, 11, 12]
    if bad == 'borrowed':
        g['pose_refinement']['temporal_prompts'] = [[5, [1, 1]]]
    if bad == 'occluded':
        g['keypoint_states'] = ['occluded']*17
    if bad == 'mask':
        g.pop('pose_refinement')
        change(row, contact_review={})
    if bad == 'shot':
        change(row, view_shot=1)
    if bad == 'transition':
        change(row, transition_verified=False)
    if bad == 'size':
        change(row, frame_size=[300, 400])
    if bad == 'time':
        for r, d in items[4:]:r['seconds']=12.
    row['geometry'] = json.dumps(g)
    out = trial(items, record=RECORD)
    assert not any(d.get('person') for d in out.values())


def test_repeated_layout_does_not_confirm_a_collision():
    items = []
    for cue, count in enumerate([3, 4, 4, 4, 2]):
        for i, (r, d) in enumerate(group(cue, count=count, score=.33 if cue < 2 else .75)):
            change(r, detected_people=5)
            if cue == 3:
                change(r, pixel_digest='2-' + str(i))
            d.update(status = 'accepted', person=f'body-{i}', reason='body_scene_core', role='anchor')
            items.append((r, d))
    out = trial(items, record=RECORD)
    assert all(v['status'] == 'accepted' for v in out.values())
