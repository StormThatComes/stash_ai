import json

import pytest

from tests.test_foreground_identity import sample, trial, change

RECORD = dict(input_sha='manifest', scene='7', scope='scope', namespace='model')


def group(cue, *, count=4, score=.78, offset=0):
    items = []
    for i in range(count):
        row, d = sample(cue, name=f'{cue}-{i}', score=score)
        x = 20 + i * 120 + offset
        pose = json.loads(row['geometry'])
        bounds = [x, 30, x + 80, 330]
        pose['bounds'] = bounds
        pose['pose_refinement'].update(bounds=bounds, support_indices=[0, 1, 2, 5, 6, 11, 12])
        pose['keypoints'] = [[x + 30 + j % 2 * 20, 85 + j * 7] for j in range(17)]
        row.update(geometry=json.dumps(pose), seconds=cue * .25)
        change(row, keypoints=17, border_edges=0, box_overlap=0., height=300,
               detected_people=count, frame_signature='20' * 48)
        items.append((row, d))
    return items


def test_repeated_false_matches_separate_subjects_without_global_votes():
    items = group(0) + group(1, offset=40)
    decisions = trial(items, record=RECORD)
    accepted = [d for d in decisions.values() if d['status'] == 'accepted']
    assert len({d['person'] for d in accepted}) == len(accepted) == 4
    for d in decisions.values():
        assert d['previous_attempts'][-1]['reason'] == 'contact_birth_pending'
        assert d['role'] == 'auxiliary' and 'foreground_query' not in d
        if d['status'] == 'accepted':
            assert d['reference_scope'] == 'scene'
        else:
            assert d['person'] is None and d['reason'] == 'indistinguishable_bodies'


@pytest.mark.parametrize('case', ['owner', 'protected', 'reservation', 'unique', 'single', 'low', 'support'])
def test_keep_normal_planning_for_distinct_evidence(case):
    items = group(0) + group(1, score=.1 if case == 'low' else .7)
    record = dict(RECORD)
    if case == 'owner':
        items[0][0]['face_person'] = 'f'
    if case == 'protected':
        record['protected_turn_owners'] = ['p']
    if case == 'reservation':
        record['masked_face_claims'] = [(0, 'p', 'f')]
    if case == 'unique':
        items[0][0]['score'] = .18
    if case == 'single':
        items = items[:4]
    decisions = trial(items, record=record, min_support=3 if case == 'support' else 2)
    assert not any('mask_cohort' in d for d in decisions.values())


@pytest.mark.parametrize('case', ['mixed', 'overlap', 'incomplete', 'hidden', 'claim'])
def test_no_birth_from_an_ambiguous_frame(case):
    items = group(0) + group(1)
    for r, d in items[::4]:
        if case == 'mixed':
            change(r, contact_review={'signals': ['foreign_torso']})
        if case == 'overlap':
            change(r, mask_overlap_peak=.8)
        if case == 'incomplete':
            change(r, detected_people=6)
        if case == 'hidden':
            change(r, keypoints=5)
        if case == 'claim':
            d['contested_by'] = ['rival']
    assert all(not d.get('person') for d in trial(items, record=RECORD).values())


@pytest.mark.parametrize('distinct_person', [False, True])
def test_incomplete_frames_with_repeated_local_rivals_cannot_seed_aliases(distinct_person):
    items = group(0, score=.1) + group(1, score=.1)
    for r, d in items:
        # Two confusable pairs. No one can establish an unambiguous layout
        # while a detected fifth person has no usable observation.
        i = int(r['id'][-1])
        change(r, detected_people=5)
        if not distinct_person or i >= 2:
            r['scores'] = {f"{r['cue']}-{i ^ 1}": .8}
        d.update(person=str(i), status='accepted', reason='body_scene_core', role='anchor')
    decisions = trial(items, record=RECORD)
    if distinct_person:
        assert all(d['status'] == 'accepted' for d in decisions.values())
    else:
        assert all(d.get('person') is None and d['reason'] == 'indistinguishable_bodies'
                   for d in decisions.values())


@pytest.mark.parametrize('bad', [None, 'only_one', 'rival', 'camera', 'historical', 'query_face'])
def test_sparse_return_needs_simultaneous_distinct_matches(bad):
    from types import SimpleNamespace
    from stash_ai.recognition.foreground_identity import Scene
    from stash_ai.recognition.foreground_layout import matches
    from stash_ai.recognition.body_identity import defaults
    sources = []
    queries = []
    for i, (row, _) in enumerate(group(0)):
        row.update(person=str(i), role='auxiliary', status='accepted',
                   proof=dict(reason='distinct_visible_subject', mask_cohort={'subjects': 4}))
        sources.append(row)
    for i, (row, _) in enumerate(group(1)):
        row.update(person=None, role='auxiliary', status='withheld', scan='other',
                   selected=bad != 'historical', proof=dict(reason='indistinguishable_bodies'))
        if bad == 'camera':
            change(row, frame_signature='50' * 48)
        if bad == 'query_face':
            row['face_person'] = 'another'
        queries.append(row)
    def compare(row, witnesses):
        other, = witnesses
        strong = row['scan'] != other['scan'] and row['id'][-1] == other['id'][-1]
        if int(row['id'][-1]) >= (1 if bad == 'only_one' else 2):
            strong = False
        tied = bad == 'rival' and {row['id'], other['id']} == {'0-0', '0-1'}
        return [.95 if strong or tied else .15]
    cfg = dict(defaults(), min_appearance_distance=0, match_threshold=.36, cohesion_threshold=.31)
    rows = sources + queries
    scene = Scene(rows, {r['id']: {} for r in rows}, cfg, SimpleNamespace(compare_query=compare),
                  SimpleNamespace(allows=lambda *args: True), {})
    result = list(matches(scene, sources, queries))
    if bad:
        assert not result
    else:
        groups, proof = result[0]
        assert [(owner, item['id']) for owner, (item,) in groups] == [('0', '1-0'), ('1', '1-1')]
        assert proof['subjects'] == 2
