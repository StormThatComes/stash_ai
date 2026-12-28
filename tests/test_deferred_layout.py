"""One local losing proposal cannot hide a separate verified group."""
from types import SimpleNamespace
import pytest

from stash_ai.recognition.body_identity import defaults
from stash_ai.recognition.foreground_identity import Scene
from stash_ai.recognition.foreground_layout import matches
from tests.test_foreground_cohort import group
from tests.test_foreground_identity import change


def layout(variant=None):
    sources, queries = [], []
    for cue in [0, 1]:
        for i, (row, _) in enumerate(group(cue)):
            reason = 'cohort_motion' if cue else 'distinct_visible_subject'
            row.update(person=str(i), role='auxiliary', status='accepted',
                       proof=dict(reason=reason, mask_cohort={'subjects': 4}))
            if cue and variant == 'timestamp':
                row['seconds'] = 0.
            if cue and variant == 'repeat':
                change(row, pixel_digest=f'0-{i}')
            if cue and variant == 'one_view':
                continue
            sources.append(row)
    for cue in [2, 3, 4]:
        for i, (row, _) in enumerate(group(cue)):
            proof = dict(reason='indistinguishable_bodies', mask_cohort={'collision_cues': 2, 'subjects': 0})
            if cue == 2 and i < 3:
                proof = dict(reason='body_group_competing_identity', competing_witnesses=[f'3-{i}', '4-3'])
                if variant == 'missing':
                    proof['competing_witnesses'][1] = 'absent'
            if cue == 2 and i == 3:
                if variant == 'penalized':
                    proof['mask_cohort']['raw_collision_veto'] = True
                if variant == 'none':
                    proof['mask_cohort'].clear()
            if cue != 2:
                change(row, frame_signature='50' * 48)
            row.update(person=None, role='auxiliary', status='withheld', scan='second',
                       selected=variant != 'historical', proof=proof)
            if variant == 'claimed' and row['id'] == '4-3':
                row['person'] = 'confirmed'
            if variant == 'face' and row['id'] == '4-3':
                row['face_person'] = 'face'
            if variant == 'rejected' and row['id'] == '4-3':
                row['status'] = 'rejected'
            queries.append(row)
    def compare(row, witnesses):
        other, = witnesses
        scores = {('0-0', '2-0'):.82, ('1-1', '2-1'):.79}
        if variant == 'rival':
            scores['1-2', '2-0'] = .81
        if variant == 'single':
            scores.pop(('0-0', '2-0'))
        return [scores.get(tuple(sorted((row['id'], other['id']))), .15)]
    cfg = dict(defaults(), min_appearance_distance=0, match_threshold=.36, cohesion_threshold=.31)
    scene = Scene(sources + queries, {r['id']: {} for r in sources + queries}, cfg,
                  SimpleNamespace(compare_query=compare), SimpleNamespace(allows=lambda *_: True), {})
    return list(matches(scene, sources, queries))


def test_two_clean_matches_survive_a_dead_local_competitor():
    result = layout()
    assert len(result) == 1
    owners, proof = result[0]
    assert {(p, r['id']) for p, (r,) in owners} == {('0', '2-0'), ('1', '2-1')}
    assert proof['deferred_competition'] and proof['subjects'] == 2


@pytest.mark.parametrize('bad', [
    'missing', 'none', 'claimed', 'face', 'rival', 'single', 'historical', 'rejected',
    'penalized', 'repeat', 'one_view', 'timestamp',
])
def test_local_conflict_cannot_override_missing_rival_or_weak_confirmation(bad):
    assert not layout(bad)


def test_replay_can_nominate_the_whole_unowned_query_but_not_a_claimed_one(monkeypatch):
    from stash_ai.recognition import foreground_replay as replay
    from stash_ai.recognition import foreground_layout, foreground_fragments, masked_face_claims
    from types import SimpleNamespace
    monkeypatch.setattr(replay, 'Scores', lambda _: None)
    monkeypatch.setattr(replay, 'contract', lambda _: 'contract')
    monkeypatch.setattr(replay, 'FaceGuard', lambda *args, **kwargs: None)
    monkeypatch.setattr(masked_face_claims, 'reservations', lambda *_: ())
    monkeypatch.setattr(foreground_fragments, 'pair', lambda a, b, *args, **kw: (
        SimpleNamespace(reserved=False), a[1], b[1]))
    monkeypatch.setattr(foreground_layout, 'matches', lambda *args: [([], dict(deferred_competition=True))])
    monkeypatch.setattr(foreground_fragments, 'proposal', lambda *args: True)
    source = dict(scan='new', selected=True, status='accepted', person='p',
                  proof=dict(reason='distinct_visible_subject'))
    query = dict(scan='old', selected=False, status='withheld', face_person=None, person=None,
                 proof=dict(reason='body_group_competing_identity'))
    collision = dict(query, proof=dict(reason='indistinguishable_bodies'))
    other = dict(query, proof=dict(reason='body_anchor_keypoint_rules'))
    scans = [dict(id='new', selected=True), dict(id='old', selected=False)]

    def run():
        return list(replay.layouts(None, scans, [source, query, collision, other], None, {}))

    assert run() == ['old']
    assert not query['selected']
    other['face_person'] = 'another'
    assert not run()
    other.update(face_person=None, status='accepted')
    assert not run()
    other.update(status='withheld', proof=dict(reason='mask_multiple_foregrounds'))
    assert not run()
