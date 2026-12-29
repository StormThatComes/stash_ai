"""A lower assignment score cannot by itself prove a rival is absent."""
from types import SimpleNamespace
import pytest

from stash_ai.recognition.body_numeric import domain, domain_adjusted_score
from stash_ai.recognition.foreground_cohort import resolve
from stash_ai.recognition.foreground_identity import Scene
from tests.test_foreground_cohort import group, RECORD
from tests.test_foreground_identity import change


def evaluate(*, penalty=.1, missing=True, mixed=True, variant=None):
    rows, decisions = [], {}
    for cue, count in enumerate([4, 4, 2]):
        for i, (row, d) in enumerate(group(cue, count=count)):
            mode = 'masked' if mixed and cue == 0 and i > 1 else 'full'
            if variant == 'lonely' and cue == 0:
                mode = 'masked' if i == 0 else 'full'
            if variant == 'unknown' and cue == 0 and i > 1:
                mode = None
            raw = .40 if cue == 0 else .7
            if variant == 'weak' and cue == 1:
                raw = .3
            if variant == 'distinct' and cue == 0 and i == 0:
                raw = .15
            if variant == 'face' and cue == 2:
                row['face_person'] = 'owner'
            if variant == 'repeat' and cue == 1:
                change(row, pixel_digest=f'0-{i}')
            row['_vector'] = raw
            change(row, embedding_foreground=mode, detected_people=4 if missing else count)
            d.update(status='accepted', person=f'body-{i}', reason='body_scene_core', role='anchor')
            rows.append(row)
            decisions[row['id']] = d
    def compare(row, witnesses):
        other, = witnesses
        raw = min(row['_vector'], other['_vector'])
        v = domain_adjusted_score(raw, domain(row), domain(other), penalty)
        return v, v
    scores = SimpleNamespace(compare_query=compare, mask_penalty=penalty, face_similarity=min)
    settings = dict(min_support=2, ambiguity_margin=.01, match_threshold=.36, cohesion_threshold=.315)
    scene = Scene(rows, decisions, settings, scores, SimpleNamespace(allows=lambda *_: True), RECORD)
    resolve(scene, RECORD)
    return decisions


def test_penalty_does_not_hide_repeated_physical_rivals():
    out = evaluate()
    assert all(r['status'] == 'withheld' and not r.get('person') for r in out.values())
    assert all(r['reason'] == 'indistinguishable_bodies' for r in out.values())
    assert all(r['mask_cohort']['raw_collision_veto'] and r['mask_cohort']['subjects'] == 0
               for r in out.values())


@pytest.mark.parametrize('bad', ['weak', 'repeat', 'distinct', 'face', 'lonely'])
def test_drop_in_match_score_alone_is_insufficient(bad):
    out = evaluate(variant=bad)
    assert all(r['status'] == 'accepted' and r['reason'] == 'body_scene_core' for r in out.values())


def test_complete_counts_cannot_invoke_extra_veto():
    assert all(r['status'] == 'accepted' for r in evaluate(missing=False).values())


@pytest.mark.parametrize('options', [dict(mixed=False), dict(penalty=0), dict(variant='unknown')])
def test_existing_layout_wins_when_no_penalty_hides_it(options):
    result = evaluate(**options)
    assert all('raw_collision_veto' not in r.get('mask_cohort', {}) for r in result.values())
