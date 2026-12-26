from stash_ai.recognition.evaluation import performer_coverage
from stash_ai.recognition.solver_validation import _metrics


def test_repeated_performers_need_one_clean_id_across_every_scene():
    def row(scene, person, owner):
        return dict(scene=scene, truth=person, predicted=owner)
    rows = [row('1', 'A', 'a'), row('1', 'A', None), row('2', 'A', 'a'),
            row('1', 'B', 'b'), row('2', 'B', None),
            row('1', 'C', 'c'), row('2', 'C', 'd')]
    assert performer_coverage(rows) == dict(scene_people=6, missed_scene_people=1,
        clean_scene_people=5, recurring_people=3, consistent_recurring_people=1)
    rows.append(row('3', 'D', 'a'))
    assert performer_coverage(rows)['consistent_recurring_people'] == 0
    assert performer_coverage(rows)['clean_scene_people'] == 3


def test_mixed_status_split_and_provisional_partner_collision_are_visible():
    labels = {'first': 'A', 'next': 'A', 'peer': 'B'}
    samples = {k: {'slices': []} for k in labels}
    places = {k: ('1', i) for i, k in enumerate(labels)}
    decisions = dict(first=dict(accepted_identity='known'),
                     next=dict(accepted_identity=None, status='provisional', identity='pending'),
                     peer=dict(accepted_identity=None, status='provisional', identity='pending'))
    result = _metrics(labels, samples, places, decisions)
    assert result['physical']['performers']['missed_scene_people'] == 1
    assert result['with_provisional']['false_split_pairs'] == 1
    assert result['with_provisional']['false_merge_pairs'] == 1
    assert result['all']['false_split_pairs'] == result['provisional_only']['false_split_pairs'] == 0


def test_conflicting_modalities_do_not_count_as_clean_even_with_another_good_cue():
    labels = dict(face='A', body='A', later='A')
    result = _metrics(labels, {k: {'slices': []} for k in labels},
                      {k: ('1', int(k == 'later')) for k in labels},
                      {k: dict(accepted_identity='b' if k == 'body' else 'a') for k in labels})
    assert result['physical']['performers']['clean_scene_people'] == 0
