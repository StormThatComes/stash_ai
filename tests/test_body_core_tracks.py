from types import SimpleNamespace
from stash_ai.recognition.body_core_tracks import separate


def test_separated_tracks_need_both_independent_support_and_no_bridge():
    rows = [dict(id=str(i),cue=i,scan='s',seconds=i,quality='{}') for i in range(4)]
    graph = [(rows[:2], []), (rows[2:], [])]
    settings = dict(match_threshold=.65, ambiguity_margin=.06, min_support=2, min_appearance_distance=0)
    def score(a,b):
        values = [.92 if (r['cue']<2)==(s['cue']<2) else cross for r in a for s in b]
        return sum(values)/len(values), min(values)
    scores = SimpleNamespace(compare=score)
    cross = .67
    assert separate([rows], graph, scores, settings) == [rows[:2],rows[2:]]
    cross = .8
    assert separate([rows], graph, scores, settings) == [rows]
    cross = .67
    assert separate([rows[:3]], graph, scores, settings) == [rows[:3]]
