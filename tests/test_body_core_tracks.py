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


def test_untracked_bridge_becomes_a_query_only_after_two_proven_tracks():
    rows = [dict(id=str(i),cue=i,scan='s',seconds=i,quality='{}') for i in range(5)]
    graph = [(rows[:2], []), (rows[3:], [])]
    settings = dict(match_threshold=.65, ambiguity_margin=.06, min_support=2, min_appearance_distance=0)
    def score(a,b):
        values = [.92 if 2 in (r['cue'],s['cue']) or (r['cue']<2)==(s['cue']<2)
                  else .4 for r in a for s in b]
        return sum(values)/len(values), min(values)
    weak, audit = [], {}
    scores = SimpleNamespace(compare=score)
    assert separate([rows], graph, scores, settings, weak=weak, audit=audit)==[rows[:2],rows[3:]]
    assert weak == [rows[2]]
    assert audit['2']['reason']=='separate' and audit['2']['untracked']==1
    weak.clear()
    assert separate([rows[:-1]], graph, scores, settings, weak=weak, audit=audit)==[rows[:-1]]
    assert not weak and audit['0']['reason']=='support'
    assert separate([rows], graph, scores, settings)==[rows]
