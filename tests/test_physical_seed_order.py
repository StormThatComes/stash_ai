import json
from types import SimpleNamespace

from stash_ai.recognition import body_identity, body_seed_modes as seeds


def test_seed_window_ignores_uuid_and_copresent_bystanders(monkeypatch):
    monkeypatch.setattr(body_identity, 'anchor', lambda *args: True)
    guard = SimpleNamespace(allows=lambda *args: True)
    measured = []

    def compare(_, a, b):
        assert a['cue'] != b['cue']
        measured.append((a['index'], b['index']))
        return .9 if a['index'] == 0 else .7

    monkeypatch.setattr(seeds, 'body_similarity', compare)
    settings = dict(match_threshold=.5, cohesion_threshold=.4, min_appearance_distance=0)
    for reverse in (False, True):
        measured.clear()
        rows = [dict(id=str(30 - i if reverse else i), index=i, scan='s', cue=int(i >= 10),
                     quality=json.dumps({'quality': {'pixel_digest': str(i)}}),
                     geometry=json.dumps({'bounds': [i, 0, i + 1, 10]})) for i in range(20)]
        result = seeds.paired_order(rows[::-1] if reverse else rows, settings, None, guard)
        assert [r['index'] for r in result] == [0, 10, *range(1, 10), *range(11, 20)]
        assert len(measured) == 80
