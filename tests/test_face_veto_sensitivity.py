from stash_ai.recognition.fragmentation_audit import veto
from stash_ai.recognition.fragmentation_records import obs
from stash_ai.recognition.database import FaceDatabase
from tests.test_recognition_fragmentation_review import seeded


def test_endpoint_sensitivity_and_order_when_smaller_side_is_first(tmp_path):
    cfg, people = seeded(tmp_path, [[1.,0.], [0.,1.]])
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        sides = [dict.fromkeys([r[0] for r in db.execute('SELECT observation FROM members WHERE person=?',(p,))],
                               'strict') for p in people]
        sides[0].popitem()
        first = obs(next(iter(sides[0])))
        report = veto(db, sides, .5, 6, restrictions_by_side=[({first},set()),(set(),set())])
        assert report['complete'] and len(report['lowest']) == 6
        assert report['repeated_across_both_sides']
        assert [r['violations'] for r in report['omit_endpoint']] == [3,4]
        assert report['after_exclusions']['violations'] == 3
        assert report['after_exclusions']['weakest']['witnesses'][0]['id'] != first
        sides[0].popitem()
        result = veto(db,sides,.5,6)
        assert not result['repeated_across_both_sides']
        assert result['omit_endpoint'][0]['comparisons'] == 0
