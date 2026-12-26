"""Private evaluation labels enter only after the rebuild has finished."""
import pytest

from stash_ai.recognition import evaluation


def test_a_long_track_cannot_hide_a_lost_last_sighting():
    rows = [dict(observation=str(i), scene='one', truth='frequent', predicted='a') for i in range(10)]
    rows.extend([
        dict(observation='r', scene='two', truth='frequent', predicted='a'),
        dict(observation='u', scene='two', truth='rare', status='provisional', predicted='b'),
        dict(observation='v', scene='two', truth='rare', status='rejected', predicted=None),
        dict(observation='w', scene='three', truth='rare', status='missing', predicted=None)])
    report = evaluation.performer_ledger(rows)
    assert report['coverage']['clean_scene_people'] == 2
    assert report['coverage']['missed_scene_people'] == 2
    assert report['coverage']['consistent_recurring_people'] == 1
    assert report['people']['rare']['scenes']['two']['counts'] == {'provisional': 1, 'rejected': 1}
    assert report['people']['rare']['outcome'] == 'unassigned'
    assert report['people']['frequent']['catalog'] is None
    assert rows[-3]['predicted'] == 'b'


@pytest.mark.parametrize('bad', ['swap', 'alias', 'gap', 'split', 'mixed', None])
def test_preexisting_ids_are_an_independent_check(bad):
    records = [dict(observation='1', scene='one', truth='old', predicted='a'),
               dict(observation='2', scene='two', truth='old', predicted='a'),
               dict(observation='3', scene='two', truth='new', predicted='b')]
    if bad == 'swap':
        for row in records[:2]:
            row['predicted'] = 'b'
        records[2]['predicted'] = 'a'
    if bad == 'alias':
        records[2]['predicted'] = 'a'
    if bad == 'gap':
        records[0]['predicted'] = None
    if bad == 'split':
        records[0]['predicted'] = 'c'
    if bad == 'mixed':
        records[0]['projection_conflict'] = True
    result = evaluation.performer_ledger(records, catalog={'old': 'a'})['people']
    assert (result['old']['catalog'] == 'return') == (bad is None)
    assert (result['new']['catalog'] == 'new') == (bad not in ('swap', 'alias'))
    if bad == 'split':
        assert result['old']['outcome'] == 'split_across_scenes'


def test_real_body_solver_preserves_a_return_and_separates_a_new_identity(tmp_path):
    from stash_ai.recognition.body_identity import rebuild
    from stash_ai.recognition.database import FaceDatabase
    from tests.test_recognition_body_global import configured, scene
    cfg = configured(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        first, ids = scene(db, cfg, '1')
        db.commit()
        rebuild(state, [first], cfg, {first['scan']: []})
        known = db.execute("SELECT person FROM body_members WHERE observation=?", (ids[0],)).fetchone()[0]
        second, later = scene(db, cfg, '2', vectors=[[1, 0], [0, 1]] * 3, times=[0, 0, 1, 1, 2, 2])
        db.commit()
        rebuild(state, [first, second], cfg, {first['scan']: [], second['scan']: []})
        # The test projection is built from input indices, never from model decisions.
        by_id = {r['observation']: r for r in db.execute("SELECT * FROM body_members")}
        rows = [dict(observation=oid, scene='1' if oid in ids else '2', status=by_id[oid]['status'],
                     predicted=by_id[oid]['person'], truth='new' if oid in later[1::2] else 'old')
                for oid in ids + later]
        report = evaluation.performer_ledger(rows, catalog={'old': known})
        assert report['people']['old']['catalog'] == 'return'
        assert report['people']['new']['catalog'] == 'new'
        assert report['coverage']['clean_scene_people'] == 3
