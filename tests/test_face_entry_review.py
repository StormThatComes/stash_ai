from tests.test_recognition_cross_scene import A, NEAR, config_for, replay, statuses, FaceDatabase
from stash_ai.recognition.local_confirmation import final_pairs


def test_borderline_two_singletons_wait_for_corroboration(tmp_path):
    config = config_for(tmp_path)
    config.data['recognition'].update(match_threshold=.88, ambiguity_margin=.03)
    with FaceDatabase(config.database) as db:
        selected = replay(db,config,[('1',[A]),('2',[NEAR])])
        assert all(r[0]['status']=='withheld' for r in statuses(db,config,selected))
        assert db.connection.execute("SELECT COUNT(*) FROM candidates WHERE "
            "json_extract(payload,'$.cross_scene.reason')='singleton_pair_needs_support'").fetchone()[0] == 2


def test_single_query_has_an_explicit_missing_vote(tmp_path):
    row = dict(id='one',person='target',scan='a',cue=2,embedding=b'',quality='{}')
    diagnostics = {}
    final_pairs(lambda: [row],set(),diagnostics,dict(target=2),config_for(tmp_path),dict(one={'prior'}))
    assert diagnostics['one']['mutual_reason'] == 'no_second_query'
    assert diagnostics['one']['prior_owners'] == ['prior']


def test_one_remote_reference_needs_independent_or_local_confirmation():
    import sqlite3
    from stash_ai.recognition.auxiliary import contested_entry
    from stash_ai.recognition.clustering import Group
    db = sqlite3.connect(':memory:')
    db.row_factory = sqlite3.Row
    db.executescript("""
        CREATE TABLE observations(id TEXT, scan TEXT, seconds REAL, quality TEXT, rejected TEXT);
        CREATE TABLE members(observation TEXT, person TEXT);
        CREATE TABLE candidates(payload TEXT, status TEXT, person TEXT);
        INSERT INTO observations VALUES ('one','remote',1,'{}',NULL), ('duplicate','remote',1,'{}',NULL),
           ('other','remote',2,'{}',NULL), ('near','here',3,'{}',NULL);
    """)
    row = dict(id='query', scan='here')
    settings = dict(match_threshold=.19, ambiguity_margin=.02)
    def blocked(score=.20, ids=('one',), runner=None, extra=(), eligible=None):
        ranked = [(score, 'A', Group('A', [], True, ids), score)]
        if runner is not None:
            ranked.append((runner, 'B', None, runner))
        return contested_entry(db, row, ranked, settings, {'A':extra}, eligible)

    assert blocked()
    assert not blocked(.22)
    assert not blocked(ids=('near',))
    assert not blocked(ids=('one','other'))
    assert blocked(extra=['duplicate'])
    assert not blocked(extra=['other'])
    db.execute("INSERT INTO members VALUES ('near','B')")
    assert blocked(.22, runner=.195)
    db.execute("UPDATE members SET person='C'")
    # A second remote owner should not push local evidence out of the guard.
    assert blocked(.32, runner=.29, eligible={'C':.285})
    assert not blocked(.32, runner=.29, eligible={'C':.27})
    assert not blocked(.32, runner=.29, eligible={})
    assert not blocked(.32, ids=('one','other'), runner=.29, eligible={'C':.285})
    db.execute("INSERT INTO candidates VALUES ('{\"observation\":\"near\",\"reason\":\"auxiliary_identity\"}', 'accepted','C')")
    assert not blocked(.32, runner=.29, eligible={'C':.285})
    db.execute("DELETE FROM candidates")
    db.execute("UPDATE members SET person='A'")
    assert not blocked()
    db.close()
