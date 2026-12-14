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
