"""One unsupported appearance cannot publish a duplicate for a supported cohort."""
import math,json
import numpy as np
import pytest
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.rebuild import rebuild_selected
from tests.test_recognition_anchor_views import config_for,A,X,C
from tests.test_recognition_clustering import scan
from tests.test_recognition_replay_checkpoints import configured as with_checkpoints
from tests.test_recognition_scene_context import candidates
from tests.test_recognition_scoped_global_identities import selected


def vector(degrees):
    angle=math.radians(degrees);return np.array([math.cos(angle),math.sin(angle),0.,0.])


@pytest.mark.parametrize('joint',[False,True])
def test_supported_cohort_reuses_identity_and_withholds_one_outlier(tmp_path,joint):
    config=config_for(tmp_path)
    with FaceDatabase(config.database) as db:
        first,_=scan(db,config,'1',[A]*9+[X]*3,count=12)
        if not joint:rebuild_selected(db,[{'scene':'1','scan':first}],config)
        second,_=scan(db,config,'2',[C]*8+[vector(84)],count=9)
        selection=[{'scene':'1','scan':first},{'scene':'2','scan':second}]
        rebuild_selected(db,selection if joint else selection[1:],config)
        owner=candidates(db,first,config)[0][1]
        rows=candidates(db,second,config)
        assert all(r[0]=='accepted' and r[1]==owner and r[2]['reference_role']=='attachment' for r in rows[:8])
        assert rows[-1][0]=='withheld' and rows[-1][1] is None
        assert rows[-1][2]['reason']=='cohort_unresolved'
        assert all(r[2]['cohort_resolution']['frozen'] for r in rows[:8])
        rebuild_selected(db,selection if joint else selection[1:],config)
        assert candidates(db,second,config)==rows


@pytest.mark.parametrize('signed',[.119,.121])
@pytest.mark.parametrize('reverse',[False,True])
def test_training_pose_boundary_preserves_independent_view_support(tmp_path,signed,reverse):
    config=config_for(tmp_path)
    with FaceDatabase(config.database) as db:
        first,_=scan(db,config,'1',[A]*9+[X]*3,count=12)
        second,_=scan(db,config,'2',[C]*3,count=3)
        for row in db.connection.execute('SELECT id,cue,geometry FROM observations WHERE scan=? AND cue>=9',(first,)).fetchall():
            g=json.loads(row['geometry']);d=math.hypot(g[6]-g[4],g[7]-g[5])
            g[8]=(g[4]+g[6])/2+(.119 if row['cue']!=(9 if reverse else 11) else signed)*d
            db.connection.execute('UPDATE observations SET geometry=? WHERE id=?',(json.dumps(g),row['id']))
        db.connection.commit()
        rebuild_selected(db,[{'scene':'1','scan':first},{'scene':'2','scan':second}],config)
        owner=candidates(db,first,config)[0][1]
        assert all(r[0]=='accepted' and r[1]==owner for r in candidates(db,second,config))


def test_training_pose_cannot_bridge_opposite_directions():
    from stash_ai.recognition.view_prototypes import _Cluster
    slot=_Cluster('right','first')
    def geo(signed):
        return [16,16,128,128,49,60,111,60,80+62*signed,84,56,108,104,108,.99]
    for i,signed in enumerate((.121,.119)):
        assert slot.accepts_pose(geo(signed))
        slot.add(dict(scan='s',seconds=i,id=str(i),geometry=geo(signed)),A)
    assert not slot.accepts_pose(geo(-.121))


def test_one_view_query_is_not_independent_cohort_support(tmp_path):
    config=config_for(tmp_path)
    with FaceDatabase(config.database) as db:
        first=selected(db,config,'1',[A]*3+[X]*3)
        owner=candidates(db,first,config)[0][1]
        second=selected(db,config,'2',[C]+[vector(84)]*3)
        assert all(r[1]!=owner for r in candidates(db,second,config))


def test_partial_rebuild_preserves_performer_with_two_claims_out_of_343(tmp_path):
    config = config_for(tmp_path)
    with FaceDatabase(config.database) as db:
        reference, _ = scan(db, config, '1', [A] * 9 + [X] * 3, count=12)
        faces = [A] * 4 + [C] * 2 + [vector(84)] * 341
        scene, _ = scan(db, config, '2', faces, count=len(faces))
        both = [{'scene': '1', 'scan': reference}, {'scene': '2', 'scan': scene}]
        rebuild_selected(db, both, config)
        original = [row[1] for row in candidates(db, scene, config)]
        assert None not in original and len(set(original)) == 2

        for _ in range(2):
            rebuild_selected(db, both[1:], config)
            rows = candidates(db, scene, config)
            assert all(status == 'accepted' for status, _, _ in rows)
            assert [person for _, person, _ in rows] == original
            assert all(payload['reason'] == 'candidate_group' for _, _, payload in rows[4:])


@pytest.mark.parametrize(('matches', 'incremental'), [
    (2, False), (6, False), pytest.param(2, True, id='incremental-checkpoint'),
])
def test_separated_queries_transfer_and_leave_independent_core(tmp_path, matches, incremental):
    # Only the historical identity can train a view. This exercises the
    # per-observation repair after a whole-group historical match fails.
    config = config_for(tmp_path, view_min_support=7)
    if incremental:
        config = with_checkpoints(config, rebuild_checkpoint_mode='incremental')
    with FaceDatabase(config.database) as db:
        reference = selected(db, config, '1', [A] * 19 + [X] * 8)
        owner = candidates(db, reference, config)[0][1]
        scene = selected(db, config, '2', [C] * matches + [vector(110)] * (10 - matches))
        rows = candidates(db, scene, config)
        assert all(status == 'accepted' for status, _, _ in rows)
        assert {person for _, person, _ in rows[:matches]} == {owner}
        local = rows[-1][1]
        assert local and local != owner
        assert {person for _, person, _ in rows[matches:]} == {local}
        for _, _, payload in rows[:matches]:
            proof = payload['cohort_resolution']
            assert proof['proposed_independent_support'] == proof['accepted_independent_support'] == matches
            assert proof['source_retained'] and proof['total_support'] == 10
            assert payload['reference_role'] == 'attachment'
        assert all(row[2]['reason'] == 'candidate_group' for row in rows[matches:])


def test_late_simultaneous_veto_reduces_majority_to_exact_half(tmp_path, monkeypatch):
    from stash_ai.recognition import cohort_repair
    from stash_ai.recognition.clustering import Group, _groups
    from stash_ai.recognition.cohort_resolution import recover
    from stash_ai.recognition.historical_references import History
    from tests.test_recognition_anchor_views import RIVAL

    config = config_for(tmp_path)
    with FaceDatabase(config.database) as db:
        scene = selected(db, config, '1', [C] * 3 + [vector(84)] + [RIVAL] * 3)
        rows = candidates(db, scene, config)
        source, target = rows[0][1], rows[-1][1]
        assert source and target and source != target
        connection = db.connection
        groups = _groups(connection, 'scope', 'ns', config.data['clustering'])
        # The target already owns a different face in one proposed cue.
        connection.execute('UPDATE observations SET cue=1,seconds=1 WHERE scan=? AND cue=4', (scene,))
        people = {row['id']: tuple(row) for row in connection.execute('SELECT * FROM people')}
        history = History((Group(target, (vector(22),), True),), (), people, 'frozen')
        before = candidates(db, scene, config)
        members = list(connection.execute('SELECT * FROM members ORDER BY observation'))
        counts = []
        screen = cohort_repair.screen_conflicts

        def observe_conflicts(db, config):
            counts.append(cohort_repair.support(db)[source])
            screen(db, config)
            counts.append(cohort_repair.support(db)[source])

        monkeypatch.setattr(cohort_repair, 'screen_conflicts', observe_conflicts)
        retained = recover(connection, groups, history, config, {}, source_ids={source})
        assert counts == [3, 2]
        assert retained == {source}
        assert candidates(db, scene, config) == before
        assert list(connection.execute('SELECT * FROM members ORDER BY observation')) == members
