from stash_ai.recognition.builder_collisions import collisions
from stash_ai.recognition.goal_builder_catalogue import Catalogue
from stash_ai.recognition.goal_builder_plan import Group
from stash_ai.recognition.database import FaceDatabase
from tests.test_recognition_observation_exclusions import linked_fixture


def test_group_looks_up_shared_cue_and_both_physical_samples(tmp_path):
    cfg,faces,bodies,people=linked_fixture(tmp_path)
    cat=Catalogue(cfg)
    group=Group(['900','901'],exclude=[faces[0]])
    assert not collisions(cat,group)
    with FaceDatabase(cfg.database) as state, state.connection as db:
        db.execute('UPDATE body_members SET person=? WHERE observation=?',(people[1],bodies[0][0]))
    rows=collisions(cat,group)
    assert {(r[3],r[4],r[5],r[6]) for r in rows}=={
        ('900','face',faces[0],True),('901','body',bodies[0][0],False)}
    assert not collisions(cat, Group(['900']))
