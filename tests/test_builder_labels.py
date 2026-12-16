from stash_ai.recognition.builder_labels import freeze, restore
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.goal_builder_catalogue import Catalogue
from stash_ai.recognition.goal_builder_plan import Group, Plan
from tests.test_recognition_goal_builder import masked_fixture


def test_rebind_and_detect_changed_link(tmp_path):
    cfg, faces, bodies, _ = masked_fixture(tmp_path)
    cat = Catalogue(cfg)
    plan = Plan(groups=[Group(['900'],exclude=[faces[0]])])
    frozen = freeze(plan,cat)
    assert faces[0] in frozen
    path = tmp_path/'draft.json'
    plan.save(path,cat.context,fingerprints=frozen)
    # Simulate an observation ID change with stable pixels and a stable partner.
    with FaceDatabase(cfg.database) as state, state.connection as db:
        db.execute('PRAGMA defer_foreign_keys=ON')
        db.execute('UPDATE observations SET id=? WHERE id=?',('new',faces[0]))
        db.execute('UPDATE members SET observation=? WHERE observation=?',('new',faces[0]))
        db.execute('UPDATE body_observations SET face=? WHERE face=?',('new',faces[0]))
    result = Plan.read(path,cat.context,rebind=lambda p,f: restore(p,cat,f))
    assert result.groups[0].exclude==['new']
    with FaceDatabase(cfg.database) as state, state.connection as db:
        db.execute('UPDATE body_observations SET face=NULL WHERE face=?',('new',))
    assert restore(plan,cat,frozen)==(0,[faces[0]])
    assert plan.groups[0].exclude==[faces[0]]


def test_duplicate_target_keeps_both_labels_for_review(tmp_path):
    cfg, faces, _, _ = masked_fixture(tmp_path)
    cat=Catalogue(cfg)
    plan=Plan(groups=[Group(['900'],exclude=[faces[0]])])
    frozen=freeze(plan,cat)
    frozen['other']=frozen[faces[0]]
    plan.groups[0].include.append('other')
    assert set(restore(plan,cat,frozen)[1])=={'other',faces[0]}
    assert plan.groups[0].include==['other']
