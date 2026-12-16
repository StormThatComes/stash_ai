import pytest

from stash_ai.recognition.builder_labels import freeze, restore
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.goal_builder_catalogue import Catalogue
from stash_ai.recognition.goal_builder_plan import Group, Plan
from tests.test_recognition_goal_builder import masked_fixture


def rejected_face_labels(tmp_path):
    cfg, faces, bodies, _ = masked_fixture(tmp_path)
    with FaceDatabase(cfg.database) as state, state.connection as db:
        # Collection retains the face link even when only the body passed admission.
        for face in faces[:2]:
            db.execute('DELETE FROM members WHERE observation=?', (face,))
            db.execute("UPDATE observations SET rejected='face_too_small', embedding=NULL, crop=NULL WHERE id=?",
                       (face,))
            db.execute("UPDATE body_observations SET quality=json_set(quality,'$.face_status','rejected') "
                       "WHERE face=?", (face,))
    cat = Catalogue(cfg)
    first, second, third = [card[0] for card in cat.samples('900')[0]]
    assert [first, second, third] == [*bodies[0][:2], faces[2]]
    plan = Plan(groups=[Group(['900'], include=[first, third], exclude=[second])])
    cat.validate(plan)
    return cat, plan


@pytest.mark.parametrize('legacy', [False, True])
def test_unchanged_draft_with_two_rejected_face_links(tmp_path, legacy):
    cat, plan = rejected_face_labels(tmp_path)
    before = cat.config.database.read_bytes()
    group = plan.groups[0]
    frozen = freeze(plan, cat)
    if legacy:
        # Older drafts only saved the fully fingerprinted face + body pair.
        third = group.include[1]
        frozen = {third: frozen[third]}
    else:
        assert set(frozen) == set(group.include + group.exclude)
    path = tmp_path / 'draft.json'
    plan.save(path, cat.context, fingerprints=frozen)
    checks = []
    loaded = Plan.read(path, cat.context, rebind=lambda p, f: checks.append(restore(p, cat, f)))
    assert checks == [(0, [])]
    assert loaded == plan
    assert cat.config.database.read_bytes() == before


def test_rejected_face_link_cannot_be_changed_or_used_to_rebind(tmp_path):
    cat, plan = rejected_face_labels(tmp_path)
    frozen = freeze(plan, cat)
    first, third = plan.groups[0].include
    second, = plan.groups[0].exclude
    with FaceDatabase(cat.config.database) as state, state.connection as db:
        # A different rejected face has no pixel signature either.
        db.execute("INSERT INTO observations SELECT 'replacement',scan,cue,seconds,source,rect,geometry,"
                   "quality,rejected,dimensions,embedding,crop FROM observations WHERE id="
                   "(SELECT face FROM body_observations WHERE id=?)", (first,))
        db.execute("UPDATE body_observations SET face='replacement' WHERE id=?", (first,))
        db.execute('PRAGMA defer_foreign_keys=ON')
        db.execute("UPDATE body_observations SET id='other' WHERE id=?", (second,))
        for table in ('body_members', 'body_origins', 'body_quality_masks'):
            db.execute(f"UPDATE {table} SET observation='other' WHERE observation=?", (second,))
    assert restore(plan, cat, frozen) == (0, sorted([first, second]))
    assert plan.groups[0] == Group(['900'], include=[first, third], exclude=[second])


def test_missing_fingerprint_does_not_bypass_a_broken_link(tmp_path):
    cat, plan = rejected_face_labels(tmp_path)
    first, third = plan.groups[0].include
    with FaceDatabase(cat.config.database) as state, state.connection as db:
        db.execute('UPDATE body_observations SET face=? WHERE id=?', (third, first))
    frozen = freeze(plan, cat)
    assert first not in frozen
    assert restore(plan, cat, frozen) == (0, [first])


@pytest.mark.parametrize('change', ["status='partial'", "policy_sha='old'", "scope='other'"])
def test_missing_legacy_fingerprint_requires_a_current_sample(tmp_path, change):
    cat, plan = rejected_face_labels(tmp_path)
    plan.groups[0].exclude.append('missing')
    with FaceDatabase(cat.config.database) as state, state.connection as db:
        db.execute(f"UPDATE scans SET {change} WHERE scene='1'")
    group = plan.groups[0]
    assert restore(plan, cat, {}) == (0, sorted(group.include + group.exclude))


def test_duplicate_pixels_verify_only_the_original_id(tmp_path):
    cfg, _, bodies, _ = masked_fixture(tmp_path)
    cat = Catalogue(cfg)
    oid = bodies[1][0]
    plan = Plan(groups=[Group(['901'], exclude=[oid])])
    unique = freeze(plan, cat)
    with FaceDatabase(cfg.database) as state, state.connection as db:
        db.execute("INSERT INTO body_observations SELECT 'copy',scan,cue,seconds,contract,face,geometry,"
                   "quality,rejected,embedding,crop FROM body_observations WHERE id=?", (oid,))
    # A formerly unique match has become ambiguous since the draft was saved.
    assert restore(plan, cat, unique) == (0, [oid])
    duplicate = freeze(plan, cat)
    assert oid in duplicate
    assert restore(plan, cat, duplicate) == (0, [])
    assert restore(plan, cat, {}) == (0, [])
    with FaceDatabase(cfg.database) as state, state.connection as db:
        db.execute("UPDATE body_observations SET contract='retired' WHERE id=?", (oid,))
    assert restore(plan, cat, duplicate) == (0, [oid])
    assert restore(plan, cat, {}) == (0, [oid])
    assert plan.groups[0].exclude == [oid]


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
