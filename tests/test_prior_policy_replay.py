"""Recompute historical face roles without treating prior owners as evidence."""
import pytest

from stash_ai.recognition.clustering import matching_policy
from stash_ai.recognition.corroborated_views import previous_hints, previous_queries, previous_strict
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.rebuild import rebuild_selected
from stash_ai.recognition.rebuild_cache import input_context
from tests.test_recognition_corroborated_views import seed
from tests.test_recognition_deterministic_resolution import configured
from tests.test_recognition_frozen_partition import fixture
from tests.test_recognition_query_support import appearance
from tests.test_recognition_rebuild import changed
from tests.test_recognition_scene_context import candidates


def downgrade(db, scan):
    db.execute("""UPDATE candidates SET payload=json_set(payload,
        '$.reason','hybrid_identity','$.prior_reason','candidate_group',
        '$.reference_role','attachment','$.reference_selected',json('false'))
        WHERE scan=? AND status='accepted'""", (scan,))
    db.commit()


@pytest.mark.parametrize('case', ['new_policy', 'current', 'rejected', 'unsupported'])
def test_downgraded_source_must_pass_fresh_admission_before_becoming_a_core(tmp_path, case):
    old = changed(configured(tmp_path), recognition={'min_identity_support': 3})
    cfg = old if case == 'current' else changed(old, recognition={'min_merge_support': 4})
    assert (matching_policy(old) == matching_policy(cfg)) == (case == 'current')
    with FaceDatabase(old.database) as state:
        db = state.connection
        item = fixture(state, old, '1', [appearance(0)]*3)
        rebuild_selected(state, [item], old)
        owner = candidates(state, item['scan'], old)[0][1]
        assert owner
        downgrade(db, item['scan'])
        if case == 'rejected':
            db.execute("UPDATE observations SET rejected='face_blurred'")
        elif case == 'unsupported':
            db.execute("UPDATE observations SET rejected='face_blurred' WHERE cue>0")
        db.commit()
        rebuild_selected(state, [item], cfg)
        assigned = list(db.execute('SELECT observation,person FROM members ORDER BY observation'))
        if case != 'new_policy':
            assert not assigned
            return
        assert len(assigned) == 3 and {p for _, p in assigned} == {owner}
        assert all(d['reference_role'] == 'strict' for _, _, d in candidates(state, item['scan'], cfg))
        rebuild_selected(state, [item], cfg)
        assert list(db.execute('SELECT observation,person FROM members ORDER BY observation')) == assigned


def test_latest_decision_controls_each_role_and_checkpoint_stamp(tmp_path):
    cfg = configured(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        item = fixture(state, cfg, '1', [appearance(0)]*3)
        rebuild_selected(state, [item], cfg)
        downgrade(db, item['scan'])
        args = db, [item], cfg, 'scope', 'ns'
        identity = db.execute('SELECT id FROM observations ORDER BY cue LIMIT 1').fetchone()[0]
        before = input_context(db, [item], 'scope', 'ns', cfg)
        assert len(list(previous_queries(*args))) == 3
        db.execute("""INSERT INTO candidates SELECT 'newer',scan,'other',person,status,payload
            FROM candidates WHERE json_extract(payload,'$.observation')=?""", (identity,))
        db.commit()
        assert input_context(db, [item], 'scope', 'ns', cfg) != before
        remaining = list(previous_queries(*args))
        assert identity not in remaining and len(remaining) == 2
        assert not list(previous_strict(*args))
        db.execute("DELETE FROM candidates WHERE id='newer'")
        assert identity in previous_queries(*args)


def test_old_query_cohorts_cannot_supply_a_negative_hint(tmp_path):
    cfg = configured(tmp_path)
    with FaceDatabase(cfg.database) as state:
        source, queries = seed(state, cfg)
        db = state.connection
        assert previous_hints(db, cfg, 'scope', 'ns')
        for q in queries:
            db.execute("UPDATE candidates SET policy='previous' WHERE scan=?", (q['scan'],))
        db.commit()
        assert not previous_hints(db, cfg, 'scope', 'ns')
        assert list(previous_strict(db, [source], cfg, 'scope', 'ns'))
