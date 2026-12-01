import pytest

from stash_ai.recognition.config import load
from stash_ai.recognition.merge_report_policy import parameter, patched
from stash_ai.recognition.merge_solver_domains import normalize, registry
from stash_ai.recognition.merge_solver_profiles import profiles


@pytest.mark.parametrize('mode', ['legacy', 'split'])
def test_all_active_sharpness_dimensions_remain_positive_after_rounding(mode):
    base = load('facial_recognition.yml')
    switches = {prefix + 'sharpness_mode': mode for prefix in
                ('clustering.anchor_', 'clustering.auxiliary_', 'sapiensid.identities.anchor_')}
    config = patched(base, switches)
    floors = [key for key in registry(config) if key.endswith('sharpness')]
    assert len(floors) == (3 if mode == 'legacy' else 9)
    config = patched(config, dict.fromkeys(floors, 5.))
    for value in (0., .0000001, -1.):
        candidate = patched(config, normalize(config, dict.fromkeys(floors, value)))
        assert all(parameter(candidate.data, key) > 0 for key in floors)
    # Echoing an unchanged high-precision input must not create a YAML edit.
    key = 'sapiensid.identities.anchor_min_sharpness'
    precise = patched(config, {key: 5.123456789})
    assert normalize(precise, {key: 5.123456789}) == {}
    for _, patch in profiles(config):
        assert all(value > 0 for key, value in patch.items() if key.endswith('sharpness'))


@pytest.mark.parametrize('strict', [False, True])
def test_zero_input_repaired_from_retained_measurements_before_winner_export(tmp_path, strict):
    from tests.test_recognition_body_integration import seeded
    from stash_ai.recognition.fragmentation_report import _open_readonly
    from stash_ai.recognition.merge_goals import resolve
    from stash_ai.recognition.merge_solver import solve
    from stash_ai.recognition.merge_solver_checkpoint import winner_file

    config, _, _, _ = seeded(tmp_path, vectors=[[1, 0]])
    key = 'sapiensid.identities.anchor_min_sharpness'
    config = patched(config, {key: 0.})
    winner = tmp_path / 'winner.yml'
    with _open_readonly(config.database) as db:
        goals = resolve(db, config, [['900']])
        result = solve(config, goals, db, maximum=3, strict=strict, winner_writer=winner_file(winner))
    assert parameter(load(winner).data, key) == 100.
    assert any(row['parameter'] == key and row['proposed'] == 100. for row in result['best_result']['changes'])


def test_unavailable_historical_quality_cannot_abort_sharpness_probes(tmp_path):
    from tests.test_recognition_body_integration import seeded
    from stash_ai.recognition.database import FaceDatabase
    from stash_ai.recognition.merge_goals import resolve
    from stash_ai.recognition.offline_evaluation import _selection
    from stash_ai.recognition.solver_sharpness import with_measured_floors

    config, _, _, _ = seeded(tmp_path, vectors=[[1, 0]])
    with FaceDatabase(config.database) as state:
        db = state.connection
        goals = resolve(db, config, [['900']])
        _, scans = _selection(db, config, None, goals['scope'])
        db.execute("""UPDATE body_observations SET quality='{"quality":null}'""")
        db.execute("UPDATE body_observations SET quality='null' WHERE cue=0")
        bounded = with_measured_floors(config, db, goals, scans)
    key = 'sapiensid.identities.anchor_min_sharpness'
    assert dict(bounded.solver_sharpness_floors)[key] == parameter(config.data, key)
