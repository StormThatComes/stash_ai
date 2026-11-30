import json
from uuid import UUID, uuid5

import numpy as np
import pytest
import yaml

from stash_ai.recognition.cli import main
from stash_ai.recognition.config import plain
from stash_ai.recognition.database import FaceDatabase, encoded
from stash_ai.recognition.holdout_ownership import conflicted_join_witness
from stash_ai.recognition.models import namespace
from stash_ai.recognition.rebuild import rebuild_selected
from stash_ai.recognition.scanning import scan_identity
from stash_ai.recognition.solver_validation import HoldoutLabels, holdout_verdict
from tests.test_recognition_body_identity import configuration, scene


def test_same_count_replacement_identifies_the_new_physical_pair():
    labels = {'face-A': 'A', 'body-A': 'A', 'face-B': 'B', 'body-B': 'B', 'face-C': 'C', 'body-C': 'C'}
    samples = {oid: dict(truth=truth, slices=[]) for oid, truth in labels.items()}
    locations = dict.fromkeys(labels, ('11', 3))
    population = HoldoutLabels(samples, labels, locations, {}, labels, {}, {}, {}, [])

    def trial(owners):
        return population.metrics({oid: dict(accepted_identity=owners[truth]) for oid, truth in labels.items()})

    x, y = str(UUID(int=1)), str(UUID(int=2))
    baseline = trial(dict(A=x, B=x, C=y))
    permuted = trial(dict(A=y, B=y, C=x))
    replacement = trial(dict(A=y, B=x, C=x))
    for row in (baseline, permuted, replacement):
        physical = row['physical']
        assert row['all']['false_merge_pairs'] == 4
        assert (physical['false_merge_pairs'], physical['false_split_pairs'], physical['coverage']) == (1, 0, 1)
        assert (physical['co_visible_pairs'], physical['projection_conflicts']) == (3, 0)

    control = holdout_verdict({'baseline/joint': baseline, 'winner/joint': permuted})
    assert control['status'] == 'unchanged'
    assert control['measures']['new_shared_owner_pairs']['pairs'] == []
    changed = holdout_verdict({'baseline/joint': baseline, 'winner/joint': replacement})
    assert changed['status'] == 'regressed'
    assert changed['measures']['new_shared_owner_pairs'] == dict(
        baseline=0, winner=1, status='regressed', pairs=[dict(scene='11', cue=3, people=['B', 'C'])])


@pytest.mark.parametrize('new_location', [('11', 4), ('12', 3)])
def test_moving_the_same_shared_pair_to_another_cue_or_scene_regresses(new_location):
    labels = dict(a1='A', b1='B', a2='A', b2='B')
    samples = {oid: dict(truth=truth, slices=[]) for oid, truth in labels.items()}
    locations = dict(a1=('11', 3), b1=('11', 3), a2=new_location, b2=new_location)
    population = HoldoutLabels(samples, labels, locations, {}, labels, {}, {}, {}, [])

    def trial(mixed_cue):
        return population.metrics({oid: dict(accepted_identity='mixed' if locations[oid] == mixed_cue else truth)
                                   for oid, truth in labels.items()})

    baseline, finalist = trial(('11', 3)), trial(new_location)
    assert len(baseline['physical']['shared_owner_pairs']) == len(finalist['physical']['shared_owner_pairs']) == 1
    verdict = holdout_verdict({'baseline/joint': baseline, 'winner/joint': finalist})
    assert verdict['status'] == 'regressed'
    assert verdict['measures']['new_shared_owner_pairs']['pairs'] == [
        dict(scene=new_location[0], cue=new_location[1], people=['A', 'B'])]


def test_shared_owner_requires_two_bound_people_in_the_same_scene_and_cue():
    labels = dict(face_a='A', body_a='A', face_b='B', face_c='C', provisional='D')
    samples = {oid: dict(truth=truth, slices=[]) for oid, truth in labels.items()}
    locations = dict(face_a=('11', 3), body_a=('11', 3), face_b=('11', 4), face_c=('12', 3),
                     provisional=('11', 3))
    population = HoldoutLabels(samples, labels, locations, {}, labels, {}, {}, {}, [])
    decisions = {oid: dict(accepted_identity='x') for oid in labels}
    decisions['provisional'] = dict(accepted_identity=None, identity='x', status='provisional')
    metrics = population.metrics(decisions)['physical']
    assert metrics['co_visible_pairs'] == 1
    assert metrics['shared_owner_pairs'] == []


def test_conflicted_join_follows_the_physical_pair_across_replays():
    # A has two copies of the body projection. B is in another cue, C in another scene.
    labels = dict(face='A', body='A', duplicate='A', b='B', c='C')
    locations = dict(face=('11', 3), body=('11', 3), duplicate=('11', 3), b=('11', 4), c=('12', 3))

    def replay(face, body, b, c):
        return {oid: dict(accepted_identity=owner) for oid, owner in zip(labels, (face, body, body, b, c))}

    old_ab = replay('x', 'y', 'y', 'z')
    renamed_ab = replay('r', 's', 's', 't')
    new_ac = replay('r', 's', 't', 's')
    resolved = replay('r', 'r', 's', 't')
    ac = [dict(scene='11', cue=3, truth='A'), dict(scene='12', cue=3, truth='C')]
    def witness(before, after):
        return conflicted_join_witness(labels, locations, before, after)

    assert witness(old_ab, renamed_ab) is None
    assert witness(old_ab, resolved) is None
    assert witness(old_ab, new_ac) == ac
    assert witness(resolved, new_ac) == ac  # Only the finalist is conflicted.
    assert witness(old_ab, replay('r', 'r', 's', 'r')) == ac  # Only the baseline is conflicted.
    assert witness(resolved, replay('r', 'r', 's', 'r')) is None


def _holdout_inputs(tmp_path):
    config = configuration(tmp_path)
    config.data['sapiensid']['identities'].update(
        match_threshold=.94, cohesion_threshold=.92, ambiguity_margin=0, tracklet_matching=False)
    config.data['recognition'].update(match_threshold=.9, ambiguity_margin=.01)
    config.data['clustering']['cohesion_threshold'] = .86
    config.source_path.write_text(yaml.safe_dump(plain(config.data)))
    vectors = [[1, 0]] * 3 + [[.85, np.sqrt(1 - .85**2)]] * 3
    with FaceDatabase(config.database) as state:
        db = state.connection
        holdout, bodies = scene(db, config, '11', vectors=vectors)
        scan = holdout['scan']

        def face(cue, truth, vector):
            oid = str(uuid5(UUID(scan), f'{truth}{cue}'))
            quality = dict(pixels=100, sharpness=100., pose_deviation=0., evidence_pixel_sha256=f'{truth}{cue}')
            db.execute('INSERT INTO observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
                       (oid, scan, cue, float(cue), '', '[]', '[]', encoded(quality), None,
                        len(vector), np.asarray(vector, dtype='<f4').tobytes(), None))
            return oid

        # B's face establishes a body bank in the first three cues. At the next cue,
        # A's body can switch to that bank while A's face still has a different owner.
        for cue in range(6):
            face_b = face(cue, 'B', [1, 0, 0, 0])
            if cue < 3:
                db.execute('UPDATE body_observations SET face=? WHERE id=?', (face_b, bodies[cue]))
            else:
                face_a = face(cue, 'A', [0, 1, 0, 0])
                if cue == 3:
                    addresses = (face_a, bodies[cue], face_b)

        training, training_bodies = scene(db, config, '1', vectors=vectors)
        ns = namespace(config)
        db.execute('UPDATE scans SET namespace=?, policy_sha=?', (ns, scan_identity(config, ns)))
        db.commit()
        rebuild_selected(state, [training], config)
        for oid, performer in ((training_bodies[0], '900'), (training_bodies[-1], '901')):
            db.execute('UPDATE people SET performer=? WHERE id IN '
                       "(SELECT person FROM body_members WHERE observation=? AND status='accepted')", (performer, oid))
        db.commit()
    return config, addresses


def test_solver_withholds_same_finalist_for_shared_ownership_with_or_without_partner_labels(tmp_path):
    config, (face_a, body_a, face_b) = _holdout_inputs(tmp_path)
    with FaceDatabase(config.database) as state:
        scan = state.connection.execute('SELECT scan FROM observations WHERE id=?', (face_a,)).fetchone()[0]
    next_face_b = str(uuid5(UUID(scan), 'B4'))
    selected = []
    for case in ('ordinary', 'partners', 'different-cue', 'faces-only', 'rejected'):
        peer = next_face_b if case == 'different-cue' else face_b
        observations = {face_a: dict(truth='A', slices=[]), peer: dict(truth='B', slices=[])}
        if case not in ('faces-only', 'rejected'):
            observations[body_a] = dict(truth='A', slices=[])
        elif case == 'faces-only':
            # The completed holdout cues have faces and no detected bodies.
            with FaceDatabase(config.database) as state:
                db = state.connection
                db.execute("DELETE FROM body_observations WHERE scan IN (SELECT id FROM scans WHERE scene='11')")
                db.commit()
        else:
            with FaceDatabase(config.database) as state:
                state.connection.execute("UPDATE observations SET rejected='invalid_alignment', embedding=NULL, dimensions=0 "
                                         "WHERE scan=?", (scan,))
                state.connection.commit()
        manifest = dict(scenes=['11'], observations=observations, series=[['11', 3, 3]])
        if case == 'partners':
            manifest['partner_sets'] = [[face_a, body_a, face_b]]
        labels, report, winner = (tmp_path / f'{case}.{suffix}' for suffix in ('labels.json', 'report.json', 'yml'))
        labels.write_text(json.dumps(manifest))
        args = ['report-merge', '--solve', '--strict', '--goal-policy', 'strict', '--max-trials', '12',
                '--solver-seed', '0', '--progress-style', 'off', '--performer-set', '900,901',
                '--face-config', str(config.source_path), '--faces-db', str(config.database),
                '--solver-validation', str(labels), '--output', str(report), '--yaml-output', str(winner)]
        assert main(args) == 0
        result = json.loads(report.read_text())
        validation = result['holdout_validation']
        assert result['status'] == 'fully_solved' and result['simulation']['selection'] == ['1']
        assert validation['scenes'] == ['11']
        selected.append((result['selected_trial'], result['best_result']['changes']))
        baseline, finalist = (validation['metrics'][name + '/joint'] for name in ('baseline', 'winner'))
        measure = validation['verdict']['measures']['new_shared_owner_pairs']
        if case == 'rejected':
            assert [m['all']['assigned'] for m in (baseline, finalist)] == [0, 0]
            assert validation['verdict']['status'] == 'insufficient_coverage'
            assert result['yaml_withheld_reason'] == 'holdout_insufficient_coverage'
        elif case == 'faces-only':
            assert validation['verdict']['status'] == 'unchanged' and measure['pairs'] == []
            assert result['yaml_exported'] and winner.is_file()
        else:
            assert [m['all']['false_merge_pairs'] for m in (baseline, finalist)] == [0, 1]
            assert [m['partners']['false_joins'] for m in (baseline, finalist)] == [0, int(case == 'partners')]
            for row in (baseline, finalist):
                physical = row['physical']
                assert (row['all']['false_split_pairs'], row['all']['coverage']) == (1, 1.)
                assert (physical['false_merge_pairs'], physical['false_split_pairs']) == (0, 0)
                assert (physical['coverage'], physical['projection_conflicts']) == (.5, 1)
            assert validation['verdict']['status'] == 'regressed'
            if case == 'different-cue':
                assert measure['pairs'] == []
            else:
                assert measure == dict(baseline=0, winner=1, status='regressed',
                                       pairs=[dict(scene='11', cue=3, people=['A', 'B'])])
            assert validation['verdict']['measures']['new_conflicted_owner_join']['witness'] == [
                dict(scene='11', cue=3, truth='A'), dict(scene='11', cue=4 if case == 'different-cue' else 3, truth='B')]
            assert result['yaml_withheld_reason'] == 'holdout_regressed'
        if case != 'faces-only':
            assert not result['yaml_exported'] and not winner.exists() and 'run_argv' not in result
        if case in ('ordinary', 'partners'):
            winner.write_bytes(b'previous selection\n')
            args[args.index('--output') + 1] = str(tmp_path / f'{case}.retry.json')
            with pytest.raises(FileExistsError, match='distinct new files'):
                main(args)
            assert winner.read_bytes() == b'previous selection\n'
    assert all(choice == selected[0] for choice in selected)
