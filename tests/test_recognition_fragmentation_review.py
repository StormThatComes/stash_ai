"""Offline cross-checks for the source-free Builder and recognition run export."""
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from stash_ai.recognition.cli import main, parser
from stash_ai.recognition.database import FaceDatabase, encoded
from stash_ai.recognition.fragmentation_records import obs, person
from stash_ai.recognition.fragmentation_review import export
from stash_ai.recognition.goal_builder_catalogue import Catalogue
from stash_ai.recognition.goal_builder_plan import Plan
from tests.test_recognition_goal_builder import masked_fixture
from tests.test_recognition_merge_report import seeded


def read(path):
    with ZipFile(path) as archive:
        assert archive.testzip() is None
        records = {'summary.json', 'goals.json', 'scenes.json', 'runs.json',
                   'catalogue.json', 'observations.jsonl', 'pairs.jsonl'}
        scenes = json.loads(archive.read('scenes.json'))
        diagrams = {f"vtt/scene-{s['scene']}.html" for s in scenes if not s.get('superseded_since_run')}
        assert set(archive.namelist()) == records | diagrams | {'vtt.html'}
        return {Path(name).stem: (json.loads(archive.read(name)) if name.endswith('.json') else
                [json.loads(line) for line in archive.read(name).splitlines()]) for name in records}


def command(config, output):
    return ['report-fragmentation', '--faces-db', str(config.database), '--face-config', str(config.source_path),
            '--output', str(output)]


def test_draft_cli_measures_all_fragments_and_cross_group_controls(tmp_path):
    config, people = seeded(tmp_path, [[1., 0.], [.8, .6], [.6, .8], [0., 1.]])
    plan = Plan(options={'output': 'private-result.json', 'solver-validation': 'not-read.json'})
    plan.add_members(['900', '901', '902'])
    plan.add_members(['903'])
    draft, output = tmp_path/'draft.json', tmp_path/'review.zip'
    plan.save(draft, Catalogue(config).context)
    before = config.database.read_bytes()
    assert main(command(config, output)+['--draft', str(draft)]) == 0
    data = read(output)
    group = data['goals']['groups'][0]
    assert group['current_fragments'] == 3 and group['largest_fragment_share'] == pytest.approx(1/3)
    assert group['retained_support']['independent_core'] == 9
    assert data['summary']['excess_fragments'] == 2
    assert data['summary']['scenes_without_run'] == 4
    assert data['summary']['pairs']['same_person_goal']['pairs'] == 3
    assert data['summary']['pairs']['different_group_control']['pairs'] == 3
    pair = next(x for x in data['pairs'] if set(x['people']) == set(map(person, people[:2])))
    assert pair['strict_core']['mean'] == pytest.approx(.8)
    assert pair['strict_core']['match_margin'] == pytest.approx(-.1)
    assert pair['strict_core']['cohesion_margin'] == pytest.approx(-.05)
    assert not pair['strict_core']['planned_merge']
    assert pair['confirmed_views']['comparisons'] == 1
    assert len(data['observations']) == 12
    assert {r['id'] for r in data['observations']} == {
        oid for ref in data['catalogue']['references'].values() for oid in ref['strict']}
    assert all(r['decision']['policy_matches_current'] for r in data['observations'])
    assert all(r['decision']['reference_selected'] is None for r in data['observations'])
    assert all(r['solver_member']['role'] == 'reference' for r in data['observations'])
    assert config.database.read_bytes() == before
    for private in (*people, str(tmp_path), 'secret', 'private-crop', 'private-result', 'not-read'):
        assert private not in json.dumps(data)


def test_one_snapshot_preserves_physical_labels_split_and_body_evidence(tmp_path):
    config, faces, bodies, people = masked_fixture(tmp_path)
    with FaceDatabase(config.database) as state, state.connection as db:
        db.execute("""UPDATE body_members SET proof=json_set(proof,'$.contact_confirmation',json(?))
                      WHERE observation=?""", (encoded(dict(reason='no_eligible_witness',
            same_frame=dict(confirmed=False, full_body_reason='disconnected_head_shoulder', image='secret'),
            crowding=dict(box_overlap=.6, threshold=.25, mask='secret'))), bodies[0][1]))
    plan = Plan()
    group = plan.add_members(['900', '901'])
    plan.label(group, 'exclude', [faces[0]])
    plan.label(group, 'include', [faces[1]])
    plan.add_split('902', bodies[2][:2])
    plan.set_cast_scenes('1-3')
    out = tmp_path/'review.zip'
    before = config.database.read_bytes()
    export(config, Catalogue(config).context, plan, out)
    data = read(out)
    assert config.database.read_bytes() == before
    goals = data['goals']
    assert goals['groups'][0]['current_samples'] == 5
    assert goals['groups'][0]['members'][0]['excluded_samples'] == 1
    assert goals['splits'][0]['different_people'] == list(map(obs, sorted(bodies[2][:2])))
    assert {r['scene'] for r in goals['complete_cast']} == {'1','2','3'}
    for i, key in enumerate(('observation_exclusions', 'positive_observations')):
        assert set(goals[key][0]['physical_sample']) == {obs(faces[i]), obs(bodies[0][i])}
    rows = {r['id']: r for r in data['observations']}
    assert 'solver_member' not in rows[obs(faces[0])]
    assert 'solver_member' not in rows[obs(bodies[0][1])]
    body = rows[obs(bodies[0][1])]
    assert body['face'] == obs(faces[1])
    assert body['decision']['contact_confirmation']['crowding'] == {'box_overlap': .6, 'threshold': .25}
    assert body['decision']['contact_confirmation']['same_frame']['full_body_reason'] == 'disconnected_head_shoulder'
    assert data['pairs'][0]['body_global']['score'] == pytest.approx(.88)
    assert 'body_similarity' in data['pairs'][0]['body_global']['blockers']
    assert data['pairs'][0]['strict_core']['blockers'] == ['no_eligible_references']
    for value in ('secret', 'pixel_digest', 'base64', 'bounds', 'geometry', 'embedding', 'evidence_thumbnail',
                  'image', 'iVBOR', *faces, *bodies[0], *people):
        assert value not in json.dumps(data)


def test_same_scene_boundaries_and_historical_policy(tmp_path):
    config, people = seeded(tmp_path)
    with FaceDatabase(config.database) as state, state.connection as db:
        first, second = [r[0] for r in db.execute('SELECT id FROM scans ORDER BY scene')]
        db.execute('UPDATE observations SET scan=?,cue=cue+4 WHERE scan=?', (first, second))
        db.execute("UPDATE candidates SET scan=?,policy='older' WHERE scan=?", (first, second))
        db.execute('UPDATE scans SET total=7,cursor=7 WHERE id=?', (first,))
    plan = Plan()
    plan.add_members(['900', '901'])
    out = tmp_path/'review.zip'
    export(config, Catalogue(config).context, plan, out)
    data = read(out)
    assert data['summary']['counts']['face']['other_matching_policy'] == 3
    assert data['summary']['pairs']['same_person_goal']['same_scene'] == 1
    assert data['goals']['groups'][0]['within_scene_excess'] == 1
    assert data['scenes'][0]['fragment_boundaries'] == [dict(group=0, from_cue=2, to_cue=4, gap=1,
                                                              people=list(map(person, people)))]
    assert data['pairs'][0]['local_screen']['1']['can_merge'] is None


def test_latest_real_run_and_builder_use_same_decisions(tmp_path, monkeypatch):
    from tests.test_recognition_run import independent_media, setup, run
    independent_media(monkeypatch)
    config, client, services, _ = setup(tmp_path, monkeypatch)
    assert run(config, services, '1', '2') == 0
    plan = Plan()
    plan.add_members([client.links['1'][-1]])
    before = config.database.read_bytes()
    output = tmp_path/'latest.zip'
    assert main(command(config, output)+['--latest-run']) == 0
    latest = read(output)
    assert latest['summary']['groups'] == 0 and not latest['pairs']
    assert latest['summary']['counts']['face']['observations'] == 6
    run = latest['runs']['retained'][0]
    assert run['policy_matches_current'] and run['rebuilt_count'] == 2
    assert sum(run['selected_face_decisions'].values()) == 6
    assert all(s['rebuild'] == run['run'] for s in latest['scenes'])
    assert all(r['decision']['reference_selected'] is not None for r in latest['observations'])
    assert all(r['gates']['face_detection']['checks'] for r in latest['observations'])
    export(config, Catalogue(config).context, plan, tmp_path/'builder.zip')
    builder = read(tmp_path/'builder.zip')
    assert latest['runs'] == builder['runs']
    assert [r['decision'] for r in latest['observations']] == [r['decision'] for r in builder['observations']]
    assert config.database.read_bytes() == before


def test_exact_run_selection_changed_thresholds_stale_heads_and_unknown_fields(tmp_path):
    config, _ = seeded(tmp_path)
    with FaceDatabase(config.database) as state:
        db = state.connection
        scans = [dict(scan=r['id'], scene=r['scene']) for r in db.execute('SELECT * FROM scans ORDER BY scene')]
        snapshot = config.snapshot()
        snapshot['effective']['recognition']['match_threshold'] = .62
        snapshot['effective']['recognition']['future_vector'] = [123, 456]
        snapshot['source'] = 'PRIVATE_SOURCE'
        run = state.start_run('scope', ['1'], snapshot)
        state.progress(run, 'rebuild', dict(selection=scans[:1], rebuild_selection=scans, matching_policy='old'))
        state.finish_run(run, 'success', dict(error='PRIVATE_ERROR'))
        with db:
            db.execute("UPDATE observations SET quality=json_set(quality,'$.future_field','PRIVATE_QUALITY')")
            db.execute("UPDATE candidates SET payload=json_set(payload,'$.face_comparison',json(?))",
                       (encoded(dict(threshold=.72, score=.65, image='PRIVATE_DATA', secret_numeric=87955,
                                     embedding=[1,2], notes='PRIVATE_NOTE')),))
            db.execute("""INSERT INTO scans SELECT 'new',scope,scene,namespace,'another',policy_sha,
                          manifest,coverage,total,0,'partial' FROM scans WHERE scene='2'""")
        run = state.start_run('scope', [], dict(invocation={'command':'portraits'}))
        state.finish_run(run, 'success', {})
    out = tmp_path/'out.zip'
    assert main(command(config, out)+['--latest-run']) == 0
    data = read(out)
    historical = data['runs']['retained'][0]
    assert historical['settings']['recognition.match_threshold'] == .62
    assert data['runs']['current']['recognition.match_threshold'] == .9
    assert historical['policy_matches_current'] is False
    assert data['scenes'][0]['explicitly_selected'] and not data['scenes'][1]['explicitly_selected']
    assert data['scenes'][1]['superseded_since_run']
    assert 'cursor' not in data['scenes'][1] and 'policy_matches_current' not in data['scenes'][1]
    assert {o['scene'] for o in data['observations']} == {'1'}
    assert data['observations'][0]['decision']['measurements']['score'] == .65
    for field in ('PRIVATE', 'secret_numeric', 'future_vector', 'embedding', str(tmp_path)):
        assert field not in json.dumps(data)


def test_report_never_overwrites_or_leaves_partial_files(tmp_path):
    config, _ = seeded(tmp_path)
    context = Catalogue(config).context
    output = tmp_path/'review.zip'
    with pytest.raises(ValueError, match='No retained'):
        export(config, context, None, output)
    invalid = Plan()
    invalid.add_members(['900', '901'])
    invalid.exclude_scene('900', '1')
    invalid.exclude_scene('900', '2')
    with pytest.raises(ValueError, match='positive evidence'):
        export(config, context, invalid, output)
    assert not output.exists() and not list(tmp_path.glob('.fragmentation-*'))
    output.write_bytes(b'old')
    with pytest.raises(FileExistsError):
        export(config, context, invalid, output)
    assert output.read_bytes() == b'old'
    with pytest.raises(SystemExit):
        parser().parse_args(command(config, output)+['--draft', 'a', '--latest-run'])


def test_degraded_body_measurement_keeps_decision_data(tmp_path, monkeypatch):
    from stash_ai.recognition import body_global
    from stash_ai.recognition.resource_errors import ResourceLimit
    config, _, _, _ = masked_fixture(tmp_path)
    def exceed(*args, **kwargs):
        raise ResourceLimit('PRIVATE diagnostic')
    monkeypatch.setattr(body_global, 'report', exceed)
    plan = Plan()
    plan.add_members(['900', '901'])
    out = tmp_path/'limited.zip'
    export(config, Catalogue(config).context, plan, out)
    data = read(out)
    assert data['summary']['measurement_coverage']['body_global']['complete'] is False
    assert 'body_global' not in data['pairs'][0]
    assert 'PRIVATE' not in json.dumps(data)
    assert data['observations']


def test_gui_export_uses_unsaved_snapshot_in_real_worker(tmp_path, monkeypatch):
    pytest.importorskip('tkinter')
    import time
    from stash_ai.recognition.goal_builder_window import GoalBuilder, filedialog
    from stash_ai.recognition.inspection_runtime import Worker
    config, _ = seeded(tmp_path)
    plan = Plan()
    plan.add_members(['900', '901'])
    out = tmp_path/'gui.zip'
    monkeypatch.setattr(filedialog, 'asksaveasfilename', lambda **kwargs: str(out))
    messages = []
    worker = Worker('test-export')
    button = SimpleNamespace(state=lambda value: None, configure=lambda **kwargs: None)
    builder = SimpleNamespace(window=None, catalogue=Catalogue(config), plan=plan, export_worker=worker,
                              export_button=button, export_vtt=SimpleNamespace(get=lambda: True),
                              export_mode=SimpleNamespace(get=lambda: 'Standard'), baseline=lambda:None,
                              export_hint=lambda:None,
                              message=SimpleNamespace(set=messages.append))
    builder.export_caption = lambda: GoalBuilder.export_caption(builder)
    try:
        assert builder.export_caption() == 'Export fragmentation…'
        GoalBuilder.export_review(builder)
        builder.export_mode.get=lambda:'Replay'
        plan.groups.clear()
        assert builder.export_caption() == 'Export latest run…'
        deadline = time.monotonic()+10
        while worker.future and time.monotonic() < deadline:
            time.sleep(.01)
        worker.poll()
        assert messages[-1].startswith('Exported'), messages
        assert builder.last_zip==str(out)
        data = read(out)
        assert data['summary']['fragmented_groups'] == 1
        assert 'vtt.html' in messages[-1] and data['summary']['vtt']['faces'] == 6
    finally:
        worker.close()


def test_contact_cooccurrence_aliases_and_excluded_scene(tmp_path):
    config, people = seeded(tmp_path)
    with FaceDatabase(config.database) as state, state.connection as db:
        db.execute("""INSERT INTO people SELECT 'retired', scope, namespace, created, '999', 'stale'
                      FROM people WHERE performer='900'""")
        db.execute("INSERT INTO identity_merges VALUES ('retired',?,0,'{}','confirmed')", (people[0],))
        scans = [r[0] for r in db.execute('SELECT id FROM scans ORDER BY scene')]
        db.execute('UPDATE observations SET scan=? WHERE scan=? AND cue=0', scans)
    plan = Plan()
    plan.add_members(['999', '900', '901'])
    out = tmp_path/'contact.zip'
    export(config, Catalogue(config).context, plan, out)
    data = read(out)
    assert data['summary']['excess_fragments'] == 1
    assert data['scenes'][0]['fragment_boundaries'][0]['together'] == sorted(map(person, people))
    assert data['pairs'][0]['strict_core']['cooccurring'] is True
    assert data['pairs'][0]['strict_core']['weakest']['score'] == pytest.approx(.7)
    assert any(r['blocker'].endswith('requires_reflection_strength')
               for r in data['summary']['blockers_by_affected_group'])
    plan.exclude_scene('900', '2')
    export(config, Catalogue(config).context, plan, tmp_path/'excluded.zip')
    data = read(tmp_path/'excluded.zip')
    assert data['goals']['scene_exclusions'] == [dict(group=0, scene='2')]
    assert all('solver_member' not in row for row in data['observations'] if row['scene']=='2')


def test_withheld_query_votes_and_competition_across_all_identities(tmp_path):
    import math
    config, people = seeded(tmp_path, [[1., 0., 0.], [.95, math.sqrt(1-.95**2), 0.], [.85, 0., math.sqrt(1-.85**2)]],
                            recognition=dict(ambiguity_margin=.15), clustering=dict(cohesion_threshold=.8))
    with FaceDatabase(config.database) as state, state.connection as db:
        row = db.execute('SELECT id, payload FROM candidates WHERE person=? LIMIT 1', (people[0],)).fetchone()
        oid = json.loads(row['payload'])['observation']
        votes = dict(independent_support=1, minimum_query_support=2, duplicate_count=1,
                     duplicate_examples=[dict(observation=oid, same_time=False, same_pixels=True)])
        payload = dict(observation=oid, reason='final_recovery_insufficient_support',
                       final_recovery=dict(query_votes=votes, match_gate_range=[.81,.85]))
        db.execute("UPDATE candidates SET status='withheld',person=NULL,payload=? WHERE id=?", (encoded(payload), row['id']))
        db.execute('DELETE FROM members WHERE observation=?', (oid,))
    plan = Plan()
    plan.add_members(['900', '901'])
    output = tmp_path/'rival.zip'
    export(config, Catalogue(config).context, plan, output)
    data = read(output)
    withheld = next(r for r in data['observations'] if r['id'] == obs(oid))
    assert withheld['member'] is None and 'solver_member' not in withheld
    assert withheld['decision']['final_recovery']['query_votes']['duplicates'][0]['same_pixels']
    assert withheld['decision']['measurements']['match_gate_range'] == [.81, .85]
    core = data['pairs'][0]['strict_core']
    assert core['blockers'] == [] and 'competing_view' in core['component_blockers']
    component = data['catalogue']['components']['strict_core'][core['shared_components'][0]]
    assert component['nearest_rival']['rival'] == person(people[2])
    assert component['nearest_rival']['gap'] < .15


def test_physical_pair_and_context_guard(tmp_path):
    config, faces, bodies, _ = masked_fixture(tmp_path)
    plan = Plan(options={'goal-policy': 'identity-physical', 'physical-pair': f'{faces[0]}:{bodies[0][0]}'})
    plan.add_members(['900', '901'])
    context = Catalogue(config).context
    output = tmp_path/'physical.zip'
    export(config, context, plan, output)
    goals = read(output)['goals']
    assert goals['physical_pairs'] == [dict(face=obs(faces[0]), body=obs(bodies[0][0]))]
    assert goals['groups'][0]['current_samples'] == 6
    wrong = tmp_path/'wrong.json'
    plan.save(wrong, dict(context, scope='somewhere else'))
    with pytest.raises(ValueError, match='scope'):
        main(command(config, tmp_path/'wrong.zip')+['--draft', str(wrong)])
    assert not (tmp_path/'wrong.zip').exists()


def test_unlabelled_copresence_veto_without_an_observation(tmp_path, monkeypatch):
    from stash_ai.recognition import fragment_pair_report
    config, _, _, people = masked_fixture(tmp_path)
    veto = dict(fragments=people[:2], cue=2, reason='co_present', opposing_cues=1, support_cues=2)
    monkeypatch.setattr(fragment_pair_report, 'ranked', lambda *args: ([], [veto]))
    plan = Plan()
    plan.add_members(['900', '901'])
    output = tmp_path/'veto.zip'
    export(config, Catalogue(config).context, plan, output)
    rival = read(output)['scenes'][0]['unlabelled_hints']['rivals'][0]
    assert rival['observation'] is None and rival['reason'] == 'co_present'
    assert rival['fragments'] == list(map(person, people[:2]))
    assert rival['cue'] == 2 and rival['opposing_cues'] == 1


def test_hybrid_support_and_linked_person_evidence(tmp_path):
    from tests.test_recognition_merge_solver_hybrid import prepared
    config, _ = prepared(tmp_path, [[1., 0.], [.96, .28]], [[1., 0.], [.8, .6]])
    plan = Plan()
    plan.add_members(['900', '901'])
    output = tmp_path/'hybrid.zip'
    export(config, Catalogue(config).context, plan, output)
    data = read(output)
    assert len(data['observations']) == 6
    for row in data['observations']:
        assert row['associated_person']['status'] == 'ready'
        assert row['associated_person']['quality']['keypoints'] == 17
    pair = data['pairs'][0]['hybrid']
    assert pair['support'] == [3, 3] and pair['min_support'] == 4
    assert pair['body']['margin'] == pytest.approx(-.19)
    assert pair['face']['margin'] == pytest.approx(.16)
    assert 'insufficient_independent_support' in pair['blockers']
