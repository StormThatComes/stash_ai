import json
import shlex
import zlib
from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition.cli import parser
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.goal_builder_catalogue import Catalogue, PAGE
from stash_ai.recognition.goal_builder_plan import Group, Plan, command, command_parser
from tests.test_recognition_observation_exclusions import linked_fixture


def masked_fixture(tmp_path):
    config, faces, bodies, people = linked_fixture(tmp_path)
    face, body = BytesIO(), BytesIO()
    Image.new('RGB', (40, 40), 'red').save(face, 'PNG')
    Image.new('RGB', (120, 240), 'blue').save(body, 'PNG')
    bits = np.zeros((240, 120), dtype=bool)
    bits[:, :60] = True
    mask = zlib.compress(np.packbits(bits).tobytes())
    with FaceDatabase(config.database) as state, state.connection as db:
        db.execute("UPDATE observations SET crop=?,quality=json_set(quality,'$.crop_bounds',json('[150,210,190,250]'))",
                   (face.getvalue(),))
        db.execute('UPDATE body_observations SET crop=?,geometry=?',
                   (body.getvalue(), json.dumps(dict(bounds=[100, 200, 220, 440]))))
        db.execute('UPDATE body_observations SET crop=NULL WHERE id=?', (bodies[0][1],))
        db.executemany('INSERT INTO body_quality_masks VALUES (?,?)',
                       [(oid, mask) for oid in [*bodies[0][:2], bodies[1][0]]])
        db.execute('INSERT INTO body_quality_masks VALUES (?,?)', (bodies[1][1], b'broken'))
    return config, faces, bodies, people


def test_masks_follow_the_physical_sample_in_tiles_and_zoom(tmp_path):
    config, faces, bodies, _ = masked_fixture(tmp_path)
    before = config.database.read_bytes()
    catalogue = Catalogue(config)
    plain, _ = catalogue.samples('900')
    masked, _ = catalogue.samples('900', masks=True)
    assert [card[0] for card in masked] == faces
    assert plain[0][2].size == (40, 40)
    assert masked[0][2].size == (50, 100)
    for performer, oid in [('900', faces[0]), ('901', bodies[1][0])]:
        tile = catalogue.samples(performer, masks=True)[0][0][2]
        zoom = catalogue.zoom(oid, masks=True)
        assert zoom.size == (120, 240)
        for image in (tile, zoom):
            assert image.getpixel((0, 0))[1] > 0
            assert image.getpixel((image.width-1, 0)) == (0, 0, 255)
    # Only the first 10 pixels of the retained face crop overlap the foreground.
    for image in (masked[1][2], catalogue.zoom(faces[1], masks=True)):
        assert image.getpixel((9, 0))[1] > 0
        assert image.getpixel((10, 0)) == (255, 0, 0)
    assert catalogue.zoom(faces[0]).tobytes() == plain[0][2].tobytes()
    assert config.database.read_bytes() == before


def test_missing_corrupt_or_other_owners_masks_leave_crops_clean(tmp_path):
    config, faces, bodies, people = masked_fixture(tmp_path)
    with FaceDatabase(config.database) as state, state.connection as db:
        db.execute('UPDATE body_members SET person=? WHERE observation=?', (people[2], bodies[0][0]))
        db.execute("UPDATE observations SET quality=json_set(quality,'$.crop_bounds',json('[170,210,210,250]')) "
                   "WHERE id=?", (faces[1],))  # The face crop misses the mask foreground.
        db.execute('INSERT INTO body_quality_masks VALUES (?,?)', (bodies[0][2], b'broken'))
    catalogue = Catalogue(config)
    for performer, indices in [('900', (0, 1, 2)), ('901', (1, 2))]:
        plain, _ = catalogue.samples(performer)
        masked, _ = catalogue.samples(performer, masks=True)
        for index in indices:
            oid, caption, image = masked[index]
            assert 'no mask' in caption
            assert image.tobytes() == plain[index][2].tobytes()
            assert catalogue.zoom(oid, masks=True).tobytes() == catalogue.zoom(oid).tobytes()
    assert catalogue.zoom(faces[0], masks=True).getpixel((0, 0)) == (255, 0, 0)


def test_draft_round_trip_and_command_tokens(tmp_path):
    context = dict(scope='scope', database=str(tmp_path / "performer's faces.db"), yaml='odd $name.yml')
    plan = Plan(goal_first=True, resume=True, options={'checkpoint': 'solver journal.json', 'solver-trials': '4'})
    plan.add_members(['11','12'])
    plan.add_members(['21','22'])
    plan.label(plan.groups[0], 'include', ['x'])
    plan.label(plan.groups[1], 'exclude', ['y'])
    plan.add_split('31', ['a','b'])
    plan.add_split('32', [])
    path = tmp_path / 'draft.json'
    plan.save(path, context)
    assert Plan.read(path, context) == plan
    args = plan.arguments(context)
    assert shlex.split(command(args, 'Bash')) == ['python', 'stash_ai.py', 'recognition', *args]
    assert "performer''s faces.db'" in command(args, 'PowerShell')
    assert "'odd $name.yml'" in command(args, 'PowerShell')
    parsed = parser().parse_args(args)
    assert parsed.performer_set == [['11','12'], ['21','22']]
    assert parsed.split_performer == [('31', ('a','b')), ('32', ())]
    assert parsed.include_performer_observation == [('11','x')]
    assert parsed.exclude_performer_observation == [('21','y')]
    assert parsed.resume and parsed.solver_goal_first and parsed.solver_trials == 4
    with pytest.raises(ValueError):
        Plan.read(path, dict(context, scope='other'))
    doc = json.loads(path.read_text())
    doc['splits'] = {'11': []}
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='merge group'):
        Plan.read(path, context)
    plan.add_members(['12'], plan.groups[1], move=True)
    assert plan.groups == [Group(['11'], ['x']), Group(['21', '22', '12'], exclude=['y'])]
    with pytest.raises(ValueError, match='different|Select|already'):
        plan.add_members(['12'])


def test_partial_split_draft_and_settings_use_cli_validation(tmp_path):
    context = dict(scope='s', database='db', yaml='')
    plan = Plan(splits={'1': ['obs-a']})
    path = tmp_path / 'partial.json'
    plan.save(path, context)
    restored = Plan.read(path, context)
    cli = command_parser()
    with pytest.raises(ValueError, match='distinct people'):
        cli.parse_args(restored.arguments(context))
    restored.add_split('1', ['obs-b'])
    restored.resume = True
    with pytest.raises(ValueError, match='checkpoint'):
        cli.parse_args(restored.arguments(context))
    assert parser().parse_args(['solver-builder', '--scope', 's']).scope == 's'


def test_catalogue_physical_samples_and_stale_goals(tmp_path):
    config, faces, bodies, people = linked_fixture(tmp_path)
    image = BytesIO()
    Image.new('RGB', (160, 30), 'red').save(image, 'PNG')
    with FaceDatabase(config.database) as state:
        db = state.connection
        db.execute('INSERT INTO portraits VALUES (?,?,?,?,?,?,?,?)',
                   ('portrait', 'scope', people[0], '1', '{}', image.getvalue(), '', 'published'))
        db.execute('UPDATE body_observations SET crop=? WHERE id=?', (image.getvalue(), bodies[0][1]))
        db.execute('UPDATE observations SET crop=? WHERE id=?', (image.getvalue(), faces[0]))
        db.commit()
    before = config.database.read_bytes()
    catalogue = Catalogue(config)
    cards, more = catalogue.portraits(search='900', scene='1')
    assert not more and [p[0] for p in cards] == ['900'] and cards[0][2].size == (104,20)
    assert catalogue.portraits(search='900', scene='2') == ([], False)
    samples, more = catalogue.samples('900')
    assert not more and [p[0] for p in samples] == faces
    assert samples[0][2].getpixel((0,0)) == (255,0,0)
    assert catalogue.zoom(faces[0]).size == (160,30)
    assert 'face + body' in samples[1][1]
    assert samples[1][2] is not None and catalogue.zoom(faces[1]).size == (160,30)
    assert {p[0] for p in catalogue.samples('901')[0]} == set(bodies[1])
    plan = Plan(groups=[Group(['901','902'])], splits={'900': [faces[0], faces[1]]})
    catalogue.validate(plan)
    plan.splits['900'] = [faces[0], bodies[0][0]]
    with pytest.raises(ValueError, match='different physical samples'):
        catalogue.validate(plan)
    plan.splits.clear()
    plan.label(plan.groups[0], 'include', [faces[0]])
    plan.label(plan.groups[0], 'exclude', [bodies[0][0]])
    with pytest.raises(ValueError, match='Contradictory'):
        catalogue.validate(plan)
    assert before == config.database.read_bytes()
    with FaceDatabase(config.database) as state:
        state.connection.execute('INSERT INTO identity_merges VALUES (?,?,?,?,?)', (people[1], people[0], 10, '{}', 'confirmed'))
        state.connection.commit()
    with pytest.raises(ValueError, match='another merge group'):
        catalogue.validate(Plan(groups=[Group(['900']), Group(['901'])]))


def test_portrait_pages_only_offer_performers_with_browsable_samples(tmp_path):
    config, faces, _, people = linked_fixture(tmp_path)
    catalogue = Catalogue(config)
    expected = ['900', '901', '902']
    with FaceDatabase(config.database) as state:
        db = state.connection
        # These historical bindings sort before all eligible performers.
        empty = [(f'empty-{i}', 'scope', catalogue.ns, 10, str(i+1), f'e{i}') for i in range(PAGE+1)]
        db.executemany('INSERT INTO people VALUES (?,?,?,?,?,?)', empty)
        portrait = BytesIO()
        Image.new('RGB', (12, 12)).save(portrait, 'PNG')
        db.execute("INSERT INTO portraits VALUES ('old','scope','empty-0','1','{}',?,NULL,'published')",
                   (portrait.getvalue(),))
        # More than one page of eligible bindings, including faces without thumbnail bytes.
        for i in range(PAGE):
            performer = str(1000+i)
            person, sample = 'person-'+performer, 'face-'+performer
            expected.append(performer)
            db.execute('INSERT INTO people VALUES (?,?,?,?,?,?)', (person, 'scope', catalogue.ns, 10, performer, person))
            db.execute('INSERT INTO observations SELECT ?,scan,cue,seconds,source,rect,geometry,quality,rejected,'
                       'dimensions,embedding,NULL FROM observations WHERE id=?', (sample, faces[0]))
            db.execute('INSERT INTO members VALUES (?,?)', (sample, person))
        db.commit()

    first, more = catalogue.portraits()
    assert len(first) == PAGE and more
    last, more = catalogue.portraits(offset=PAGE)
    assert not more
    assert [card[0] for card in first + last] == expected
    for performer, _, _ in first + last:
        assert catalogue.samples(performer)[0]
    assert catalogue.samples('1') == ([], False)
    assert catalogue.portraits(search='1000')[0] == [('1000', 'Performer 1000', None)]
    assert catalogue.portraits(scene='2')[0][0][0] == '901'  # Body-only performer.

    with FaceDatabase(config.database) as state:
        db = state.connection
        db.execute("UPDATE body_members SET status='withheld' WHERE person=?", (people[1],))
        db.execute("UPDATE scans SET status='partial' WHERE scene='3'")
        db.commit()
    assert [row[0] for row in catalogue.portraits(search='90')[0]] == ['900']
    for performer, scene in [('901', '2'), ('902', '3')]:
        assert catalogue.samples(performer) == ([], False)
        assert catalogue.portraits(scene=scene) == ([], False)
    with FaceDatabase(config.database) as state:
        state.connection.execute("UPDATE scans SET policy_sha='previous-scan-policy' WHERE scene='1'")
        state.connection.commit()
    assert catalogue.portraits() == ([], False)


def test_complete_cast_drafts_ranges_and_copy_validation(tmp_path):
    config, _, _, _ = linked_fixture(tmp_path)
    catalogue = Catalogue(config)
    plan = Plan(groups=[Group(['900'])])
    path = tmp_path / 'draft.json'
    plan.save(path, catalogue.context)
    legacy = json.loads(path.read_text())
    del legacy['complete_cast_scenes']
    path.write_text(json.dumps(legacy))
    assert Plan.read(path, catalogue.context).complete_cast_scenes == ''
    plan.set_cast_scenes('002, 1-3, 3')
    assert plan.complete_cast_scenes == '1-3'
    with pytest.raises(ValueError, match='Invalid complete cast'):
        plan.set_cast_scenes('3-1')
    assert plan.complete_cast_scenes == '1-3'
    plan.toggle_cast_scene('2', False)
    assert plan.complete_cast_scenes == '1,3'
    plan.toggle_cast_scene('2', True)
    plan.save(path, catalogue.context)
    loaded = Plan.read(path, catalogue.context)
    assert loaded == plan
    parsed = parser().parse_args(loaded.arguments(catalogue.context))
    assert parsed.complete_cast_scenes == [(1, 3)]
    catalogue.validate(loaded)
    with FaceDatabase(config.database) as state:
        state.connection.execute("DELETE FROM body_members WHERE observation IN (SELECT b.id FROM body_observations b "
                                 "JOIN scans s ON s.id=b.scan WHERE s.scene='3')")
        state.connection.commit()
    assert '3' not in catalogue.scenes()
    catalogue.validate(loaded)  # A manually declared complete scan can have a cast ceiling of zero.
    plan.set_cast_scenes('1-99999999999999')
    with pytest.raises(ValueError, match='Complete cast scene 4'):
        catalogue.validate(plan)
    plan.set_cast_scenes('')
    assert '--complete-cast-scenes' not in plan.arguments(catalogue.context)


def test_scene_groups_follow_portrait_and_sample_eligibility(tmp_path):
    config, faces, _, people = linked_fixture(tmp_path)
    catalogue = Catalogue(config)
    with FaceDatabase(config.database) as state:
        db = state.connection
        db.execute("""INSERT INTO observations SELECT 'another-face',s.id,o.cue,o.seconds,o.source,o.rect,o.geometry,
                      o.quality,o.rejected,o.dimensions,o.embedding,NULL FROM observations o,scans s
                      WHERE o.id=? AND s.scene='2'""", (faces[0],))
        db.execute('INSERT INTO members VALUES (?,?)', ('another-face', people[0]))
        db.commit()
    assert catalogue.scenes() == ['1','2','3']
    assert catalogue.scenes(search='900') == catalogue.scenes(performer='900') == ['1','2']
    assert catalogue.scenes(scene='2') == ['2']
    for filters in ({}, {'search': '900'}, {'performer': '901'}, {'scene': '2'}):
        assert sorted(catalogue.scene_performers(**filters)['2']) == ['900', '901']
    assert catalogue.scene_performers()['1'] == ['900']  # Three face/body pairs, one portrait.
    assert {p[0] for p in catalogue.portraits(scene='2')[0]} == {'900','901'}
    assert [s[0] for s in catalogue.samples('900', scene='2')[0]] == ['another-face']
    with FaceDatabase(config.database) as state:
        state.connection.execute("UPDATE scans SET status='partial' WHERE scene='2'")
        state.connection.execute("UPDATE body_members SET status='withheld' WHERE person=?", (people[2],))
        state.connection.commit()
    assert catalogue.scenes() == catalogue.scenes(performer='900') == ['1']
    assert catalogue.scenes(search='901') == []


def add_second_scene_samples(config, face, person):
    ids = [f'extra-{i}' for i in range(PAGE + 1)]
    with FaceDatabase(config.database) as state, state.connection as db:
        db.execute("UPDATE scans SET total=?,cursor=? WHERE scene='2'", (len(ids), len(ids)))
        db.executemany("""INSERT INTO observations SELECT ?,s.id,?,?,o.source,o.rect,o.geometry,
                          o.quality,o.rejected,o.dimensions,o.embedding,o.crop FROM observations o,scans s
                          WHERE o.id=? AND s.scene='2'""",
                       [(oid, cue, float(cue), face) for cue, oid in enumerate(ids)])
        db.executemany('INSERT INTO members VALUES (?,?)', [(oid, person) for oid in ids])
    return ids


def test_plan_label_locates_the_actual_physical_tile_and_page(tmp_path):
    config, faces, bodies, people = linked_fixture(tmp_path)
    extra = add_second_scene_samples(config, faces[0], people[0])
    catalogue = Catalogue(config)
    before = config.database.read_bytes()
    assert catalogue.locate_sample(bodies[0][1], grouped=True) == ('900', '1', faces[1], 0)
    assert catalogue.locate_sample(bodies[1][1], grouped=False) == ('901', '2', bodies[1][1], 0)
    assert catalogue.locate_sample(extra[PAGE-1], grouped=False) == ('900', '2', extra[PAGE-1], PAGE)
    assert catalogue.locate_sample(extra[PAGE-1], grouped=True) == ('900', '2', extra[PAGE-1], 0)
    assert catalogue.locate_sample(extra[-1], grouped=True) == ('900', '2', extra[-1], PAGE)
    assert config.database.read_bytes() == before

    with FaceDatabase(config.database) as state, state.connection as db:
        db.execute('UPDATE body_members SET person=? WHERE observation=?', (people[2], bodies[0][1]))
        db.execute("UPDATE body_members SET status='withheld' WHERE observation=?", (bodies[2][1],))
        db.execute("UPDATE scans SET policy_sha='old' WHERE scene='2'")
    assert catalogue.locate_sample(bodies[0][1], grouped=True) == ('902', '1', bodies[0][1], 0)
    for oid in ('missing', bodies[2][1], extra[-1]):
        with pytest.raises(ValueError, match='current performer'):
            catalogue.locate_sample(oid, grouped=True)


def test_excluded_scenes_belong_to_groups_across_edits_and_drafts(tmp_path):
    context = dict(scope='scope', database='faces.db', yaml='')
    plan = Plan()
    plan.add_members(['900', '901'])
    plan.exclude_scene('901', ' 002 ')
    plan.exclude_scene('900', '2')
    plan.exclude_scene('901', '3')
    plan.exclude_scene('902', '2')
    path = tmp_path / 'draft.json'
    plan.save(path, context)
    assert Plan.read(path, context) == plan
    legacy = json.loads(path.read_text())
    del legacy['groups'][0]['excluded_scenes']
    path.write_text(json.dumps(legacy))
    assert Plan.read(path, context).groups[0].excluded_scenes == []
    legacy['groups'][0]['excluded_scenes'] = ['1-4']
    path.write_text(json.dumps(legacy))
    with pytest.raises(ValueError, match='scene ID'):
        Plan.read(path, context)

    original, destination = plan.groups
    plan.add_members(['900'], destination, move=True)
    parsed = parser().parse_args(plan.arguments(context))
    assert parsed.performer_set == [['901'], ['902', '900']]
    assert parsed.exclude_performer_scene == [('901', '2'), ('901', '3'), ('902', '2')]
    with pytest.raises(ValueError, match='last member'):
        plan.add_members(['901'], destination, move=True)
    assert original.members == ['901']
    with pytest.raises(ValueError, match='scene ID'):
        plan.exclude_scene('903', '0')
    plan.add_split('903', [])
    with pytest.raises(ValueError, match='split goal'):
        plan.exclude_scene('903', '3')
    assert plan.groups == [original, destination]


def test_copy_validates_remaining_positive_evidence_and_scene_labels(tmp_path):
    config, faces, _, _ = linked_fixture(tmp_path)
    catalogue = Catalogue(config)
    plan = Plan(groups=[Group(['900', '901']), Group(['902'])])
    plan.exclude_scene('901', '1')
    # Historical memberships in scene 1 can be corrected; scene 2 still identifies the group.
    catalogue.validate(plan)
    plan.label(plan.groups[1], 'include', [faces[0]])
    catalogue.validate(plan)  # Other groups can still include samples from scene 1.
    plan.label(plan.groups[0], 'include', [faces[1]])
    with pytest.raises(ValueError, match='Contradictory'):
        catalogue.validate(plan)
    plan.groups[0].include.clear()
    plan.exclude_scene('900', '2')
    with pytest.raises(ValueError, match='without positive evidence'):
        catalogue.validate(plan)
    plan.groups[0].excluded_scenes.remove('2')
    plan.exclude_scene('900', '999')
    with pytest.raises(ValueError, match='scenes are missing'):
        catalogue.validate(plan)
    plan.groups[0].excluded_scenes.remove('999')
    with FaceDatabase(config.database) as state:
        state.connection.execute("UPDATE scans SET status='partial' WHERE scene='1'")
        state.connection.commit()
    with pytest.raises(ValueError):
        catalogue.validate(plan)
