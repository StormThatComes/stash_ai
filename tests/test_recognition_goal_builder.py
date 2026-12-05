import json
import shlex
from io import BytesIO

from PIL import Image
import pytest

from stash_ai.recognition.cli import parser
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.goal_builder_catalogue import Catalogue, PAGE
from stash_ai.recognition.goal_builder_plan import Group, Plan, command, command_parser
from tests.test_recognition_observation_exclusions import linked_fixture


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


def test_catalogue_pages_scopes_physical_samples_and_stale_goals(tmp_path):
    config, faces, bodies, people = linked_fixture(tmp_path)
    image = BytesIO()
    Image.new('RGB', (160, 30), 'red').save(image, 'PNG')
    with FaceDatabase(config.database) as state:
        db = state.connection
        ns, = db.execute('SELECT namespace FROM people LIMIT 1').fetchone()
        db.executemany('INSERT INTO people VALUES (?,?,?,?,?,?)',
                       [(f'p{i}', 'scope', ns, 10, str(i+1000), f't{i}') for i in range(PAGE+1)])
        db.execute('INSERT INTO portraits VALUES (?,?,?,?,?,?,?,?)',
                   ('portrait', 'scope', people[0], '1', '{}', image.getvalue(), '', 'published'))
        db.execute('UPDATE body_observations SET crop=? WHERE id=?', (image.getvalue(), bodies[0][1]))
        db.execute('UPDATE observations SET crop=? WHERE id=?', (image.getvalue(), faces[0]))
        db.commit()
    before = config.database.read_bytes()
    catalogue = Catalogue(config)
    page, more = catalogue.portraits()
    assert len(page) == PAGE and more
    rest, more = catalogue.portraits(offset=PAGE)
    assert not more and not {p[0] for p in page}.intersection(p[0] for p in rest)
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
