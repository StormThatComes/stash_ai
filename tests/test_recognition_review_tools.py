import json
from types import SimpleNamespace
import pytest

from stash_ai.recognition import detection_comparison as compare
from stash_ai.recognition.goal_builder_plan import Plan, command_parser
from stash_ai.recognition.query_support import eligible
from tests.test_recognition_query_support import configured, row


def test_independent_support_is_explained(tmp_path):
    rows = [row(i, 0, seconds=1, prototype='view') for i in (1, 2)]
    diagnostics = {}
    assert not eligible(rows, configured(tmp_path), key=lambda r:r['person'],
                        prototype=lambda r:r['prototype'], diagnostics=diagnostics)
    assert diagnostics['1']['independent_support'] == 1
    assert diagnostics['1']['minimum_query_support'] == 2
    assert diagnostics['1']['duplicate_examples'][0]['same_time']
    assert not diagnostics['1']['duplicate_examples'][0]['same_pixels']


def test_draft_settings_round_trip(tmp_path):
    context = dict(scope='scope', database='face.db', yaml='face.yml')
    plan = Plan(options={'physical-pair':'f1:b1 f2:b2', 'goal-policy':'identity-physical',
                         'solver-validation':'validation.json','max-outside-split-pairs':'0',
                         'include-performer-track':'1:b1 2:b2'})
    plan.add_members(['1', '2'])
    plan.save(tmp_path/'draft.json', context)
    loaded = Plan.read(tmp_path/'draft.json', context)
    args = command_parser().parse_args(loaded.arguments(context))
    assert args.include_performer_track == [('1','b1'), ('2','b2')]
    assert args.physical_pair == ['f1:b1', 'f2:b2'] and args.max_outside_split_pairs == 0


def test_face_swap_and_missing_pose():
    boxes = [[0,0,10,10], [10,0,20,10]]
    pairs = [dict(face=b, body=b) for b in boxes]
    record = dict(faces=[dict(box=[0,0,10,10],person_index=1),dict(box=[10,0,10,10],person_index=None)])
    rows = compare.evaluate(record, [dict(bounds=b) for b in boxes], pairs)
    assert [r['outcome'] for r in rows] == ['swapped', 'unresolved']


def test_labelled_cues_export_without_writes(tmp_path, monkeypatch):
    from tests.test_recognition_detection_sweep import setup, FACE, PERSON, ConfiguredDetector
    case = setup(tmp_path, monkeypatch)
    case.services.assets = lambda *a, **k: {}
    x,y,w,h = FACE.box
    path = tmp_path/'labels.json'
    path.write_text(json.dumps([dict(scene='1',cue=1,pairs=[dict(face=[x,y,x+w,y+h],body=PERSON['bounds'])])]))
    args = SimpleNamespace(labelled_cues=path, comparison_dir=case.destination, scene_id=None,
                           compare_config=case.cfg.source_path, device='cpu')
    assert compare.execute(args,case.cfg,services=case.services,factory=lambda cfg, paths: ConfiguredDetector(cfg)) == 0
    data = json.loads((case.destination/'comparison.json').read_text())
    assert data['counts']['correct_to_correct'] == 1 and not case.stash.writes
    assert (case.destination/data['cues'][0]['panel']).exists()


def test_scene_and_quality_filter(tmp_path):
    from tests.test_recognition_withheld_reasons import reason_fixture
    from stash_ai.recognition.unassigned_inspection import ScopeUnassignedReader
    from stash_ai.recognition.database import FaceDatabase
    from stash_ai.recognition.config import plain
    from dataclasses import replace
    from tests.test_recognition_kim_blur import record
    from stash_ai.recognition.scanning import scan_identity
    from stash_ai.recognition.models import namespace
    cfg = reason_fixture(tmp_path)
    cfg = replace(cfg, data=plain(cfg.data))
    cfg.data['detection'].update(max_kim_motion=.35, max_kim_defocus=.1)
    with FaceDatabase(cfg.database) as state, state.connection as db:
        db.execute('UPDATE scans SET policy_sha=?', (scan_identity(cfg,namespace(cfg)),))
        db.execute("UPDATE observations SET quality=? WHERE id='unmatched-face'",
                   (json.dumps(dict(kim_blur=record(), sharpness=70)),))
    reader = ScopeUnassignedReader(cfg, scene='2', minimum=69, metric='motion', max_gap=.03)
    assert reader.groups()[1]
    matches, more = reader.page()
    assert len(matches) == 1 and not more and matches[0]['gap'] == pytest.approx(.025)
    assert matches[0]['other_kim_failure'] == (record()['defocus'] > .1)
    missing = ScopeUnassignedReader(cfg, scene='2', metric='missing')
    assert all(r['id'] != 'unmatched-face' for r in missing.page()[0])
