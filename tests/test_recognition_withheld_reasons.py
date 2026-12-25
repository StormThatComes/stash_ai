"""Withheld reason groups partition current observations before pagination."""
import json

import pytest

from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.scene_inspection import SceneReader, UnassignedReader
from tests.test_recognition_identity_inspector import scene_fixture, add_grouped_unassigned


def reason_fixture(tmp_path):
    config, _ = scene_fixture(tmp_path)
    add_grouped_unassigned(config)
    with FaceDatabase(config.database) as state:
        db = state.connection
        db.execute("UPDATE body_members SET proof=? WHERE observation IN ('withheld-body','withheld-1')",
                   (json.dumps(dict(reason='body_anchor_keypoint_rules')),))
        db.execute("UPDATE body_members SET proof=? WHERE observation='withheld-2'",
                   (json.dumps(dict(reason='unconfirmed_contact_face')),))
        source = dict(db.execute("SELECT * FROM body_observations WHERE id='withheld-body'").fetchone())
        member = dict(db.execute("SELECT * FROM body_members WHERE observation='withheld-body'").fetchone())
        for index, proof in enumerate(('{}', '{"reason":null}', '{"reason":12}', '{"reason":[]}')):
            address = 'unknown-'+str(index)
            row = dict(source, id=address, cue=index+4)
            db.execute('INSERT INTO body_observations VALUES ('+','.join('?' for _ in row)+')', tuple(row.values()))
            row = dict(member, observation=address, proof=proof)
            db.execute('INSERT INTO body_members VALUES ('+','.join('?' for _ in row)+')', tuple(row.values()))
        db.commit()
    return config


def test_reason_counts_pages_and_keyset_cursors_match_without_loading_pixels(tmp_path, monkeypatch):
    from stash_ai.recognition import scene_inspection, identity_inspection
    config = reason_fixture(tmp_path)
    before = config.database.read_bytes()
    monkeypatch.setattr(scene_inspection, 'PAGE_SIZE', 2)
    monkeypatch.setattr(identity_inspection, 'cold_crop', lambda *_: pytest.fail('Grouping loaded pixels'))
    catalogue = SceneReader(config, '2').catalogue()
    group = next(g for g in catalogue['unassigned_groups'] if (g['kind'],g['state']) == ('body','withheld'))
    assert group['count'] == 7
    assert {r['reason']:r['count'] for r in group['reasons']} == {
        'body_anchor_keypoint_rules':2, 'unconfirmed_contact_face':1, 'unknown_reason':4}
    reader = UnassignedReader(config, catalogue['scan'])
    ids = []
    for reason in group['reasons']:
        after = None
        selected = []
        while True:
            rows, more = reader.page(kind='body', state='withheld', reason=reason['reason'], after=after)
            assert all(row['reason'] == reason['reason'] and row['state'] == 'withheld' for row in rows)
            selected.extend(row['id'] for row in rows)
            if not more:
                break
            after = rows[-1]
        assert len(selected) == reason['count']
        ids.extend(selected)
    assert len(set(ids)) == 7
    assert not {'rejected-withheld', 'provisional-body', 'accepted-body'} & set(ids)
    assert reader.page(kind='body', state='withheld', reason="' OR 1=1 --") == ([], False)
    assert reader.page(kind='body', state='withheld', reason='unconfirmed_contact_face', observation='withheld-body') == ([], False)
    assert reader.page(kind='body', state='withheld', reason='unknown_reason', offset=4) == ([], False)
    assert config.database.read_bytes() == before


def test_face_reasons_use_latest_current_policy_in_same_scan_and_refresh(tmp_path):
    from stash_ai.recognition.clustering import matching_policy
    config, _ = scene_fixture(tmp_path)
    source = SceneReader(config, '2')
    initial = source.catalogue()
    assert not any(g['kind']=='face' and g['state']=='withheld' for g in initial['unassigned_groups'])
    scan = initial['scan']['id']
    with FaceDatabase(config.database) as state:
        db = state.connection
        other = db.execute("SELECT id FROM scans WHERE scene='10'").fetchone()[0]
        for identifier, at, policy, reason in (
                ('current-old', scan, matching_policy(config), 'old_reason'),
                ('current-new', scan, matching_policy(config), 'insufficient_match_or_cohesion'),
                ('later-historical', scan, 'other-policy', 'historical_reason'),
                ('other-scan', other, matching_policy(config), 'wrong_scan_reason')):
            db.execute('INSERT INTO candidates VALUES (?,?,?,?,?,?)',
                (identifier, at, policy, None, 'withheld', json.dumps(dict(observation='unmatched-face', reason=reason))))
        db.commit()
    catalogue = source.catalogue()
    group = next(g for g in catalogue['unassigned_groups'] if (g['kind'],g['state']) == ('face','withheld'))
    assert group['count'] == 1
    assert group['reasons'] == [dict(reason='insufficient_match_or_cohesion', count=1)]
    reader = UnassignedReader(config, catalogue['scan'])
    rows, more = reader.page(kind='face', state='withheld', reason='insufficient_match_or_cohesion')
    assert not more and [r['id'] for r in rows] == ['unmatched-face']
    with FaceDatabase(config.database) as state:
        state.connection.execute("UPDATE candidates SET payload=? WHERE id='current-new'",
            (json.dumps(dict(observation='unmatched-face', reason='ambiguous_candidate_group')),))
        state.connection.commit()
    assert reader.page(kind='face', state='withheld', reason='insufficient_match_or_cohesion') == ([], False)
    group = next(g for g in source.catalogue()['unassigned_groups'] if (g['kind'],g['state']) == ('face','withheld'))
    assert group['reasons'] == [dict(reason='ambiguous_candidate_group', count=1)]


def test_reason_branch_worker_filters_and_history_keys_are_independent(tmp_path, monkeypatch):
    from collections import deque
    from types import SimpleNamespace
    from stash_ai.recognition.scene_window import SceneInspector
    from stash_ai.recognition.identity_window import Inspector
    config = reason_fixture(tmp_path)
    reader = UnassignedReader(config, SceneReader(config, '2').catalogue()['scan'])
    ui = object.__new__(SceneInspector)
    output = []
    ui.tree_worker = SimpleNamespace(future=None, poll=lambda: None,
        request=lambda task, *_: output.append(task()))
    ui.branches = {reason:dict(reader=reader, unassigned=True, kind='body', state='withheld',
        reason=reason, level='observations', after=None) for reason in
        ('body_anchor_keypoint_rules', 'unconfirmed_contact_face')}
    ui.queue = deque(ui.branches)
    monkeypatch.setattr(Inspector, 'poll', lambda _: None)
    assert len({ui.branch_key(b) for b in ui.branches.values()}) == 2
    ui.poll()
    ui.poll()
    assert [[r['id'] for r in rows] for rows, _ in output] == [['withheld-body', 'withheld-1'], ['withheld-2']]


def across_scenes_fixture(tmp_path):
    from stash_ai.recognition.clustering import matching_policy

    config = reason_fixture(tmp_path)
    with FaceDatabase(config.database) as state:
        db = state.connection
        scan = db.execute("SELECT id FROM scans WHERE scene='10'").fetchone()[0]
        db.execute("UPDATE observations SET rejected=NULL WHERE id='outside-rejected'")
        db.execute('INSERT INTO candidates VALUES (?,?,?,?,?,?)',
                   ('face-withheld', scan, matching_policy(config), None, 'withheld',
                    json.dumps(dict(observation='outside-rejected', reason='insufficient_match_or_cohesion'))))
        db.commit()
    return config


def test_unassigned_across_scenes_matches_scene_tree_before_paging(tmp_path, monkeypatch):
    from stash_ai.recognition import identity_inspection, unassigned_inspection
    from stash_ai.recognition.unassigned_inspection import ScopeUnassignedReader

    config = across_scenes_fixture(tmp_path)
    before = config.database.read_bytes()
    reader = ScopeUnassignedReader(config)
    with monkeypatch.context() as context:
        context.setattr(unassigned_inspection, 'PAGE_SIZE', 2)
        context.setattr(identity_inspection, 'cold_crop', lambda *_: pytest.fail('List loaded pixels'))
        scope, groups = reader.groups()
        assert scope == 'scope'
        assert {(g['kind'], g['state']): g['count'] for g in groups} == {
            ('face', 'blurred'): 3, ('face', 'unassigned'): 1, ('face', 'withheld'): 1,
            ('body', 'person_blurred'): 2, ('body', 'provisional'): 1, ('body', 'unassigned'): 1,
            ('body', 'withheld'): 7}
        assert {(g['kind'], g['state'], r['reason']): r['count'] for g in groups for r in g.get('reasons', ())} == {
            ('face', 'withheld', 'insufficient_match_or_cohesion'): 1, ('body', 'withheld', 'unknown_reason'): 4,
            ('body', 'withheld', 'body_anchor_keypoint_rules'): 2, ('body', 'withheld', 'unconfirmed_contact_face'): 1,
            ('body', 'provisional', 'body_scene_core'): 1}
        expected = []
        for scene in ('2', '10'):
            scan = SceneReader(config, scene).catalogue()['scan']
            expected.extend(UnassignedReader(config, scan).page()[0])
        filters = [{}, dict(state='withheld'), dict(kind='face'), dict(kind='body', state='person_blurred'),
                   dict(kind='body', state='withheld', reason='unknown_reason'),
                   dict(kind='body', state='provisional', reason='body_scene_core')]
        for selected in filters:
            ids = [r['id'] for r in expected if all(r[key] == value for key, value in selected.items())]
            for offset in range(0, len(ids) + 1, 2):
                page, more = reader.page(offset=offset, **selected)
                assert [r['id'] for r in page] == ids[offset:offset + 2]
                assert more == (offset + 2 < len(ids))
        assert {'accepted-body', 'internal-face'}.isdisjoint(r['id'] for r in expected)
        assert reader.page(kind='body', reason="missing' OR 1=1 --") == ([], False)
        assert reader.page(kind='body', state='provisional', reason='unknown_reason') == ([], False)
        faces, more = reader.page(kind='face', state='withheld')
        assert not more and [r['scene'] for r in faces] == ['10']
    face = faces[0]
    owner = reader.owner(face)
    detail = owner.detail('face', face['id'])
    assert detail['scene'] == '10' and detail['image'][0].size == (37, 43)
    assert detail['recorded_decisions'][0]['recorded']['reason'] == 'insufficient_match_or_cohesion'
    body, = reader.page(kind='body', state='provisional')[0]
    detail = reader.owner(body).detail('body', body['id'], pixels=False)
    assert detail['recorded_decisions'][0]['status'] == 'provisional'
    assert config.database.read_bytes() == before
    with FaceDatabase(config.database) as state:
        state.connection.execute("DELETE FROM candidates WHERE id='face-withheld'")
        state.connection.commit()
    assert reader.page(kind='face', state='withheld') == ([], False)
    assert {r['id'] for r in reader.page(kind='face', state='unassigned')[0]} == {'outside-rejected', 'unmatched-face'}
    assert not any((g['kind'], g['state']) == ('face', 'withheld') for g in reader.groups()[1])
    with pytest.raises(ValueError, match='state changed from withheld to unassigned'):
        owner.detail('face', face['id'])


def test_unassigned_scope_current_head_and_body_contract(tmp_path):
    from stash_ai.recognition.scan_heads import activate
    from stash_ai.recognition.unassigned_inspection import ScopeUnassignedReader

    config = across_scenes_fixture(tmp_path)
    with FaceDatabase(config.database) as state:
        db = state.connection
        original = dict(db.execute("SELECT * FROM scans WHERE scene='2'").fetchone())
        for scan in (dict(original, id='new-head', policy_sha='different-yaml'),
                     dict(original, id='other-scope', scope='other'),
                     dict(original, id='other-model', namespace='other-model')):
            db.execute('INSERT INTO scans VALUES (' + ','.join('?' for _ in scan) + ')', tuple(scan.values()))
        body = dict(db.execute("SELECT * FROM body_observations WHERE id='withheld-body'").fetchone())
        member = dict(db.execute("SELECT * FROM body_members WHERE observation='withheld-body'").fetchone())
        for scan_id in ('other-scope', 'other-model'):
            copy = dict(body, id=scan_id + '-body', scan=scan_id)
            db.execute('INSERT INTO body_observations VALUES (' + ','.join('?' for _ in copy) + ')', tuple(copy.values()))
            copy = dict(member, observation=copy['id'])
            db.execute('INSERT INTO body_members VALUES (' + ','.join('?' for _ in copy) + ')', tuple(copy.values()))
        db.execute("UPDATE body_observations SET contract='old-contract' WHERE id='withheld-body'")
        db.commit()
    with pytest.raises(ValueError, match='--scope'):
        ScopeUnassignedReader(config).groups()
    other = ScopeUnassignedReader(config, 'other')
    assert other.groups() == ('other', [dict(kind='body', state='withheld', count=1,
        reasons=[dict(reason='body_anchor_keypoint_rules', count=1)])])
    assert [r['id'] for r in other.page()[0]] == ['other-scope-body']
    reader = ScopeUnassignedReader(config, 'scope')
    assert [r['id'] for r in reader.page()[0]] == ['outside-rejected']
    with FaceDatabase(config.database) as state:
        activate(state.connection, original)
        state.connection.commit()
    rows, _ = reader.page(kind='body')
    assert len(rows) == 10 and all(r['scan'] == original['id'] for r in rows)
    assert {'withheld-body', 'accepted-body'}.isdisjoint(r['id'] for r in rows)


def test_face_only_database_can_open_unassigned_view(tmp_path):
    import sqlite3
    from contextlib import closing
    from stash_ai.recognition.unassigned_inspection import ScopeUnassignedReader
    from tests.test_recognition_identity_report import seed

    config, _, _ = seed(tmp_path, version=5)
    reader = ScopeUnassignedReader(config)
    assert reader.groups() == ('scope', [])
    assert reader.page() == reader.page(kind='body') == ([], False)
    with closing(sqlite3.connect(config.database)) as db:
        db.execute('DELETE FROM members')
        db.execute("UPDATE candidates SET person=NULL,status='withheld'")
        db.execute('DELETE FROM candidates WHERE rowid=(SELECT MIN(rowid) FROM candidates)')
        db.commit()
    faces, more = reader.page()
    assert not more and len(faces) == 5 and {r['kind'] for r in faces} == {'face'}
    assert sorted(r['state'] for r in faces) == ['unassigned'] + ['withheld'] * 4
    assert reader.page(kind='body') == ([], False)

