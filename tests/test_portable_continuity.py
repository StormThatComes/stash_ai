import json
from types import SimpleNamespace
import sqlite3

import numpy as np
import pytest

from stash_ai.recognition import portable_continuity as maps
from stash_ai.recognition.body_identity import defaults
from stash_ai.recognition.body_tracklets import paths
from stash_ai.recognition.perspective_shots import boundaries


def point(cue, **changes):
    q = dict(source_cue=cue, source_gap=False, transition_verified=cue>0, view_shot=0,
             pixel_digest=str(cue), detected_people=1)
    q.update(changes)
    return dict(id=str(cue), scan='s', cue=cue, seconds=cue, face_person=None,
                quality=json.dumps({'quality':q}), geometry='{"bounds":[0,0,50,100]}',
                _vector=np.array([1.,0.]))


@pytest.mark.parametrize('cue,changes,linked', [
    (1, {}, True), (2, {}, False), (1, dict(source_gap=True), False),
    (1, dict(view_shot=1), False), (1, dict(source_cue=2), False),
    (1, dict(transition_verified=False), False), (1, dict(transition_verified='1'), False),
    (1, dict(source_cue=None), False)])
def test_pixel_free_adjacency_requires_a_recorded_transition(cue, changes, linked):
    rows = [point(0), point(cue, **changes)]
    by_cue = {r['cue']:[r] for r in rows}
    geometry = {r['id']:(json.loads(r['quality'])['quality'], None, None) for r in rows}
    shots, kinds = boundaries(by_cue, geometry)
    assert (kinds[cue]=='continuous') is linked
    assert bool(list(paths(rows, defaults(), SimpleNamespace(face_similarity=np.dot)))) is linked


def test_restore_recorded_map_includes_empty_cues_and_fails_closed_on_legacy_disagreement():
    with sqlite3.connect(':memory:') as db:
        db.execute('CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT)')
        votes = {}
        for cue in [1,3,4,5]:
            maps.record(votes, cue, dict(transition_verified=True))
        maps.record(votes, 3, dict(transition_verified=False))
        maps.record(votes, 4, dict(transition_verified=True,source_gap=True))
        maps.restore(db,'old',dict(total=6),votes)
        assert db.execute('SELECT value FROM metadata').fetchone()[0]=='010001'
        header = dict(total=6,continuity='011001')
        maps.restore(db,'new',header,{})
        copy = dict(total=6)
        maps.export(db,'new',copy)
        assert copy == header
        for bad in ['111111','0100000','x','01ab10',None]:
            with pytest.raises(ValueError,match='continuity'):
                maps.restore(db,'invalid',dict(total=6,continuity=bad),{})


def test_export_never_transfers_rgb_even_with_complete_motion_history(tmp_path):
    from zipfile import ZipFile
    from tests.test_extended_review import Catalogue, example, export
    from stash_ai.recognition.portable_replay import FaceDatabase, sandbox
    cfg, plan = example(tmp_path)
    with FaceDatabase(cfg.database) as state, state.connection as db:
        db.execute("UPDATE observations SET quality=json_set(quality,'$.frame_signature',?)",('bb'*48,))
        expected = []
        for scan,total in db.execute('SELECT id,total FROM scans'):
            expected.append('0'+'1'*(total-1))
            db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)',('cue-continuity:'+scan,expected[-1]))
    path = tmp_path/'motion.zip'
    export(cfg,Catalogue(cfg).context,plan,path,mode='replay')
    with ZipFile(path) as z:
        assert b'frame_signature' not in z.read('replay/measurements.jsonl')
    with sandbox(path) as (state,_,_,_):
        rows = state.connection.execute("SELECT value FROM metadata WHERE key LIKE 'cue-continuity:%'")
        assert sorted(row[0] for row in rows) == sorted(expected)
