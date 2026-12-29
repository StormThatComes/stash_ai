"""One physical exposure cannot create a two-observation face identity."""
import json

import pytest

from tests.test_provisional_face_pixels import config_for_pixels, FaceDatabase, rebuild_selected, A, scan


def local(db, cfg):
    sid, _ = scan(db, cfg, '1', [A,A], count=2)
    for cue in [0,1]:
        fields = dict(complete=True, alignment_valid=True, landmark_box_valid=True,
                      landmarks_inside=True, evidence_pixel_sha256=str(cue+1)*64)
        db.connection.execute("UPDATE observations SET quality=json_patch(quality,?) WHERE scan=? AND cue=?",
                              (json.dumps(fields), sid, cue))
    db.connection.commit()
    return sid


def distinct(db,sid):
    m = json.loads(db.connection.execute('SELECT manifest FROM scans WHERE id=?',(sid,)).fetchone()[0])
    m['cues'][1][3] = [160,0,160,160]
    db.connection.execute('UPDATE scans SET manifest=? WHERE id=?',(json.dumps(m),sid))
    db.connection.commit()


@pytest.mark.parametrize('anchor',[True,False])
@pytest.mark.parametrize('separate',[True,False])
def test_local_source_support_is_not_the_number_of_recrops(tmp_path,anchor,separate):
    cfg = config_for_pixels(tmp_path)
    cfg.data['clustering']['anchor_view_matching']=anchor
    with FaceDatabase(cfg.database) as db:
        sid = local(db,cfg)
        if separate:
            distinct(db,sid)
        selected = [dict(scene='1',scan=sid)]
        for _ in range(2):
            rebuild_selected(db,selected,cfg)
            assert db.connection.execute('SELECT count(*) FROM members').fetchone()[0]==(2 if separate else 0)


def test_local_scene_key_covers_input_tiles(tmp_path,monkeypatch):
    from stash_ai.recognition import derived_cache, scene_artifacts
    cfg = config_for_pixels(tmp_path)
    cfg.data['clustering']['anchor_view_matching']=True
    with FaceDatabase(cfg.database) as db:
        sid = local(db,cfg)
        monkeypatch.setattr(derived_cache,'current',lambda: object())
        def key():
            return scene_artifacts.face_keys(db.connection,[dict(scene='1',scan=sid)],cfg)[sid]
        initial=key()
        distinct(db,sid)
        assert key()!=initial


def test_co_present_owners_can_each_vote_once_at_different_timestamps(tmp_path):
    from stash_ai.recognition.face_tiles import FaceTiles
    cfg = config_for_pixels(tmp_path)
    with FaceDatabase(cfg.database) as db:
        sid = local(db,cfg)
        first,second = db.connection.execute(
            'SELECT * FROM observations WHERE scan=? ORDER BY cue',(sid,)).fetchall()
        tiles = FaceTiles(db.connection)
        assert tiles.first(first, owner='one')
        assert tiles.first(second, owner='two')
        assert not tiles.first(second, owner='one')
        assert not tiles.first(first, owner='two')
