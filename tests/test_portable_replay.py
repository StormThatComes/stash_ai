from pathlib import Path
import json
from zipfile import ZipFile

import pytest

from benchmarks.replay_fragmentation import run
from stash_ai.recognition.portable_replay import sandbox
from stash_ai.recognition.database import FaceDatabase
from tests.test_extended_review import Catalogue, example, export, Plan
from tests.test_recognition_goal_builder import masked_fixture


def test_offline_cold_rebuild_has_no_source_images(tmp_path):
    cfg, plan = example(tmp_path)
    output=tmp_path/'replay.zip'
    with FaceDatabase(cfg.database) as state, state.connection as db:
        db.execute("""UPDATE observations SET quality=json_set(quality,
            '$.evidence_thumbnail',?, '$.private_path','secret-test')""",('12'*3072,))
    before=cfg.database.read_bytes()
    export(cfg,Catalogue(cfg).context, plan,output,mode='replay')
    with ZipFile(output) as z:
        content=z.read('replay/measurements.jsonl')
        for bad in (b'evidence_thumbnail',b'private-crop',b'secret',str(tmp_path).encode(),b'http:',b'121212121212121212'):
            assert bad not in content
    with sandbox(output) as (state,selected,tokens,c):
        assert len(selected)==4 and len(tokens)==12
        assert state.connection.execute('SELECT COUNT(crop) FROM observations').fetchone()[0]==0
        assert c.database.exists() and c.database!=cfg.database
    assert not c.database.exists()
    result=run(output)
    assert len(result['assignments'])==12 and all(result['assignments'].values())
    assert cfg.database.read_bytes()==before


def test_private_body_seed_restores_links_pairs_and_masks(tmp_path):
    from stash_ai.recognition.paired_vtt import save
    cfg, faces, bodies, _ = masked_fixture(tmp_path)
    with FaceDatabase(cfg.database) as state, state.connection as db:
        oid=bodies[0][0]
        vector=db.execute('SELECT embedding FROM body_observations WHERE id=?',(oid,)).fetchone()[0]
        save(db,oid,vector,vector)
    plan=Plan()
    plan.add_members(['900','901'])
    path=tmp_path/'private.zip'
    export(cfg,Catalogue(cfg).context,plan,path,mode='replay')
    with sandbox(path) as (state,selected,tokens,c):
        db=state.connection
        assert db.execute('SELECT COUNT(*) FROM body_quality_masks').fetchone()[0]==3
        assert db.execute('SELECT COUNT(crop) FROM body_observations').fetchone()[0]==0
        assert db.execute('SELECT alternate FROM body_input_pairs').fetchone()[0]==vector
        assert db.execute('SELECT COUNT(face) FROM body_observations').fetchone()[0]==len(faces)
    assert run(path)['scenes']==2


def test_standard_cannot_be_imported_or_write_an_existing_file(tmp_path):
    cfg,plan=example(tmp_path)
    output=tmp_path/'standard.zip'
    export(cfg,Catalogue(cfg).context,plan,output)
    with pytest.raises(ValueError,match='private Replay'):
        run(output)
    with pytest.raises(FileExistsError):
        export(cfg,Catalogue(cfg).context,plan,output,mode='replay')


def test_v2_split_vitpose_batch_and_config_isolation(tmp_path):
    from stash_ai.recognition.config import defaults
    from stash_ai.recognition.portable_replay import settings
    data=defaults()
    data['sapiensid']['pose']['vitpose_batch_size']=4
    data['storage']['database']='/private-original.db'
    data['execution']['rebuild_scratch_directory']='/outside'
    c=settings(data,tmp_path)
    assert c.data['sapiensid']['pose']['vitpose_batch_size']==4
    assert c.database.parent==tmp_path
    assert c.data['execution']['rebuild_scratch_directory']==str(tmp_path)
