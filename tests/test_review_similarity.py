import json
from zipfile import ZipFile

import numpy as np
import pytest

from tests.test_extended_review import Catalogue, example, export, Plan
from tests.test_recognition_goal_builder import masked_fixture
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.paired_vtt import save


def test_packed_cosines_and_owner_impact(tmp_path):
    cfg, plan = example(tmp_path)
    output = tmp_path/'scores.zip'
    export(cfg,Catalogue(cfg).context, plan,output,mode='extended',vtt=False)
    with ZipFile(output) as z:
        m = json.loads(z.read('similarity/index.json'))['matrices']['face']
        assert m['count'] == 12
        packed = np.frombuffer(z.read(m['file']),'<f4')
        assert len(packed)==66 and packed[2]==pytest.approx(.8)
        rank = json.loads(next(z.open(m['ranking'])))['ranking']
        assert len(rank)==4 and rank[0]['support']==2
        assert rank[1]['without_weakest']==pytest.approx(.8)
        assert not any('vector' in name for name in z.namelist())


def test_alternate_uses_correct_primary_and_never_appears_as_an_anchor(tmp_path):
    cfg, _, bodies, _ = masked_fixture(tmp_path)
    plan = Plan()
    plan.add_members(['900','901'])
    with FaceDatabase(cfg.database) as state, state.connection as db:
        for i, oid in enumerate(bodies[0][:2]):
            primary = db.execute('SELECT embedding FROM body_observations WHERE id=?',(oid,)).fetchone()[0]
            save(db,oid,primary if not i else b'stale',primary)
            db.execute("""UPDATE body_observations SET quality=json_set(quality,
                '$.quality.foreground_probe',json('{"alternate":"unshared_interior"}')) WHERE id=?""",(oid,))
    output = tmp_path/'alt.zip'
    export(cfg,Catalogue(cfg).context,plan,output,mode='extended')
    with ZipFile(output) as z:
        matrix = json.loads(z.read('similarity/index.json'))['matrices']['body']
        assert matrix['missing']['stale_alternate']==1
        assert [x['anchor'] for x in matrix['rows'] if x['domain']=='exclusive']==[False]
