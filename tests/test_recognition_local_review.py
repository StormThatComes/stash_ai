from types import SimpleNamespace
import json
import numpy as np
from PIL import Image

from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.body_observations import contract
from stash_ai.recognition.goal_builder_catalogue import Catalogue
from stash_ai.recognition.local_group_review import local_groups,zero_scenes
from stash_ai.recognition.scene_inspection import SceneReader,support_text
from stash_ai.recognition.unassigned_inspection import ScopeUnassignedReader
from stash_ai.recognition.quality import portrait_bytes
from stash_ai.recognition.timeline_review import annotate
from tests.test_recognition_identity_inspector import scene_fixture


def test_local_group_export_separation_and_provisional_reasons(tmp_path):
    config,person=scene_fixture(tmp_path)
    with FaceDatabase(config.database) as state, state.connection as db:
        db.execute("UPDATE body_members SET proof=? WHERE status='provisional'",
                   (json.dumps(dict(reason='body_scene_core',independent_support=2,required_support=3)),))
    before=config.database.read_bytes()
    catalogue=Catalogue(config)
    assert 'internal' in {x['person'] for x in local_groups(catalogue)}
    assert 'internal' not in catalogue.scene_performers()['2']
    global_view=ScopeUnassignedReader(config)
    rows,_=global_view.page(kind='body',state='provisional',reason='body_scene_core')
    assert [r['id'] for r in rows]==['provisional-body']
    assert support_text(rows[0]).endswith('2/3')
    group=next(g for g in SceneReader(config,'2').catalogue()['unassigned_groups'] if g['state']=='provisional')
    assert group['reasons']==[dict(reason='body_scene_core',count=1)]
    assert config.database.read_bytes()==before


def test_zero_detections_is_not_zero_assignments(tmp_path):
    from tests.test_recognition_body_identity import configuration,scene
    from stash_ai.recognition.scanning import scan_identity
    from stash_ai.recognition.models import namespace
    c=configuration(tmp_path)
    with FaceDatabase(c.database) as state, state.connection as db:
        scene(db,c)
        item,_=scene(db,c,scene='2')
        db.execute('DELETE FROM body_observations WHERE scan=?',(item['scan'],))
        ns=namespace(c)
        db.execute('UPDATE scans SET namespace=?,policy_sha=?',(ns,scan_identity(c,ns)))
    rows=zero_scenes(Catalogue(c))
    assert [(r['detected'],r['collected'],r['members']) for r in rows]==[(3,3,0),(0,0,0)]
    assert rows[0]['example'] and rows[1]['dominant']=='no_body_detection'


def test_timeline_flags_crossings_and_exposes_both_observations():
    def sample(i,owner,axis):
        v=np.zeros(4096,dtype='<f4')
        v[axis]=1.
        return dict(cue=i,owner=owner,embedding=v.tobytes(),id=owner+str(i),shot=0,cut=False,
                    role='anchor',refs=[])
    rows=annotate([sample(0,'a',0),sample(1,'a',0),sample(2,'a',1),sample(2,'b',0)],.4,.05)
    assert not rows[1]['suspicious']
    assert rows[2]['suspicious'] and rows[2]['rival_id']=='b2'
    assert rows[2]['refs']==['a1'] and rows[2]['drop']==1
    assert all('embedding' not in r for r in rows)


def test_padding_shortfall_preserves_jpeg_and_separates_edges():
    policy=dict(margin=.35,aspect_ratio=.75,jpeg_quality=90)
    with Image.new('RGB',(480,480)) as image:
        for x in (0,150):
            face=SimpleNamespace(box=(x,150,87,104))
            details={}
            raw,bounds=portrait_bytes(image,face,policy,limit=1048576,details=details)
            assert portrait_bytes(image,face,policy,limit=1048576)==(raw,bounds)
            assert (details['padding_reason']=='source_edge')==(x==0)
            assert details['padding_adjusted']==(details['padding_shortfall_px']>.01)


def test_partner_torso_only_counts_other_accepted_owners(tmp_path):
    from stash_ai.recognition.portrait_isolation import partner_measure
    config,person=scene_fixture(tmp_path)
    with FaceDatabase(config.database) as state, state.connection as db:
        row=db.execute("SELECT id,scan,cue FROM body_observations WHERE id='accepted-body'").fetchone()
        points=[[-1,-1] for _ in range(17)]
        points[5],points[12]=[5,4],[5,14]
        db.execute('UPDATE body_observations SET geometry=?',(json.dumps(dict(bounds=[0,0,20,20],keypoints=points)),))
        assert partner_measure(db,row,person,(0,0,10,10))['body_isolation']==1
        db.execute("UPDATE body_members SET person='internal', status='accepted' WHERE observation='provisional-body'")
        assert partner_measure(db,row,person,(0,0,10,10))['other_body_fraction']==.5


def test_unknown_provisional_reason_is_visible_and_filterable(tmp_path):
    from stash_ai.recognition.unassigned_window import UnassignedInspector
    config,_=scene_fixture(tmp_path)
    with FaceDatabase(config.database) as state, state.connection as db:
        db.execute("UPDATE body_members SET proof='{}' WHERE status='provisional'")
    rows,more=ScopeUnassignedReader(config).page(state='provisional',reason='unknown_reason')
    assert not more and len(rows)==1
    assert UnassignedInspector.row_values(None,rows[0])[4]=='unknown_reason'


def test_pending_contact_group_links_only_current_cues_and_uses_retained_requirement(tmp_path):
    from stash_ai.recognition.local_group_review import review_rows
    from stash_ai.recognition.assignment_explanation import terminal_body_evidence
    config,_=scene_fixture(tmp_path)
    proof=dict(reason='contact_birth_pending',anonymous_fragment='pending-A',independent_support=2,
               required_support=2,contact_birth=dict(required_clean_support=3,clean_witness_ids=['a','a','b']))
    with FaceDatabase(config.database) as state, state.connection as db:
        db.execute("UPDATE body_members SET proof=? WHERE status='provisional'",(json.dumps(proof),))
    original=config.database.read_bytes()
    rows=review_rows(Catalogue(config))
    group,=[r for r in rows if r['state']=='provisional']
    assert group['person']=='pending-A' and group['independent']=='2/2'
    assert group['clean']==2 and group['missing']==1
    assert [v[1] for v in group['cues']]==['provisional-body']
    assert any(r['state']=='accepted' for r in rows)
    metrics,refs=terminal_body_evidence(proof)
    assert metrics['missing_clean_support']==1 and metrics['required_clean_support']==3
    assert [r['observation'] for r in refs]==['a','b']
    assert config.database.read_bytes()==original
