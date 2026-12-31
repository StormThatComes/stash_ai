import pytest

from stash_ai.recognition.body_identity import scene_plan
from stash_ai.recognition.clustering import matching_policy
from stash_ai.recognition.database import FaceDatabase, encoded
from stash_ai.recognition.person_signal import contract
from stash_ai.recognition.scene_artifacts import body_key
from tests.test_recognition_body_identity import configuration
from tests.test_recognition_scene_body_anchors import body_scene


@pytest.mark.parametrize('case',['valid','short','stale','wrong_owner','pending','overlap','duplicate','chain','mixed'])
def test_local_source_proof_can_only_assist_a_body_query_in_its_own_scene(tmp_path,case):
    cfg=configuration(tmp_path)
    with FaceDatabase(cfg.database) as state, state.connection as db:
        item,ids=body_scene(db,cfg,[0,0,0,5],['A','A','A',None])
        faces=['face-'+oid for oid in ids[:3]]
        policy=matching_policy(cfg)
        pair=dict(left='S',right='A',blockers=[],cooccurring=case=='overlap',
                  observations=[faces[:2] if case=='short' else faces,[]])
        proof=dict(route='sapiensid_hybrid',outcome='merge',frozen=True,blockers=[],policy=policy,
                   contract='old' if case=='stale' else contract(cfg),proofs=[pair],
                   original_cores=['A','S','other'] if case=='mixed' else ['A','S'])
        db.execute("INSERT INTO people VALUES ('S','scope','ns',2,NULL,'previous')")
        db.execute("INSERT INTO identity_merges VALUES ('S','A',0,?,?)",
                   (encoded(proof),'pending' if case=='pending' else 'local'))
        for fid in faces:
            payload=dict(observation=fid,reason='hybrid_identity',prior_reason='candidate_group',
                         reference_role='attachment',merged_from='S',
                         hybrid_merge=dict(source='S',target='other' if case=='wrong_owner' else 'A'))
            db.execute('UPDATE candidates SET policy=?,payload=? WHERE id=?',(policy,encoded(payload),fid))
        if case=='duplicate':
            db.execute("UPDATE body_observations SET quality=json_set(quality,'$.quality.pixel_digest','copy')")
        if case=='chain':
            db.execute("UPDATE candidates SET payload=json_set(payload,'$.prior_reason','auxiliary_identity') WHERE id=?",
                       (faces[0],))
        decisions=scene_plan(db,item['scan'],cfg)[2]
        assert all(decisions[k]['role']=='auxiliary' for k in ids[:3])
        if case!='valid':
            assert decisions[ids[3]]['person']!='A'
            return
        assert decisions[ids[3]]['person']=='A'
        assert decisions[ids[3]]['role']=='auxiliary'
        assert all(decisions[k]['reference_scope']=='scene' for k in ids[:3])
        before=body_key(db,item['scan'],cfg)
        db.execute("DELETE FROM identity_merges WHERE source='S'")
        assert body_key(db,item['scan'],cfg)!=before
        assert scene_plan(db,item['scan'],cfg)[2][ids[3]]['person']!='A'
