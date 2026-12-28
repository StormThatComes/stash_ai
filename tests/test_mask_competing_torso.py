"""Protect an independent partial pair from an unrelated permissive seed."""
import json
import pytest

from stash_ai.recognition.body_identity import scene_plan
from stash_ai.recognition.database import FaceDatabase
from tests.test_foreground_identity import sample
from tests.test_recognition_body_identity import configuration, scene
from tests.test_recognition_pose_anchor_rules import metadata


@pytest.mark.parametrize('reverse', (True, False))
@pytest.mark.parametrize('two', (True, False))
def test_distinct_torso_must_not_train_the_other_body(tmp_path, reverse, two):
    cfg = configuration(tmp_path)
    s = cfg.data['sapiensid']['identities']
    s.update(tracklet_matching=True, body_first_matching=True, defer_contact_births=True,
             scene_bonus_mode='evidence', match_threshold=.05, cohesion_threshold=0.,
             ambiguity_margin=.001, min_support=2, scene_match_bonus=.09,
             anchor_keypoint_rules=dict(all=[dict(min=1,points=['nose'])],any=[]))
    views = [[1.,0.,0.,0.], [.92,.30,0.,0.], [.19,0.,1.,.02], [.22,0.,.86,.18]]
    order = [3,2,1,0] if reverse else [0,1,2,3]
    if not two:
        order.remove(3)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        item, ids = scene(db, cfg, vectors=[views[i] for i in order])
        for i,oid in enumerate(ids):
            slot = order[i]
            row,_ = sample(i,name=oid)
            shape = json.loads(row['geometry'])
            ref = shape['pose_refinement']
            ref.update(support_indices=([5,11,12] if slot==2 else [0,1,5,11,12]),separated=slot==2)
            payload = metadata(['nose'] if slot==2 else [])
            payload['quality'].update(json.loads(row['quality'])['quality'])
            payload['quality'].update(source_gap=False,mask_overlap_peak=None if slot==2 else 0.,box_overlap=0.,view_shot=i)
            db.execute("UPDATE body_observations SET geometry=?,quality=? WHERE id=?",
                       (json.dumps(shape),json.dumps(payload),oid))
        decisions = scene_plan(db,item['scan'],cfg)[2]
        a,b,c = [decisions[ids[order.index(i)]] for i in range(3)]
        if not two:
            assert a['status']==b['status']=='accepted' and a['person']==b['person']
            assert c['status']=='withheld' and c['person'] is None
            assert c['separated_torso']==dict(peer=None)
            return
        d = decisions[ids[order.index(3)]]
        assert all(r['status']=='accepted' for r in (a,b,c,d))
        assert a['person']==b['person']!=c['person']==d['person']
        assert c['reason']==d['reason']=='mask_torso_support'
        assert c['reference_scope']==d['reference_scope']=='scene'
