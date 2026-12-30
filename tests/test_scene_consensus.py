import json

import numpy as np
import pytest

from stash_ai.recognition.body_aliases import retire_disabled
from stash_ai.recognition.body_global import reconcile
from stash_ai.recognition.database import FaceDatabase, encoded
from stash_ai.recognition.scene_consensus import Pair, finalize, local_match
from tests.helpers.recognition import FACE
from tests.test_recognition_body_identity import configuration, scene


@pytest.fixture
def config(tmp_path):
    c = configuration(tmp_path)
    c.data['sapiensid']['global_matching']['enabled'] = True
    c.data['sapiensid']['matching'].update(face_floor=.04, person_threshold=.075)
    c.data['clustering'].update(strict_appearance_matching=True, anchor_view_matching=True,
        adaptive_view_witnesses=True, view_match_threshold=.125, view_cohesion_threshold=.075,
        view_min_support=2, same_scene_match_bonus=.1, same_scene_min_support=2,
        cohesion_threshold=.19, max_anchor_pose_deviation=None, deduplicate_detections=False)
    c.data['recognition'].update(match_threshold=.19, ambiguity_margin=.02, min_merge_support=2)
    return c


def add(db, item, owner, cues, score, *, repeated=False):
    db.execute("INSERT INTO people VALUES (?,'scope','ns',1,NULL,?)", (owner, owner))
    vector = np.array([score, np.sqrt(1-score**2)], dtype='<f4').tobytes()
    for cue in cues:
        oid = f'{owner}-{cue}'
        q = dict(evidence_pixel_sha256='a'*64) if repeated else {}
        db.execute("INSERT INTO observations VALUES (?,?,?,?,'vtt',?,?,?,NULL,2,?,NULL)",
                   (oid,item['scan'],cue,float(cue),encoded(FACE.box),encoded(FACE.row),encoded(q),vector))
        db.execute('INSERT INTO members VALUES (?,?)', (oid, owner))
        payload = dict(observation=oid,reason='candidate_group',reference_role='strict')
        db.execute("INSERT INTO candidates VALUES (?,?,'policy',?,'accepted',?)",
                   (oid,item['scan'],owner,encoded(payload)))


def test_same_scene_uses_original_references_and_retires_cleanly(config):
    with FaceDatabase(config.database) as state:
        db = state.connection
        item,_ = scene(db, config, vectors=[[1,0]]*10)
        add(db,item,'b',range(6),1.)
        add(db,item,'a',range(6,10),.12)
        db.commit()
        reconcile(state,[item],config)
        alias = db.execute('SELECT * FROM identity_merges').fetchone()
        assert alias and (alias['source'],alias['target']) == ('a','b')
        proof = json.loads(alias['evidence'])
        assert proof['strict_consensus']['links'][0]['mean'] == pytest.approx(.12)
        assert len(proof['face_witnesses']['a']) == 4
        assert db.execute("SELECT COUNT(*) FROM candidates WHERE json_extract(payload,'$.reference_role')='attachment'").fetchone()[0] == 4
        config.data['sapiensid']['global_matching']['enabled'] = False
        retire_disabled(state,[item],config)
        assert db.execute("SELECT count(*) FROM members WHERE person='a'").fetchone()[0] == 4
        assert db.execute("SELECT count(*) FROM identity_merges").fetchone()[0] == 0


@pytest.mark.parametrize('block', ['cue','body','pixels','budget','selection','disabled','partial'])
def test_fails_closed(config,block):
    with FaceDatabase(config.database) as state:
        db = state.connection
        item,ids = scene(db,config,vectors=[[1,0]]*10)
        add(db,item,'a',range(4),1.)
        add(db,item,'b',range(3 if block=='cue' else 4,8),.12,repeated=block=='pixels')
        if block=='body':
            from stash_ai.recognition.body_identity import policy
            db.execute("INSERT INTO body_members (observation,person,policy,role,status,proof) VALUES (?,'b',?,'auxiliary','accepted','{}')",
                       (ids[0],policy(config)))
        if block=='budget':
            config.data['sapiensid']['execution']['max_witness_comparisons'] = 1
        if block=='disabled':
            config.data['clustering']['adaptive_view_witnesses'] = False
        result = dict(decisions=[],incomplete_reference_scenes=block=='partial')
        assert not finalize(db,config,'scope','ns',set() if block=='selection' else {'1'},result)
        assert not result['decisions']


def test_peak_is_insufficient_without_lower_tail_and_local_support(config):
    for tail,counts,low in ((.01,(2,5),.01),(.05,(1,5),.01),(.05,(2,5),-.11)):
        assert not local_match(Pair(.13,low,tail,.45,(2,5),((.13,counts),)),config)
    assert local_match(Pair(.13,.01,.05,.45,(2,5),((.13,(2,5)),)),config)


def test_no_overlapping_proposals_even_with_zero_margin(config):
    config.data['recognition']['ambiguity_margin'] = 0
    from stash_ai.recognition.strict_cohorts import cohorts
    pair = Pair(.13,.01,.05,.45,(2,5),((.13,(2,5)),))
    pairs = {('a','b'):pair,('a','c'):pair}
    assert not list(cohorts(pairs,lambda a,b:pairs.get((a,b)),config))
