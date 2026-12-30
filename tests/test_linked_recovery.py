from collections import Counter

import numpy as np
import pytest

from stash_ai.recognition.body_global_search import Evidence
from stash_ai.recognition.clustering import matching_policy
from stash_ai.recognition.database import FaceDatabase, encoded
from stash_ai.recognition.linked_recovery import adjudicate
from tests.test_recognition_body_face_witnesses import face
from tests.test_recognition_body_identity import configuration, scene


@pytest.mark.parametrize('case', ['supported', 'assigned', 'copresent', 'inherited', 'shared_crop',
                                  'rival', 'budget', 'strong_conflict', 'widespread', 'weak_body'])
def test_only_independently_corroborated_detector_links_qualify(tmp_path, case):
    cfg = configuration(tmp_path)
    cfg.data['recognition'].update(match_threshold=.35, ambiguity_margin=.03, min_merge_support=2)
    cfg.data['sapiensid']['matching'].update(face_floor=.1, person_threshold=.2)
    cfg.data['sapiensid']['identities'].update(attach_min_support=4)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        for owner in ('a','b'):
            db.execute("INSERT INTO people VALUES (?,'scope','ns',1,NULL,?)",(owner,owner))
        item, bodies = scene(db, cfg, vectors=[[1,0]] * 12)
        scan = item['scan']
        links, targets = [], []
        for cue in range(8):
            key = 'f'+str(cue)
            face(db, scan, cue, key)
            db.execute("INSERT INTO members VALUES (?, 'a')", (key,))
            targets.append(dict(id=key))
        db.execute("UPDATE observations SET embedding=? WHERE id='f7'",
                   (np.array([.6,.8], dtype='<f4').tobytes(),))
        for cue in range(8,12):
            key, body = 'u'+str(cue), bodies[cue]
            face(db, scan, cue, key)
            links.append(dict(id=key, body_links=[body]))
            db.execute('UPDATE body_observations SET face=? WHERE id=?',(key,body))
            db.execute("INSERT INTO body_members VALUES (?, 'b', 'anchor', 'accepted', 'p', ?)",
                       (body, encoded(dict(reason='body_scene_core'))))
            proof = dict(frozen=True, medoids=['f0'], minimum=.5)
            if cue == 9 and case == 'rival':
                proof['medoids'] = ['missing']
            payload = dict(observation=key,reason='final_recovery_insufficient_support',final_recovery=proof)
            if cue == 11:
                payload = dict(observation=key, reason='cohort_unresolved')
            db.execute("INSERT INTO candidates VALUES (?,?,?,NULL,'withheld',?)",
                       (key, scan, matching_policy(cfg), encoded(payload)))
        db.execute("UPDATE observations SET embedding=? WHERE id='u11'",
                   (np.array([.8,-.6],dtype='<f4').tobytes(),))
        if case == 'widespread':
            db.execute("UPDATE observations SET embedding=(SELECT embedding FROM observations WHERE id='f7') WHERE id='f6'")
        if case == 'strong_conflict':
            db.execute("UPDATE observations SET embedding=? WHERE id='u11'",(np.array([0.,-1.],dtype='<f4').tobytes(),))
        if case == 'shared_crop':
            db.execute('UPDATE observations SET quality=?', (encoded(dict(evidence_pixel_sha256='a'*64)),))
        if case == 'assigned':
            db.execute("INSERT INTO members VALUES ('u8','b')")
        if case == 'inherited':
            links[0]['inherited'] = True
        pair = dict(people=['a','b'], blockers=['face_contradiction'], support=[6,4], score=.4,
                    minimum=.19 if case=='weak_body' else .25, face_minimum_is_upper_bound=True)
        if case == 'copresent':
            pair['blockers'].append('person_copresence')
        evidence = Evidence(db,cfg,4096,Counter())
        if case == 'budget':
            evidence.limit = 2
        adjudicate(pair, {'a':dict(faces=targets), 'b':dict(faces=links)}, cfg, evidence)
        assert bool(pair['blockers']) == (case != 'supported')
        if not pair['blockers']:
            assert pair['link_review']['independent_matches'] == 3
            assert pair['link_review']['violations'] == 1
            assert evidence.stats['face_witness_comparisons'] == 32
