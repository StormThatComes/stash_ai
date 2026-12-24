from itertools import combinations, product
from benchmarks.stable_face_review import queue, PROFILES
from stash_ai.recognition.face_link_review import independent_pair_count


def test_exhaustive_pair_certificates_and_reused_crop():
    tags = [[('cue', i), ('time', i), ('pixels', i)] for i in range(6)]
    for pattern in range(512):
        edges = [(pattern >> (3*i)) & 7 for i in range(3)]
        pairs = [(i,j) for i,j in product(range(3),repeat=2) if edges[i] & (1<<j)]
        possible = any(a!=c and b!=d for (a,b),(c,d) in combinations(pairs,2))
        assert independent_pair_count(edges, tags[:3], tags[3:]) == (2 if possible else int(bool(pairs)))
    tags[4][-1] = tags[0][-1]
    assert independent_pair_count([1,2], tags[:2], tags[3:5]) == 1
    assert independent_pair_count([2], tags[:1], tags[3:5]) == 0


def test_complete_subsets_retain_guards_and_missing_pairs():
    def item(a,b,active=True):
        return dict(groups=[5,5],relation='same_person_goal',people=[a,b],
            scene_relation='same_scene' if active else 'missing_current_members',
            face_experiments=dict(blocking=['face_contradiction'],
                cohort_stability={p:dict(supported=True, numeric_edges=2, comparisons=4) for p in PROFILES}))
    report=queue([item('x','a',False),item('a','b'),item('b','c')])
    group, = report['group_review']
    assert group['active']==3 and group['supported_edges']==2
    assert group['unsupported_pairs'][0]['pair']==('a','c')
    assert all(len(s['people'])==2 for s in group['complete_subsets'])
    assert report['queue'][0]['minimum_edge_fraction']==.5
    assert not report['queue'][-1]['active']


def test_same_shot_hits_cannot_fill_search_before_other_shots():
    from collections import Counter
    from types import SimpleNamespace as NS
    from unittest.mock import patch
    import numpy as np
    from stash_ai.recognition import face_link_review as review
    # Simulate the metadata lookup only. The pairing and adjudication code is unchanged.
    def meta(db, row, owner):
        key = row["id"]
        return (
            "unsupported_track_link" if key == "x" else "strict",
            "s",
            row["shot"],
            (("cue", key),),
        )

    settings = NS(
        data=dict(
            recognition=dict(match_threshold=0.8),
            sapiensid=dict(matching=dict(face_floor=0.2)),
        )
    )
    ev = NS(
        db=None,
        stats=Counter(),
        limit=5000,
        charge=lambda *a: None,
        feature=lambda r, _: np.array([-1.0 if r["id"] == "x" else 1.0]),
    )
    results = []
    for reverse in (False, True):
        bank = {
            p: dict(
                faces=[
                    dict(id=p + str(i), shot=0 if i < 16 else 1)
                    for i in sorted(range(18), reverse=reverse)
                ]
            )
            for p in "ab"
        }
        bank["b"]["faces"].append(dict(id="x", body_links=["body"], shot=0))
        pair = dict(people=["a", "b"], blockers=["face_contradiction"])
        with patch.object(review, "_details", meta):
            review.adjudicate(pair, bank, settings, ev)
        results.append(pair["link_review"]["confirmed"])
    assert results == [True, True]


def test_explicit_non_reference_attachment_is_not_inherited_as_new_evidence(tmp_path):
    from tests.test_recognition_body_identity import configuration, scene
    from tests.test_recognition_body_face_witnesses import face
    from stash_ai.recognition.database import FaceDatabase, encoded
    from stash_ai.recognition.body_face_witnesses import current
    config=configuration(tmp_path)
    with FaceDatabase(config.database) as state:
        db=state.connection
        db.execute("INSERT INTO people VALUES ('a','scope','ns',1,NULL,'a')")
        item,bodies=scene(db, config, scene='s')
        face(db, item['scan'], 0, 'linked')
        db.execute("UPDATE body_observations SET face='linked' WHERE id=?",(bodies[0],))
        db.execute("INSERT INTO body_members(observation,person,role,status,policy,proof) "
                   "VALUES (?,'a','auxiliary','accepted','p',?)",(bodies[0],
                   encoded(dict(reason='separated_masked_attachment', reference_scope='none'))))
        def witnesses():
            return list(current(db, 'a', config.data['clustering'], '[]', 1000000, 0))
        assert not witnesses()
        db.execute("UPDATE body_members SET proof='{}'")
        assert witnesses()[0]['id']=='linked'
