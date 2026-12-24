from copy import deepcopy

from stash_ai.recognition.area_trial import assess
from tests.test_recognition_body_collection import settings


def test_shadow_20_to_30_keeps_live_block_and_all_independent_requirements(tmp_path):
    body = settings(tmp_path).data['sapiensid']
    body['collection'].update(min_person_pixels=10, min_keypoints=4)
    body['identities'].update(anchor_min_sharpness=0, anchor_min_person_pixels=10)
    q = dict(query_only=True, query_only_reason='unresolved_single_box', detected_people=1,
             single_box_review=dict(signal='unsupported_area', unsupported_fraction=.20),
             keypoints=17, overlap=0., sharpness=100, width=200, height=300)
    p = dict(bounds=[0,0,200,300], keypoints=[[50+i*3,40+i*6] for i in range(17)],
             pose_refinement=dict(mask_valid=True))
    d = dict(status='accepted', reason='measured_face_association', owner='p', policy_matches_current=True)
    original = deepcopy((q,p,d))

    def test(face=True):
        return assess(dict(quality=q), p, d, True, body, lambda: face)

    assert test() == 'would_qualify'
    assert (q,p,d) == original
    assert test(False) == 'unconfirmed_face'
    q['single_box_review']['unsupported_fraction'] = .30
    assert test() == 'outside_band'
    q['single_box_review']['unsupported_fraction'] = .2999
    for key in ('mask_conflict', 'foreign_core_points', 'foreign_prompt_hits'):
        p['pose_refinement'][key] = True
        assert test() == 'conflict_or_invalid'
        del p['pose_refinement'][key]
    q['detected_people'] = 2
    assert test() == 'conflict_or_invalid'
    q['detected_people'] = 1
    body['collection']['measure_kim_blur'] = True
    assert 'kim' in test()
    body['collection']['measure_kim_blur'] = False
    p['keypoints'] = [[-1.,-1.]] * 17
    assert test() != 'would_qualify'
    q['single_box_review']['signal'] = 'partial_pair_torso'
    assert test() is None


def test_linked_face_requires_same_owner_and_no_other_detection(tmp_path):
    from stash_ai.recognition.area_trial import linked_only
    from stash_ai.recognition.database import FaceDatabase
    from tests.test_recognition_merge_report import seeded
    config, _ = seeded(tmp_path)
    with FaceDatabase(config.database) as state:
        db = state.connection
        row = dict(db.execute('SELECT o.scan,o.id AS face,o.cue,m.person FROM observations o '
                              'JOIN members m ON m.observation=o.id LIMIT 1').fetchone())
        assert not linked_only(db, row['scan'], dict(row, person='other'), config.data['clustering'])
        assert not linked_only(db, 'missing', row, config.data['clustering'])
