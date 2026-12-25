from copy import deepcopy

from stash_ai.recognition.face_landmark_fallback import supplement
from stash_ai.recognition.pose_anchor_rules import retained_profiles
from tests.test_recognition_face_landmark_fallback import evidence, policy
from tests.test_recognition_pose_anchor_rules import metadata


def test_filters_are_independent_and_preserve_regional_failure_sets():
    person = metadata()["person"]
    person.update(keypoint_presence=[1.0] * 17, keypoint_visibility=[1.0] * 17)
    person["keypoint_presence"][1:3] = [0.99, 0.99]
    person["keypoint_visibility"][0] = 0.5
    rules = dict(any=[dict(group="shoulders", min=2), dict(group="torso", min=4)])
    rules["all"] = [dict(points=["nose"], min=1), dict(group="eyes", min=1)]
    before = deepcopy(person)
    rows = retained_profiles(person, rules)
    assert [r["missing"] for r in rows] == [[], ["nose"], ["eyes"], ["nose", "eyes"]]
    assert rows[-1]["points"] == 14 and person == before
    del person["keypoint_visibility"]
    assert len(retained_profiles(person, rules)) == 2


def test_weak_and_ambiguous_faces_never_repair_anchor_landmarks():
    value, face = evidence()
    points = value["person"]["keypoints"]
    settings = policy()["anchor_face_landmark_fallback"]
    for flag in ("small_face_query", "mesh_retry_query"):
        candidate = dict(face, quality={flag: True})
        actual, proof = supplement(points, value, settings, candidate)
        assert actual == points and proof["reason"] == "linked_face_query_only"
    value["quality"]["query_only_reason"] = "unresolved_partner"
    assert (
        supplement(points, value, settings, face)[1]["reason"] == "ambiguous_body_owner"
    )
    face["rejected"] = "face_visibility_unmeasurable"
    _, proof = supplement(points, value, settings, face)
    assert proof["requested"] == ["nose"] and proof["face_score"] == 0.99
    assert proof["reason"] == "linked_face_rejected"


def test_conflicting_links_survive_quality_rejection_and_detector_disagreement():
    from benchmarks.recognition_face_gates import compare, funnel

    link = dict(index=1, body=0, result="rival")
    row = dict(
        key="frameA", label="A", found=True, faces={"d0.55": link}, rej="absent_mask"
    )
    q = {"dframe_1": dict(rejected="visibility")}
    data = funnel([row, dict(row, faces={})], q, "d")
    assert data["counts"]["targets"] == 2 and data["counts"]["face_pass"] == 0
    assert data["conflicts"][0]["face_rejection"] == "visibility"
    assert funnel([row], {}, "d")["counts"]["unknown"] == 1
    pair = dict(a="frameA", b="nextA", same=True, cos=0.26)
    rows = compare(
        [
            dict(key="d", t=0.55, scores=[pair]),
            dict(key="e", t=0.55, scores=[dict(pair, cos=0.24)]),
        ]
    )
    assert rows["0.55"]["frameA / nextA"]["review"]
