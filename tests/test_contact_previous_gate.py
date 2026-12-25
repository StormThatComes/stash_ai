from stash_ai.recognition.inspection_bank_checks import bank_checks


def test_previous_gate_and_final_decision_remain_distinct():
    rows = bank_checks(
        dict(
            previous_attempts=[
                dict(
                    reason="body_anchor_keypoint_rules",
                    local_anchor_reason="body_anchor_keypoints",
                )
            ],
            reason="anonymous_body_track",
        )
    )
    assert (
        rows[0]["value"] == "body_anchor_keypoints"
        and "body_anchor_keypoint_rules" in rows[0]["note"]
    )
