import numpy as np
from stash_ai.recognition.rf_mesh_pairs import combinations
from stash_ai.recognition.rf_mesh_quality import Candidate
from tests.test_rf_mesh_quality import pose_points, mask


def test_joint_selection_compares_four_pairs_and_rejects_duplicate_owners():
    valid = np.ones(17, bool)
    xy = pose_points()
    poses = [(xy, valid), (xy+[40,0], valid)]
    def row(name, slot, score):
        return Candidate(name, None, mask(20+40*slot, 60+40*slot), poses[slot][0].copy(), {}, score)
    a, b = row('RF', 0, .98), row('RF', 1, .95)
    c, d = row('boxes', 0, .76), row('boxes', 1, .92)
    b.joints[11:] = xy[11:]  # both skeletons converge on the first person's legs
    report = {}
    groups = [[a,b], [c,d]]
    ranked = combinations(groups, poses, (160,100), True, report)
    assert len(report['mesh_pairs']) == 4
    assert ranked[0][1] == (a,d)
    assert combinations(groups, poses, (160,100), False, {})[0][1] is groups[0]
    b.plane = a.plane
    assert len(combinations(groups, poses, (160,100), True, {})) == 2
