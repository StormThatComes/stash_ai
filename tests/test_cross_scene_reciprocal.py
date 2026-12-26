import json

import numpy as np
import pytest

from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.strict_partition import resolve
from tests.test_recognition_merge_report import seeded


@pytest.mark.parametrize('bad', [None, 'low', 'row', 'twice', 'view', 'copy', 'same_scene',
                                 'min_support', 'high_floor', 'margin', 'weak_core'])
def test_tight_scene_cores_need_every_observation_to_match_in_both_directions(tmp_path, bad):
    cfg, _ = seeded(tmp_path, count=2,
                    recognition=dict(match_threshold=.25, ambiguity_margin=.004 if bad == 'margin' else .02,
                                     min_merge_support=3 if bad == 'min_support' else 2),
                    clustering=dict(cohesion_threshold=.22, view_cohesion_threshold=.219 if bad == 'high_floor' else .1,
                                    anchor_view_matching=bad != 'view', view_min_support=2))
    low = .19 if bad == 'low' else .215
    weak = .28 if bad == 'row' else .32
    other = .218 if bad == 'twice' else .44
    core = .28 if bad == 'weak_core' else .47
    gram = [[1., core, .46, weak], [core, 1., other, low],
            [.46, other, 1., .43], [weak, low, .43, 1.]]
    samples = np.linalg.cholesky(gram).astype('<f4')
    if bad == 'copy':
        samples[0] = samples[1]
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        ids = db.execute('SELECT o.id FROM observations o JOIN scans s ON o.scan=s.id '
                         'ORDER BY s.scene,o.cue').fetchall()
        db.executemany('UPDATE observations SET embedding=? WHERE id=?',
                       [(v.tobytes(), oid[0]) for v, oid in zip(samples, ids)])
        selected = [dict(scene=r['scene'], scan=r['id']) for r in db.execute('SELECT * FROM scans')]
        if bad == 'same_scene':
            db.execute("UPDATE observations SET scan=?, cue=cue+2 WHERE scan=?",
                       (selected[0]['scan'], selected[1]['scan']))
        resolve(state, selected[::-1], cfg)
        n = db.execute('SELECT COUNT(DISTINCT person) FROM members').fetchone()[0]
        if bad:
            assert n == 2
        else:
            assert n == 1
            evidence = json.loads(db.execute('SELECT evidence FROM identity_merges').fetchone()[0])
            assert evidence['reciprocal_support']['marginal_pairs'] == 1
            assert evidence['minimum_cross_similarity'] < .22
            assert evidence['reciprocal_support']['weakest_mean'] >= .25
