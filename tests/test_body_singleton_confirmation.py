import math

import pytest

from stash_ai.recognition.body_global import report
from stash_ai.recognition.body_identity import rebuild
from stash_ai.recognition.database import FaceDatabase
from tests.test_recognition_body_global import configured, scene


@pytest.mark.parametrize('cosine,confirmed', [(.22, False), (.65, True)])
def test_two_faceless_singletons_cannot_bypass_local_thresholds(tmp_path, cosine, confirmed):
    config = configured(tmp_path)
    config.data['sapiensid']['identities'].update(
        min_support=2, attach_min_support=1, match_threshold=.36, cohesion_threshold=.31)
    config.data['sapiensid']['global_matching'].update(
        min_support=2, match_threshold=.14, cohesion_threshold=.03)
    with FaceDatabase(config.database) as state:
        db = state.connection
        a, _ = scene(db, config, '1', vectors=[[1, 0]])
        b, _ = scene(db, config, '2', vectors=[[cosine, math.sqrt(1 - cosine ** 2)]])
        db.commit()
        selected = [a, b]
        for order in (selected, selected[::-1]):
            rebuild(state, order, config, {s['scan']: [] for s in order})
            assert bool(db.execute('SELECT 1 FROM identity_merges').fetchone()) is confirmed
            rows = db.execute('SELECT status,person FROM body_members').fetchall()
            assert len({r['person'] for r in rows}) == (1 if confirmed else 2)
            assert all(r['status'] == ('accepted' if confirmed else 'provisional') for r in rows)
            if not confirmed:
                pairs = report(db, config, 'scope', 'ns')['pairs']
                assert 'weak_singleton_pair' in pairs[0]['blockers']
