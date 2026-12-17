from dataclasses import replace

import pytest

from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.view_recheck import recheck
from tests.test_recognition_global_views import views
from tests.test_recognition_subcomponents import config_for, vector, changed
from tests.test_recognition_clustering import scan
from stash_ai.recognition.clustering import cluster_scene


class Audit:
    def __init__(self):
        self.reasons = []

    def note(self, plan, reason):
        self.reasons.append(reason)


@pytest.mark.parametrize('case', ['supported', 'protected_history', 'stale_frozen_witness',
                                  'missing_frozen_pair', 'missing_frozen_owner', 'face_copresence'])
def test_canonical_recheck_requires_each_original_witness(tmp_path, case):
    cfg = changed(config_for(tmp_path), recognition={'match_threshold': .9, 'ambiguity_margin': .02},
                  clustering={'view_match_threshold': .9, 'view_ambiguity_margin': .02})
    seed = changed(cfg, recognition={'match_threshold': .99999, 'ambiguity_margin': .000001})
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        owners = []
        for i, angle in enumerate((0, -18, 18) if case == 'missing_frozen_pair' else (0, 3, 6)):
            sid, _ = scan(state, cfg, str(i+1), [vector(angle)]*3)
            owners.append(cluster_scene(state, sid, seed)[0]['person'])
        a, b, c = owners
        bank = views(state, cfg)
        db.execute('UPDATE members SET person=? WHERE person=?', (a, b))
        db.execute('UPDATE candidates SET person=? WHERE person=?', (a, b))
        if case == 'missing_frozen_owner':
            bank = tuple(v for v in bank if v.group.identifier != b)
        if case == 'stale_frozen_witness':
            bank = tuple(replace(v, support=(*v.support, 'absent')) if v.group.identifier == b
                         else v for v in bank)
        if case == 'face_copresence':
            db.execute("UPDATE observations SET scan=(SELECT scan FROM observations JOIN members "
                       "ON observation=id WHERE person=? LIMIT 1) WHERE id IN "
                       "(SELECT observation FROM members WHERE person=?)", (a, c))
        def guard(group):
            assert group == {a, c}
            if case == 'protected_history':
                return case
        audit = Audit()
        assert not list(recheck(db, cfg, bank, {}, guard, audit))
        result = list(recheck(db, cfg, bank, {b: a}, guard, audit))
        if case == 'supported':
            assert len(result) == 1
            frozen, plan = result[0]
            assert set(plan['people']) == {a, c}
            assert all(x.examples is y.examples for x, y in zip(bank, frozen))
            assert {v.group.identifier for v in bank} == {a, b, c}
        else:
            assert not result
            assert 'recheck_' + case in audit.reasons
