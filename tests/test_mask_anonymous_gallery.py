"""A loose local diagnostic policy cannot certify a weaker faceless return."""
import math

import pytest

from stash_ai.recognition.body_global import report
from stash_ai.recognition.body_identity import rebuild
from stash_ai.recognition.database import FaceDatabase
from tests.test_recognition_body_global import configured, scene


@pytest.mark.parametrize('core,success', [([.39,.24,.14,.29],False), ([.64,.62,.44,.51],True)])
def test_two_confirmed_groups_still_require_a_credible_body_mean(tmp_path,core,success):
    config = configured(tmp_path)
    config.data['sapiensid']['identities'].update(
        min_support=2, attach_min_support=1, match_threshold=.05, cohesion_threshold=0.,
        scene_bonus_mode='evidence', tracklet_matching=True, body_first_matching=True,
        defer_contact_births=True)
    config.data['sapiensid']['matching'].update(person_threshold=.30)
    config.data['sapiensid']['global_matching'].update(
        min_support=2, match_threshold=.14, cohesion_threshold=.03)
    with FaceDatabase(config.database) as state:
        db = state.connection
        a, ids = scene(db, config, '1', vectors=[[x, math.sqrt(1-x*x),0.] for x in core])
        b, others = scene(db, config, '2', vectors=[[1,0,0],[.94,0,.24]])
        db.commit()
        for order in ([a,b],[b,a]):
            rebuild(state, order, config, {s['scan']: [] for s in order})
            members = {r['observation']: r for r in db.execute('SELECT * FROM body_members')}
            assert all(members[oid]['status']=='accepted' for oid in (*ids,*others))
            assert len({members[oid]['person'] for oid in ids}) == 1
            assert len({members[oid]['person'] for oid in others}) == 1
            assert (members[ids[0]]['person']==members[others[0]]['person']) is success
            if not success:
                assert 'body_similarity' in report(db,config,'scope','ns')['pairs'][0]['blockers']
