from types import SimpleNamespace

from stash_ai.recognition.body_claim_review import review
from stash_ai.recognition.body_identity import defaults
from stash_ai.recognition.body_tracklets import claim_fragments
from tests.test_contact_body_claims import body


def test_crowded_loss_of_margin_breaks_propagation_but_keeps_supported_sides():
    rows = [body(str(i),i,50,detected_people=2) for i in range(5)]
    bank = [body('a',10,50),body('b',11,50)]
    def rank(row, guard):
        rival = .93 if row['cue']==2 else .3
        return [(.95,.94,'A',bank,True,.95),(rival,.1,'B',bank,False,rival)]
    frozen = SimpleNamespace(seeds={'A':bank},support={id(bank):2},rank=rank)
    decisions = {}
    claim_fragments(rows,{r['id']:'path' for r in rows},decisions,frozen,None,defaults())
    assert set(decisions)=={'0','1','3','4'}
    assert all(d['fragment_support']==2 for d in decisions.values())


def test_temporal_dispute_only_blocks_the_other_inferred_body_for_that_face():
    rows = [dict(id=i,scan=1,cue=4,face_person='a' if i==0 else None) for i in range(3)]
    d = {0:dict(reason='unconfirmed_contact_face',person=None),
         1:dict(status='accepted',person='A',role='auxiliary',reason='fragment_body_attachment'),
         2:dict(status='accepted',person='B',role='auxiliary',reason='frozen_face_body_bank')}
    checks = {0:dict(temporal=dict(reason='temporal_identity_conflict'),same_frame=dict(confirmed=True))}
    review(rows,d,checks,{'a':'A'},None)
    assert d[1]['person'] is None and d[1]['claim_review']=='temporal_face_dispute'
    assert d[1]['track_blocker']['reason']=='competing_transition'
    assert d[2]['person']=='B'
