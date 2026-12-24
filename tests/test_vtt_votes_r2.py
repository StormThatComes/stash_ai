from itertools import permutations
import json
import random
import sqlite3
from types import SimpleNamespace
import numpy as np

from benchmarks.vtt_mode_order import compare
from stash_ai.recognition import episode_claims, owner_probe, paired_body_banks
from stash_ai.recognition.appearance_index import canonical_buckets
from stash_ai.recognition.body_identity import Scores, defaults
from stash_ai.recognition.body_seed_modes import FrozenSeeds
from stash_ai.recognition.face_evidence_review import collapse
from stash_ai.recognition.independent_evidence import count
from tests.test_contact_body_claims import body
from tests.test_recognition_face_evidence_review import rows
from tests.test_recognition_body_identity import configuration


def ref(i, cosine=1., digest=None, shot=1, mode='full'):
    r = body(str(i), i, 20, 'a', pixel_digest=digest or str(i), view_shot=shot, embedding_foreground=mode)
    r['_vector'] = np.array([cosine, np.sqrt(1-cosine**2)], dtype='<f4')
    r['_paired_input'] = r['_vector'].tobytes()
    return r


settings = dict(defaults(),match_threshold=.36,cohesion_threshold=.315,min_appearance_distance=0)
guard = SimpleNamespace(allows=lambda *_: True)


def test_filtered_mode_support_and_empty_owner(tmp_path):
    s = Scores(configuration(tmp_path))
    q, duplicate, valid = ref(0), ref(1,digest='0'), ref(2)
    for n in (1,2):
        f = FrozenSeeds({'a': [duplicate]},s,dict(settings,attach_min_support=n))
        assert not f.rank(q,guard) and f.dependent_owners == {'a'}
        f = FrozenSeeds({'a':[duplicate,valid]},s,dict(settings,attach_min_support=n))
        entry = f.rank(q,guard)[0]
        assert entry[4] == (n==1)
        assert [x['id'] for x in entry[3]] == ['2']
        assert len(f.modes['a'][0])==2


def test_overlapping_modes_remove_physical_vote_everywhere(tmp_path):
    f = FrozenSeeds({'a':[ref(1,.88),ref(2,.37)],'b':[ref(4,.55)]},
                    Scores(configuration(tmp_path)), settings)
    f.add_scene_anchors({'a':[ref(3,.45)]})
    q = ref(0)
    vote = owner_probe.challenge(q,q['_paired_input'],f)
    for side in ('full','masked'):
        assert vote[side]['owner']=='a'
        assert vote[side]['without_anchor']['owner']=='b'
    copies = [ref(1),ref(2, digest='1', mode='masked')]
    for order in permutations(copies):
        bank = SimpleNamespace(modes={'a':[order],'b':[[ref(3,.95)]]},settings={'mixed_mask_score_penalty':.1})
        result = owner_probe.challenge(q,q['_paired_input'],bank)
        assert result['status']=='same' and result['full']['owner']=='a'


def test_near_collapse_never_splits_same_pixels_and_writes_once():
    source = rows()
    for i,r in enumerate(source):
        r['embedding']=source[0]['embedding']
        r['quality']=json.dumps(dict(view_shot=int(i==4), evidence_pixel_sha256='1'*64 if i in (0,4) else f'{i:064x}',
            evidence_thumbnail=np.arange(3072,dtype=np.uint8).tobytes().hex(),evidence_aspect=1.))
    with sqlite3.connect(':memory:') as db:
        db.execute('create table observations(id,quality)')
        db.executemany('insert into observations values (?,?)',[(r['id'],r['quality']) for r in source])
        collapse(db,source,dict(near_duplicate_pixel_rms=2.1))
        assert count(source)==1 and db.total_changes==10


def test_projected_coverage_separates_held_variant_from_missing_owner():
    q=ref(0,shot=0)
    f=SimpleNamespace(modes={'a':[[ref(1),ref(2)],[ref(3,shot=0)]],'b':[[ref(4,0),ref(5,0)]]},settings=settings)
    result=episode_claims.external(q,f,{})
    coverage=paired_body_banks.export(result)['coverage']
    assert coverage['excluded_modes']==1 and coverage['owners_without_votes']==0
    f.modes['b']=[[ref(4,shot=0)]]
    result=episode_claims.external(q,f,{})
    assert result['coverage']['owners_without_votes']==1 and not episode_claims.strong(result,'a',settings)


def test_frozen_hash_rule_and_offline_order(tmp_path):
    rng=random.Random(44)
    hashes=[0,7,56,448,3584]+[rng.getrandbits(64) for _ in range(61)]
    mappings=[canonical_buckets(hashes[:n],4) for n in range(63,67)]
    assert all(all(m[k]==mappings[0][k] for k in hashes[:5]) for m in mappings)
    seeds=[ref(i+1,np.cos(np.radians(d))) for i,d in enumerate((0,25,50))]
    scores=Scores(configuration(tmp_path))
    trials=[compare({'a':p},scores,defaults(),guard,ref(0)) for p in permutations(seeds)]
    assert len({t['dispersed'] for t in trials})==1


def test_large_core_does_not_confirm_replayed_query(tmp_path):
    bank=[ref(1),ref(2),ref(3,shot=0)]
    extra=[ref(i,shot=0,digest='1' if i==4 else str(i)) for i in range(4,15)]
    all_rows=bank+extra+[body('p',4,99),body('q',5,99)]
    d={r['id']:dict(person='a' if i<14 else 'b',status='accepted',
                    reason='body_core_attachment' if 3<=i<14 else 'body_scene_core') for i,r in enumerate(all_rows)}
    s=Scores(configuration(tmp_path))
    episode_claims.large_cores(all_rows,d,[('a',bank)],s,settings,[],[])
    assert d['4']['shot_stability']['support']==1 and not d['4']['shot_stability']['evaluated']
    assert d['5']['shot_stability']['stable'] and not s.banks


def test_budget_isolated_from_admission_and_no_truncated_winner():
    from stash_ai.recognition.paired_consumers import comparisons, diagnostics
    from stash_ai.recognition.resource_errors import ResourceLimit
    import pytest
    q=ref(0)
    bank=SimpleNamespace(modes={'a':[[ref(1),ref(2)]], 'b':[[ref(3,0),ref(4,0)]]},settings=settings)
    with comparisons(8) as counts:
        with diagnostics():
            assert owner_probe.challenge(q,q['_paired_input'],bank)['status']=='same'
            assert paired_body_banks.rank(q,bank,{})['status']=='comparison_budget'
        assert paired_body_banks.rank(q,bank,{})['status']=='same'
        assert counts=={'audit':8, 'decision':8}
        with pytest.raises(ResourceLimit):
            owner_probe.challenge(q,q['_paired_input'],bank)


def test_conflicting_domain_copies_take_one_conservative_vote():
    from stash_ai.recognition.paired_consumers import comparisons
    q = ref(0)
    copies = [ref(1,.98),ref(2,.6,digest='1'),ref(3,.96,digest='1',mode='masked')]
    for group in permutations(copies):
        bank = SimpleNamespace(modes={'a':[group],'b':[[ref(4,.85)]]},settings=settings)
        with comparisons(5) as counts:
            vote = owner_probe.challenge(q,q['_paired_input'],bank)
        assert counts['decision'] == 5
        assert vote['full']['owner']=='b' and vote['masked']['owner']=='a'
        assert vote['full']['without_anchor']['support']==1
        public = owner_probe.export(vote)
        assert public['mixed_groups']==public['conflict_groups']==1


def test_charged_modes_match_both_paired_paths():
    from stash_ai.recognition.paired_consumers import comparisons, diagnostics
    refs = [ref(i) for i in range(1,21)]
    bank = SimpleNamespace(modes={'a':[refs]},settings=settings)
    prepared, cache = {}, {}
    with comparisons(12000) as counts:
        for i in range(300):
            q = ref(i+21)
            with diagnostics():
                owner_probe.challenge(q,q['_paired_input'],bank)
            paired_body_banks.rank(q,bank,prepared,mode_cache=cache)
    assert counts=={'decision':12000, 'audit':12000}
