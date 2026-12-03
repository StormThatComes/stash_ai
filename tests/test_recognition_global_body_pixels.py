import math
import uuid
from contextlib import nullcontext

import pytest

from stash_ai.recognition import derived_cache, paged_references, run_cache, solver_shared
from stash_ai.recognition.body_global import _report
from stash_ai.recognition.body_global_search import Evidence, exact_pairs
from stash_ai.recognition.body_parallel import comparisons
from stash_ai.recognition.compute import compute_scope
from stash_ai.recognition.database import FaceDatabase
from tests.test_recognition_body_global import configured
from tests.test_recognition_body_identity import rebuild, scene


def evidence(db, config, cache_bytes=16 << 20):
    stats = dict(candidate_pairs=1, embedding_reads=0, body_witness_comparisons=0,
                 face_witness_comparisons=0, score_cache_hits=0)
    return Evidence(db, config, cache_bytes, stats)


def addresses(ids, pixels, domains=None):
    domains = domains or ['full'] * len(ids)
    return [dict(id=oid, pixel_digest=crop, embedding_foreground=domain)
            for oid, crop, domain in zip(ids, pixels, domains, strict=True)]


@pytest.mark.parametrize('workers,penalty,paged,cache_bytes', [
    (1, 0., False, 16 << 20), (4, 0., False, 16 << 20),
    (1, 0., True, 0), (4, .25, True, 0), (1, .25, False, 16 << 20),
])
def test_full_core_votes_and_vetoes_on_both_sides(tmp_path, monkeypatch, workers, penalty, paged, cache_bytes):
    monkeypatch.setattr('stash_ai.recognition.compute.available_cpus', lambda: 8)
    config = configured(tmp_path)
    config.data['execution'].update(rebuild_workers=workers, rebuild_storage='disk')
    config.data['sapiensid']['identities']['mixed_mask_score_penalty'] = penalty
    with FaceDatabase(config.database) as state:
        db = state.connection
        _, a = scene(db, config, '1', vectors=[[1,0],[1,0],[1,0],[0,1],[-1,0],[1,0]])
        _, b = scene(db, config, '2', vectors=[[1,0],[1,0],[0,1]])
        left = addresses(a, ['a', 'b', 'a', None, 'a', None], ['full']*4+['masked','full'])
        del left[-1]['pixel_digest']
        right = addresses(b, ['c', 'd', 'c'])
        with (paged_references.scope(config) if paged else nullcontext()), compute_scope(config) as pool:
            if paged:
                left, right = paged_references.rows(left), paged_references.rows(right)
            proof = evidence(db, config, cache_bytes)
            request = (None, left, right, 'body')
            assert list(comparisons(proof, [request])) == [(None, (.75, -1.-penalty))]
            assert proof.stats['body_witness_comparisons'] == len(a)*len(b)
            if workers > 1:
                assert pool.submitted == 1


@pytest.mark.parametrize('compact', [False, True])
def test_exact_threshold_and_duplicate_domain_veto(tmp_path, compact):
    config = configured(tmp_path)
    settings = config.data['sapiensid']['global_matching']
    settings.update(min_support=1, cohesion_threshold=.74)
    with FaceDatabase(config.database) as state:
        db = state.connection
        _, a = scene(db, config, '1', vectors=[[1,0]]*3)
        _, b = scene(db, config, '2', vectors=[[1,0]])
        left = addresses(a, ['a','b','a'], ['full','masked','masked'])
        right = addresses(b, ['c'])
        config.data['sapiensid']['identities']['mixed_mask_score_penalty'] = .25
        bank = {key: dict(refs=rows[:1], cores=[rows], faces=[], support=2, cues=set(), missing_original=False)
                for key, rows in [('left', left), ('right', right)]}
        def pair():
            return next(exact_pairs([('left','right')], bank, config, evidence(db,config), compact=compact))
        for threshold, blocks in [(math.nextafter(.875,0),False), (.875,False), (math.nextafter(.875,1),True)]:
            settings['match_threshold'] = threshold
            result = pair()
            assert result['score'] == 1.
            assert result['minimum'] == .75
            assert ('body_cohesion' in result['blockers']) == blocks
        # The masked copy is now the only lower score. It cannot add a vote,
        # but the same-feature, different-domain observation must still veto.
        left[1]['embedding_foreground'] = 'full'
        settings.update(match_threshold=1., cohesion_threshold=math.nextafter(.75,1))
        assert pair()['blockers'] == ['body_cohesion']


@pytest.mark.parametrize('layer', ['ram', 'shared', 'durable'])
def test_weight_pattern_is_part_of_every_exact_numerical_cache(tmp_path, layer):
    config = configured(tmp_path)
    config.data['sapiensid']['identities']['mixed_mask_score_penalty'] = 0.
    with FaceDatabase(config.database) as state:
        db = state.connection
        _, a = scene(db, config, '1', vectors=[[1,0],[0,1]]*8)
        _, b = scene(db, config, '2', vectors=[[1,0]]*16)
        unique = addresses(a, a)
        repeated = addresses(a, [oid if i%2==0 else 'copied' for i,oid in enumerate(a)])
        right = addresses(b, b)
        shared_dir = tmp_path/'shared'
        if layer == 'shared':
            solver_shared.Arrays.prepare(shared_dir)
        contexts = dict(ram=lambda: run_cache.scope(config),
                        shared=lambda: solver_shared.scope(shared_dir,8 << 20),
                        durable=lambda: derived_cache.scope(state,config))
        def score(rows):
            proof = evidence(db, config)
            value = proof.compare(rows, right)
            return value, proof.stats['body_witness_comparisons']
        with contexts[layer]():
            for rows, expected, work in [(unique,.5,256), (repeated,8/9,256),
                                         (unique,.5,0), (repeated,8/9,0)]:
                result, counts = score(rows)
                assert result == (expected,0.)
                assert counts == work
            # Raw and domain-adjusted results must coexist in all cache layers.
            config.data['sapiensid']['identities']['mixed_mask_score_penalty'] = .25
            for row in right:
                row['embedding_foreground'] = 'masked'
            result, counts = score(repeated)
            assert result == (8/9-.25, -.25)
            assert counts == 16*16
            assert score(repeated) == (result, 0)
            right[0]['embedding_foreground'] = None
            changed, counts = score(repeated)
            assert changed == (8/9 - .25 * 15/16, -.25)
            assert counts == 16*16
            config.data['sapiensid']['identities']['mixed_mask_score_penalty'] = .125
            changed, counts = score(repeated)
            assert changed == (8/9 - .125 * 15/16, -.125)
            assert counts == 16*16


@pytest.mark.parametrize('cosines,copy,joined', [
    ([.17,.17,.09], 2, True), ([.22,.14,.14,.04], 0, False),
])
def test_copy_preserves_global_decisions_and_common_assignments(tmp_path, cosines, copy, joined):
    from stash_ai.recognition.body_global_banks import banks
    common = []
    for duplicate in [False, True]:
        folder = tmp_path/str(duplicate)
        folder.mkdir()
        config = configured(folder)
        config.data['sapiensid']['global_matching'].update(match_threshold=.136016, cohesion_threshold=.027634,
                                                           max_references=3)
        with FaceDatabase(config.database) as state:
            db = state.connection
            db.execute("UPDATE metadata SET value=? WHERE key='installation'", (str(uuid.UUID(int=7)),))
            values = cosines + ([cosines[copy]] if duplicate else [])
            left, a = scene(db, config, '1', vectors=[[v,math.sqrt(1-v*v)] for v in values])
            right, b = scene(db, config, '2', vectors=[[1,0]]*(3+duplicate))
            if duplicate:
                for original, copied in [(a[copy], a[-1]), (b[0], b[-1])]:
                    db.execute('UPDATE body_observations SET quality=(SELECT quality FROM body_observations WHERE id=?) '
                               'WHERE id=?', (original, copied))
            db.commit()
            selected = [left, right]
            for item in selected:
                rebuild(state,[item],config,{item['scan']:[]})
            catalogue = banks(db,config,'scope','ns')
            a_core, b_core = [owner['cores'][0] for owner in catalogue.values()]
            mean, minimum = evidence(db,config).compare(a_core,b_core)
            for compact in [False, True]:
                result = _report(db,config,'scope','ns',compact=compact)
                assert ('body_cohesion' not in result['pairs'][0]['blockers']) == joined
            def memberships():
                rebuild(state,selected,config,{item['scan']:[] for item in selected})
                return dict(db.execute("SELECT observation,person FROM body_members WHERE status='accepted'"))
            assigned = memberships()
            assert assigned == memberships()
            assert len(assigned) == len(a)+len(b)
            assert (assigned[a[0]] == assigned[b[0]]) == joined
            common.append((mean,minimum,{i:assigned[i] for i in a[:len(cosines)] + b[:3]}))
    assert common[0] == common[1]


def test_paged_vote_scan_and_masks_respect_separate_limits(tmp_path, monkeypatch):
    from stash_ai.recognition.resource_errors import ResourceLimit
    from stash_ai.runtime.cancellation import Cancellation, Cancelled, use
    config = configured(tmp_path)
    config.data['execution']['rebuild_storage'] = 'disk'
    config.data['sapiensid']['execution']['reference_bytes'] = 4096
    with paged_references.scope(config):
        left = [dict(id='left')]
        records = paged_references.rows(dict(id=str(i), pixel_digest=str(i%1024)) for i in range(1025))
        proof = evidence(None, config, 0)
        with proof.votes(left, records, 'body') as (_, weights):
            assert weights == bytes([1])*1024 + bytes([0])
        proof.reference_limit = 1024
        with pytest.raises(ResourceLimit, match='global-body-pixel-votes'):
            with proof.votes(left, records, 'body'):
                pytest.fail('oversized masks admitted')
        token = Cancellation()
        with use(token):
            token.cancel()
            with pytest.raises(Cancelled):
                with proof.votes(left, records, 'body'):
                    pytest.fail('cancelled vote scan admitted')
        # Reject oversized work before reading pixels, embeddings or making a
        # publication. The existing transaction can be retried with more budget.
        proof.limit = 1024
        monkeypatch.setattr(records, 'duplicate_body_pixels', lambda: pytest.fail('scanned over-budget core'))
        with pytest.raises(ResourceLimit, match='max_witness_comparisons'):
            proof.compare(left, records)
        assert proof.stats['embedding_reads'] == proof.stats['body_witness_comparisons'] == 0


def test_compact_certificate_reports_adjusted_veto_from_copy(tmp_path):
    from stash_ai.recognition.body_certificates import contradiction
    config = configured(tmp_path)
    config.data['sapiensid']['identities']['mixed_mask_score_penalty'] = .25
    with FaceDatabase(config.database) as state:
        db = state.connection
        _, a = scene(db, config, '1', vectors=[[1,0]]*7+[[-1,0]])
        _, b = scene(db, config, '2', vectors=[[1,0]]*8)
        left = addresses(a, [*a[:7],a[0]], ['full']*7+['masked'])
        right = addresses(b, b)
        proof = evidence(db,config)
        assert proof.compare(left,right) == (1.,-1.25)
        assert contradiction(proof,left,right,.5,'body') == -1.25
        assert proof.stats['rejection_certificates'] == 1


def test_parallel_reuses_existing_scalar_proof_above_small_bank_cutoff(tmp_path, monkeypatch):
    monkeypatch.setattr('stash_ai.recognition.compute.available_cpus', lambda: 8)
    config = configured(tmp_path)
    config.data['execution'].update(rebuild_workers=4, rebuild_queue_bytes=128 << 20)
    config.data['sapiensid']['execution']['max_witness_comparisons'] = 65*65
    with FaceDatabase(config.database) as state:
        db = state.connection
        _, a = scene(db, config, '1', vectors=[[1,0]]*65)
        _, b = scene(db, config, '2', vectors=[[1,0]]*65)
        left, right = addresses(a, a), addresses(b, b)
        proof = evidence(db, config)
        assert proof.compare(left,right) == (1.,1.)
        with compute_scope(config) as pool:
            assert list(comparisons(proof, [(None,left,right,'body')])) == [(None,(1.,1.))]
            assert not pool.submitted
        assert proof.stats['body_witness_comparisons'] == 65*65
