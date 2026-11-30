import json
from types import SimpleNamespace
import numpy as np
import pytest
from stash_ai.recognition.config import defaults
from stash_ai.recognition.body_identity import Scores
from stash_ai.recognition.body_numeric import body_similarity, vector_digest


def settings():return SimpleNamespace(data=defaults())


def row(i,masked):
    return dict(id=str(i),_vector=np.frombuffer(np.array([1.,0.],np.float32).tobytes(),np.float32),
                quality=json.dumps({'quality':{'embedding_foreground':masked}}))


def witness(oid, vector, domain, pixel=None):
    quality = dict(embedding_foreground=domain)
    if pixel is not None:
        quality['pixel_digest'] = pixel
    vector = np.frombuffer(np.asarray(vector, dtype='<f4').tobytes(), dtype='<f4')
    return dict(id=oid, _vector=vector, quality=json.dumps(dict(quality=quality)))


@pytest.mark.parametrize('penalty', [0., .1])
def test_every_distinct_feature_can_veto_but_only_first_pixels_count_in_mean(penalty):
    config = settings()
    config.data['sapiensid']['identities']['mixed_mask_score_penalty'] = penalty
    scores = Scores(config)
    y = .75**.5
    left = [witness('a', [1, 0], 'full', 'L'), witness('b', [.5, y], 'full', 'L'),
            witness('c', [1, 0], None), witness('d', [.8, .6], None)]
    right = [witness('e', [1, 0], 'full', 'R'), witness('f', [.5, -y], 'masked', 'R')]
    expected_mean = sum(float(row['_vector'][0]) for row in [left[0], left[2], left[3]]) / 3
    expected_minimum = float(left[1]['_vector'] @ right[1]['_vector']) - penalty
    assert scores.compare(left, right) == (expected_mean, expected_minimum)
    assert scores.compare(right, left) == (expected_mean, expected_minimum)
    assert scores.compare_query(left[1], iter(right)) == (.5, expected_minimum)


def test_repeated_identical_vectors_keep_domain_veto_and_first_pixels():
    config = settings()
    config.data['sapiensid']['identities']['mixed_mask_score_penalty'] = .1
    scores = Scores(config)
    query = witness('query', [1, 0], 'full')
    first = witness('a', [1, 0], 'full', 'same')
    masked = witness('b', [1, 0], 'masked', 'same')
    assert scores.compare([query], [first, masked]) == (1., .9)
    assert scores.compare([query], [masked, first]) == (.9, .9)
    assert scores.count == 1


def test_masks_do_not_expand_equal_pixel_and_feature_pairs(monkeypatch):
    config = settings()
    config.data['sapiensid']['identities']['mixed_mask_score_penalty'] = .1
    scores = Scores(config)
    calls = 0
    measure = scores.face_similarity

    def count_pairs(left, right):
        nonlocal calls
        calls += 1
        return measure(left, right)

    monkeypatch.setattr(scores, 'face_similarity', count_pairs)
    left = [witness('a', [1, 0], 'full', 'same-left')] * 256
    right = [witness('b', [1, 0], 'masked', 'same-right')] * 256
    assert scores.compare(left, right) == (.9, .9)
    assert calls == 1


def test_exact_replicas_do_not_spend_more_comparisons_after_cache_eviction():
    from stash_ai.recognition.resource_errors import ResourceLimit
    config = settings()
    config.data['sapiensid']['identities']['mixed_mask_score_penalty'] = .1
    config.data['sapiensid']['execution'].update(reference_bytes=65536, max_witness_comparisons=2)
    query = witness('q', [1, 0], 'full')
    originals = [witness('a', [1, 0], 'full', 'a'), witness('b', [0, 1], 'full', 'b')]
    copies = [dict(row, id='repeat-' + row['id']) for row in originals]
    for bank in (originals, originals + copies):
        scores = Scores(config)
        assert scores.compare_query(query, iter(bank)) == (.5, 0.)
        assert scores.count == 2
    conflict = witness('another-pose', [-1, 0], 'full', 'a')
    with pytest.raises(ResourceLimit):
        Scores(config).compare([query], originals + copies + [conflict])


def test_paged_unpenalized_query_preserves_grouped_rounding_at_zero():
    tiny = 2.**-54
    query = witness('q', [1, 0], None)
    bank = [witness(str(i), [x, 1 if x == tiny else 0], None)
            for i, x in enumerate([1., tiny, -1., tiny])]
    scores = Scores(settings())
    assert scores.compare([query], bank) == (0., -1.)
    assert scores.compare_query(query, iter(bank)) == (0., -1.)


def test_cancellation_is_checked_while_streaming_identical_witnesses():
    from stash_ai.runtime.cancellation import Cancellation, Cancelled, use
    config = settings()
    config.data['sapiensid']['identities']['mixed_mask_score_penalty'] = .1
    scores = Scores(config)
    query = witness('q', [1, 0], 'full')
    reference = witness('r', [1, 0], 'masked', 'same')
    token = Cancellation()

    def bank():
        yield reference
        token.cancel()
        yield reference

    with use(token), pytest.raises(Cancelled):
        scores.compare_query(query, bank())
    assert scores.count == 1


def test_mask_penalty_is_shared_by_banks_tracks_and_contact_proofs():
    config=settings();config.data['sapiensid']['identities']['mixed_mask_score_penalty']=.1
    scores=Scores(config);a,b=row(1,True),row(2,False)
    assert scores.compare([a],[b])==(.9,.9)
    assert body_similarity(scores,a,b)==.9
    assert scores.face_similarity(a['_vector'],b['_vector'])==1.
    assert body_similarity(scores,a,row(3,None))==1.


def test_immutable_vector_digest_is_computed_once_without_run_cache(monkeypatch):
    import stash_ai.recognition.body_numeric as numeric
    original=numeric.vector_digest;calls=[]
    monkeypatch.setattr(numeric,'vector_digest',lambda a:(calls.append(a),original(a))[1])
    scores=Scores(settings());a,b=row(1,True),row(2,False)
    for _ in range(10):scores.face_similarity(a['_vector'],b['_vector'])
    assert len(calls)==2


def test_immutable_slices_do_not_alias_and_mutable_vectors_are_rehashed():
    from stash_ai.recognition.run_cache import scope
    source=np.frombuffer(np.arange(8,dtype=np.float32).tobytes(),np.float32)
    with scope(settings()):
        assert vector_digest(source[:4])!=vector_digest(source[4:])
        mutable=source.copy();first=vector_digest(mutable);mutable[0]=10
        assert vector_digest(mutable)!=first
