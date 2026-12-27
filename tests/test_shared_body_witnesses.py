"""An unconfirmed simultaneous peer cannot donate a second body vote."""
import json
from types import SimpleNamespace

import pytest

from stash_ai.recognition.body_guards import resolve_claims
from tests.test_anonymous_rivals import settings
from tests.test_foreground_identity import sample, change


@pytest.mark.parametrize('reverse', [True, False])
@pytest.mark.parametrize('bad', [
    None, 'duplicate', 'face', 'rival', 'incomplete', 'different', 'weak',
    'defaults', 'same_box', 'bad_mask', 'anchor', 'third', 'tied', 'invalid', 'contested',
])
def test_scene_claim_competes_against_the_entire_same_core(reverse, bad):
    cfg = settings()
    cfg.update(ambiguity_margin=.009)
    if bad == 'defaults':
        cfg.update(match_threshold=.36, cohesion_threshold=.315)
    config = SimpleNamespace(data=dict(sapiensid=dict(identities=cfg),
                        recognition=dict(match_threshold=.3, cooccurrence_merge_threshold=.4)))
    witnesses = [sample(i) for i in [0,2,3,4]]
    for r, d in witnesses:
        r['_vector'] = r['id']
        d.update(reason='body_scene_core', role='anchor', status='accepted')
    ids = [r['id'] for r, _ in witnesses]
    if bad == 'anchor':
        witnesses[-1][1]['status'] = 'provisional'
    first, a = sample(1, name='strong')
    first['_vector'] = 'strong'
    second, b = sample(1, name='other')
    second['_vector'] = 'other'
    if bad != 'same_box':
        g = json.loads(second['geometry'])
        g['bounds'] = g['pose_refinement']['bounds'] = [430, 80, 625, 460]
        second['geometry'] = json.dumps(g)
    a.update(reason='scene_body_attachment', status='accepted', score=.95,
             runner=.09 if bad != 'rival' else .94, witness_ids=ids[:2])
    b.update(reason='body_core_attachment', status='accepted', minimum=.11, score=.13,
             reference_count=len(ids), witness_ids=ids)
    if bad == 'duplicate':
        change(first, pixel_digest=ids[-1])
    if bad == 'face':
        second['_face_vector'] = [1]
    if bad == 'bad_mask':
        change(second, contact_review={})
    if bad == 'incomplete':
        b['reference_count'] += 1
    if bad == 'different':
        a['witness_ids'] = ['unrelated', ids[0]]
    def similarity(x, y):
        if ids[-1] in (x,y):
            if bad == 'weak':
                return .6
            if bad == 'invalid':
                return float('nan')
        return .95 if 'strong' in (x,y) or bad == 'tied' else .13
    items = witnesses + [(first,a),(second,b)]
    if bad == 'contested':
        items.insert(0, sample(4, name='contested'))
    if bad == 'third':
        items.append(sample(1, name='third'))
    if reverse:
        items.reverse()
    resolve_claims([r for r,d in items], {r['id']:d for r,d in items}, config,
                   scores=SimpleNamespace(face_similarity=similarity))
    assert a['status'] == ('withheld' if bad else 'accepted')
    assert b['status'] == 'withheld'
    assert b['reason'] == 'body_copresence_conflict'
    assert b['previous_attempts'][-1]['reason'] == 'body_core_attachment'
    if not bad:
        assert a['person'] == 'p'
        assert a['claim_check']['witness_ids'] == ids
        assert a['claim_check']['minimum'] == .95
        assert b['claim_check']['maximum_rival'] == .13


def test_inspect_names_the_actual_common_anchor_comparisons():
    from stash_ai.recognition.assignment_explanation import terminal_body_evidence
    proof = dict(reason='scene_body_attachment', witness_ids=['a', 'b'],
                 claim_check=dict(minimum=.92, maximum_rival=.13,
                                  required_margin=.2, witness_ids=['a','b','c','d']))
    metrics, refs = terminal_body_evidence(proof)
    assert metrics['claim_minimum'] == .92
    assert metrics['claim_maximum_rival'] == .13
    assert metrics['claim_required_margin'] == .2
    assert sorted(r['observation'] for r in refs) == ['a','b','c','d']


@pytest.mark.parametrize('reason', ['scene_body_attachment', 'body_copresence_conflict'])
def test_final_inspect_trace_keeps_only_recorded_competition_bounds(reason):
    from stash_ai.recognition.assignment_explanation import body
    accepted = reason == 'scene_body_attachment'
    proof = dict(reason=reason, witness_ids=['a', 'b'])
    options = dict(linked_face=None, role='auxiliary' if accepted else None,
                   status='accepted' if accepted else 'withheld',
                   policy='recorded', current=True, merges={}, target='p' if accepted else None)
    old = body(proof, **options)['decisions'][0]
    assert 'claim_minimum' not in old['metrics']
    proof['claim_check'] = dict(minimum=.92, maximum_rival=.13, required_margin=.2,
                                witness_ids=['a', 'b', 'c', 'd'], unrelated=19)
    final = body(proof, **options)['decisions'][0]
    assert {k: v for k, v in final['metrics'].items() if k.startswith('claim_')} == {
        'claim_minimum': .92, 'claim_maximum_rival': .13, 'claim_required_margin': .2}
    assert sorted(r['observation'] for r in final['references']) == ['a', 'b', 'c', 'd']
