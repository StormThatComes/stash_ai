"""One query-only addition can explain a box conflict but never corroborate a core."""
import json

import pytest

from tests.test_foreground_identity import sample, trial, change


def pair():
    items = [sample(0, score=.42), sample(1, score=.42), sample(0, name='extra', person=None, score=.1)]
    for i, (row, d) in enumerate(items):
        g = json.loads(row['geometry'])
        g['bounds'] = g['pose_refinement']['bounds'] = [0 if i < 2 else 240, 20, 480, 420]
        g['pose_refinement'].update(separated=True, support_indices=[0, 1, 2, 3, 4, 5, 6, 11, 12])
        if i == 2:
            g['pose_refinement']['rf_additional_score'] = .6
            change(row, query_only=True, query_only_reason='contact_pose_recovered')
            d.update(status='withheld', reason='body_anchor_quality')
        row['geometry'] = json.dumps(g)
        change(row, source_gap=False, border_edges=0, mask_overlap_peak=0.,
               overlap_basis = 'mask', box_overlap=.05 if i == 1 else .5)
    return items


def test_disjoint_recovered_rival_explains_only_box_crowding():
    got = trial(pair(), record={'separated_peers': {'r0': 'extra'}})
    for k in ('r0', 'r1'):
        assert got[k]['status'] == 'accepted'
        assert got[k]['reason'] == 'mask_group_confirmed'
        assert got[k]['role'] == 'auxiliary' and got[k]['reference_scope'] == 'scene'
        assert got[k]['mask_group']['witness_ids'] == ['r0', 'r1']
        assert got[k]['mask_group']['excluded_peer'] == 'extra'
    assert got['extra']['status'] == 'withheld' and not got['extra']['person']
    from stash_ai.recognition.assignment_explanation import terminal_body_evidence
    metrics, refs = terminal_body_evidence(got['r0'])
    assert metrics['mask_minimum'] == pytest.approx(.42)
    assert [r['label'] for r in refs if r['observation'] == 'extra'] == [
        'Disjoint recovered mask (excluded)']


@pytest.mark.parametrize('bad', ['known', 'assigned', 'repeated', 'weak', 'rival', 'face', 'gap', 'clean',
                                 'no_mask', 'support', 'joint', 'peer_face', 'both', 'crowd'])
def test_unproven_pair_keeps_its_pending_state(bad):
    items = pair()
    (a,_),(b,_),(r, d)=items
    record = {'separated_peers':{'r0': 'extra'}}
    if bad == 'known':
        change(r, query_only_reason='other')
    elif bad == 'assigned':
        d.update(person='another', status='accepted')
    elif bad == 'repeated':
        change(b, pixel_digest='r0')
    elif bad == 'weak':
        a['score'] = .35
    elif bad == 'rival':
        b['scores'] = {'extra': .41}
    elif bad == 'face':
        a['face_person'] = 'other'
    elif bad == 'gap':
        change(a, source_gap=True)
    elif bad == 'clean':
        change(b, box_overlap=.5)
    elif bad == 'no_mask':
        record = {}
    elif bad == 'joint':
        q = json.loads(a['quality'])['quality']['contact_review']
        change(a, contact_review=dict(q, peer_only_joints=[6]))
    elif bad == 'peer_face':
        r['face_person'] = 'other'
    elif bad == 'both':
        change(b, query_only=True)
    elif bad == 'crowd':
        items.append(sample(1, name='x', score=.415, person='another'))
    got = trial(items, record=record, contact_birth_support=3 if bad == 'support' else 2)
    assert got['r0']['status'] != 'accepted' and got['r1']['status'] != 'accepted'


@pytest.mark.parametrize('failure', [None, 'missing', 'uncertain_overlap', 'foreign', 'duplicate', 'claimed', 'second_box'])
def test_current_masks_and_the_actual_source_of_peak_overlap(monkeypatch, failure):
    from stash_ai.recognition import foreground_cut_contact as cut
    rows = [r for r, d in pair()]
    if failure == 'uncertain_overlap':
        change(rows[0], overlap_basis='mixed')
    if failure == 'foreign':
        change(rows[0], box_overlap=.8)
    if failure == 'duplicate':
        rows.append(dict(rows[2], id='extra2'))
    if failure == 'second_box':
        rows.append(dict(rows[0], id='another_box'))
    if failure == 'claimed':
        rows[2]['face_person'] = 'p'
    monkeypatch.setattr(cut, 'separated', lambda *args:failure != 'missing')
    assert cut.collect_separated(object(), rows, 2000000) == ({} if failure else {'r0': 'extra'})


@pytest.mark.parametrize('bad', [None, 'unverified', 'claimed', 'mismatch', 'transitive',
                                 'query', 'assigned', 'missing', 'other', 'same', 'weak'])
def test_local_pair_can_only_support_a_complete_direct_triad(bad):
    from tests.test_foreground_partners import context
    from stash_ai.recognition.foreground_triad import triads
    items = pair()
    got = trial(items, record={'separated_peers': {'r0': 'extra'}})
    items = [(row, json.loads(json.dumps(got[row['id']]))) for row, _ in items]
    items.append(sample(2))
    for r, d in items:
        r.update(seconds=1. + 4*r['cue'], role=d['role'])
        change(r, frame_signature='25'*48)
    first, second, peer, query = items
    first[0]['scores'] = dict(r1=.43, r2=.53)
    query[0]['scores'] = dict(r1=.30 if bad == 'weak' else .33)
    query[1].update(status='provisional', person='own', reason='body_scene_core')
    change(query[0], source_gap=False, border_edges=0, mask_overlap_peak=0.)
    ref = json.loads(query[0]['geometry'])
    ref['pose_refinement']['support_indices'] = [0, 1, 2, 3, 4, 5, 6, 11, 12]
    query[0].update(geometry=json.dumps(ref))
    if bad == 'unverified':
        second[1].pop('mask_group')
    elif bad == 'claimed':
        peer[0]['face_person'] = 'other'
    elif bad == 'mismatch':
        second[1]['mask_group']['witness_ids'][0] = 'r2'
    elif bad == 'transitive':
        first[1]['reason'] = 'mask_core_query'
    elif bad == 'query':
        query[1]['reason'] = 'mask_group_confirmed'
    elif bad == 'assigned':
        peer[1].update(status='accepted', person='other')
    elif bad == 'missing':
        items.remove(peer)
    elif bad == 'other':
        change(peer[0], query_only_reason='other')
    scene = context(items, 3 if bad == 'same' else 2)
    for r, d in items:
        r['selected'] = r is query[0]
    assert bool(list(triads(scene))) == (bad is None)
