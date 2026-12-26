import json
from types import SimpleNamespace

import pytest

from stash_ai.recognition.body_identity import defaults
from stash_ai.recognition.foreground_identity import reconcile


def sample(cue, *, person='p', name=None, score=.8):
    oid = name or f'r{cue}'
    review = dict(stages=dict(validated=True, final_mask=True), signals=[],
                  peer_head_hits=0, peer_only_joints=[], peers={'max_peer_core_hits': 0})
    quality = dict(pixel_digest=oid, frame_size=[640, 480], contact_review=review,
                   detected_people=2, overlap=0., box_overlap=.45 if cue == 0 else .05)
    bounds = [80, 80, 410, 460]
    ref = dict(bounds=bounds, mask_valid=True, mask_pixels=50000, support_indices=[0, 1, 5, 6, 11])
    r = dict(id=oid, cue=cue, scan='scene', seconds=float(cue), score=score,
             geometry=json.dumps(dict(bounds=bounds, pose_refinement=ref)),
             quality=json.dumps(dict(quality=quality)))
    d = dict(person=person, role='auxiliary', status='provisional', reason='contact_birth_pending')
    return r, d


def trial(items, *, record=None, **overrides):
    cfg = dict(defaults(), defer_contact_births=True, tracklet_matching=True, body_first_matching=True,
               scene_bonus_mode='evidence', scene_match_bonus=.09, min_support=2, min_appearance_distance=0,
               match_threshold=.36, cohesion_threshold=.315, ambiguity_margin=.01)
    cfg.update(overrides)
    rows = [r for r, _ in items]
    decisions = {r['id']: d for r, d in items}
    def compare(row, witnesses):
        other, = witnesses
        value = row.get('scores', {}).get(other['id'], other.get('scores', {}).get(
            row['id'], min(row['score'], other['score'])))
        return value, value
    scores = SimpleNamespace(compare_query=compare, face_similarity=lambda a, b: min(a, b))
    reconcile(rows, decisions, cfg, scores, SimpleNamespace(allows=lambda *args: True, floor=.3), record or {})
    return decisions


def change(row, **fields):
    payload = json.loads(row['quality'])
    payload['quality'].update(fields)
    row['quality'] = json.dumps(payload)


def test_coherent_mask_group_is_scene_only():
    result = trial([sample(0), sample(1), sample(3)])
    for d in result.values():
        assert d['status'] == 'accepted' and d['role'] == 'auxiliary'
        assert d['reference_scope'] == 'scene' and d['mask_group']['minimum'] == .8
        assert d['previous_attempts'][-1]['reason'] == 'contact_birth_pending'


@pytest.mark.parametrize('bad', ['rival', 'mask', 'query', 'core', 'duplicate', 'weak', 'support', 'conflict'])
def test_local_acceptance_requires_every_mask_and_no_competing_subject(bad):
    items = [sample(0), sample(1), sample(3)]
    r, d = items[-1]
    if bad == 'rival':
        items.append(sample(0, person='other', name='co-visible'))
    if bad == 'mask':
        change(r, contact_review={})
    if bad == 'query':
        change(r, query_only=True)
    if bad == 'core':
        review = json.loads(r['quality'])['quality']['contact_review']
        review['peers']['max_peer_core_hits'] = 2
        change(r, contact_review=review)
    if bad == 'duplicate':
        change(r, pixel_digest='r0')
    if bad == 'weak':
        r['score'] = .37
    if bad == 'support':
        items.pop()
    if bad == 'conflict':
        d['view_exclusion'] = {'reason': 'unstable'}
    result = trial(items)
    assert all(d['status'] == 'provisional' for d in result.values())


def lone(cue, **kwargs):
    r, d = sample(cue, person='loose', score=.29, **kwargs)
    d.update(reason='body_scene_core', independent_support=1, role='anchor')
    return r, d


def test_isolated_view_between_independent_endpoints_can_only_attach():
    items = [sample(0), sample(1), lone(3), sample(4)]
    result = trial(items[::-1])
    d = result['r3']
    assert d['reason'] == 'mask_bracket_attachment' and d['person'] == 'p'
    assert d['reference_scope'] == 'scene' and d['role'] == 'auxiliary'
    assert d['mask_bracket']['witness_ids'] == ['r1', 'r4']
    assert d['previous_attempts'][-1]['person'] == 'loose'


@pytest.mark.parametrize('bad', ['outside', 'rival', 'weak', 'repeat', 'disabled', 'width'])
def test_unproven_bracket_keeps_original_decision(bad):
    row, d = lone(5 if bad == 'outside' else 3)
    items = [sample(0), sample(1), (row, d), sample(4)]
    if bad == 'rival':
        items.append(sample(3, person='other', name='co-visible', score=.28))
    if bad == 'weak':
        row['scores'] = {'r1': .1, 'r4': .55}
    if bad == 'repeat':
        change(row, pixel_digest='r4')
    if bad == 'width':
        change(row, frame_size=[320, 240])
    trial(items, scene_match_bonus=0 if bad == 'disabled' else .09)
    assert d['person'] == 'loose' and d['reason'] == 'body_scene_core'


def test_unbound_face_may_query_but_never_override_measured_ownership():
    for owner in ('rival', None):
        row, d = lone(3)
        row.update(face_person=owner, _face_vector=object())
        trial([sample(0), sample(1), (row, d), sample(4)])
        assert d['person'] == ('loose' if owner else 'p')


def separated(row, shot=1):
    g = json.loads(row['geometry'])
    g['pose_refinement']['separated'] = True
    row['geometry'] = json.dumps(g)
    change(row, view_shot=shot)


@pytest.mark.parametrize('bad', [None, 'rival', 'weak', 'conflict', 'cut', 'mixed', 'miss', 'occupied'])
def test_small_core_needs_a_bound_independent_and_uncontested_neighbour(bad):
    items = [sample(0), sample(1), sample(2), sample(3, person='pending')]
    refs = ['r0', 'r1']
    for r, d in items[:2]:
        d.update(status='accepted', role='anchor', reason='body_scene_core')
    peer, previous = items[2]
    previous.update(status='accepted', reason='body_core_attachment', witness_ids=refs)
    current, d = items[3]
    separated(current)
    separated(peer, shot=2 if bad == 'cut' else 1)
    d.update(reason='small_core_pending', candidate_owner='p', two_anchor_review={'independent': True},
             small_core=dict(continuous=True, face_conflict=bad == 'conflict',
                             scores=[.55, .28 if bad == 'weak' else .34]),
             previous_attempts=[dict(reason='body_core_attachment', person='p', witness_ids=refs)])
    if bad == 'mixed':
        change(peer, query_only=True)
    if bad == 'miss':
        previous['witness_ids'] = ['r0', 'unknown']
    if bad in ('occupied', 'rival'):
        items.append(sample(3, person='p' if bad == 'occupied' else 'other',
                            name='extra', score=.05 if bad == 'occupied' else .81))
    trial(items)
    assert d['person'] == ('p' if bad is None else 'pending')
    if not bad:
        assert d['role'] == 'auxiliary' and d['mask_continuity']['adjacent'] == 'r2'


def paired_turn():
    items = [sample(0), sample(1, person='left'), sample(2, person='right'),
             sample(3, person='right'), sample(1, name='b1', person='b'),
             sample(3, name='b3', person='b')]
    items[0][1].update(status='withheld', person=None, reason='body_anchor_keypoint_rules')
    items[1][1].update(reason='body_scene_core', independent_support=1)
    for r, d in items:
        separated(r, 2 if r['cue'] >= 2 else 0)
        change(r, mask_overlap_peak=0.)
        r['score'] = .05
        if d['person'] == 'b':
            r['face_person'] = 'b'
            d.update(status='accepted', reason='measured_face_association')
    items[1][0]['scores'] = dict(r0=.7, r3=.25)
    items[3][0]['scores'] = dict(r2=.60)
    items[4][0]['scores'] = dict(b3=.65)
    return items


@pytest.mark.parametrize('bad', [None, 'swap', 'weak', 'repeat', 'occluded', 'unbound', 'claimed',
                                 'overlap', 'disabled', 'support', 'competing'])
def test_change_of_view_needs_two_local_pairs_and_one_stable_partner(bad):
    items = paired_turn()
    if bad == 'swap':
        items[1][0]['scores']['b3'] = .32
    if bad == 'weak':
        items[3][0]['scores']['r2'] = .33
    if bad == 'repeat':
        change(items[0][0], pixel_digest='r3')
    if bad == 'occluded':
        change(items[1][0], contact_review={})
    if bad == 'unbound':
        for r, _ in items[4:]:
            r.pop('face_person')
    if bad == 'claimed':
        items[0][0]['face_person'] = 'other'
    if bad == 'overlap':
        change(items[3][0], mask_overlap_peak=.08)
    if bad == 'competing':
        items.append(sample(2, name='third', person='other'))
        items[3][0]['scores']['third'] = .59
    result = trial(items[::-1], turn_recovery=bad != 'disabled', min_support=5 if bad == 'support' else 2)
    if bad:
        assert result['r1']['person'] == 'left' and result['r0']['status'] == 'withheld'
    else:
        for i in range(4):
            d = result[f'r{i}']
            assert d['person'] == 'right' and d['reason'] == 'mask_pair_turn'
            assert d['reference_scope'] == 'scene' and d['role'] == 'auxiliary'
            assert d['mask_turn']['partner'] == 'b'
        assert result['r0']['previous_attempts'][-1]['reason'] == 'body_anchor_keypoint_rules'
    assert result['b3']['reason'] == 'measured_face_association'


def controls():
    from stash_ai.recognition.contact_face_evidence import VERSION
    items = [sample(0, person='left'), sample(1, person='right'),
             sample(0, name='b0', person='control'), sample(1, name='b1', person='control')]
    for r, d in items:
        separated(r, r['cue'])
        change(r, mask_overlap_peak=0.)
        g = json.loads(r['geometry'])
        g['pose_refinement'].update(support_indices=[0, 1, 2, 3, 5, 6, 11, 12])
        r['geometry'] = json.dumps(g)
        r['score'] = .1
        if d['person'] == 'control':
            r.update(face='f'+r['id'], _face_vector=.52)
            change(r, contact_face_evidence=dict(version=VERSION, confirmed=True, face=r['face'],
                                                reason='same_frame_head_torso'))
    items[0][0]['scores'] = dict(r1=.27)
    items[2][0]['scores'] = dict(b1=.65)
    return items


@pytest.mark.parametrize('bad', [None, 'weak', 'rival', 'face', 'third', 'duplicate',
                                 'landmark', 'support', 'missing', 'changed', 'conflict'])
def test_joint_pair_requires_distinct_foregrounds_and_a_verified_double_match(bad):
    from stash_ai.recognition.contact_face_evidence import VERSION
    items = controls()
    r = items[1][0]
    r.update(face='border', _face_vector=.16)
    peer = dict(reason='peer_mask_contact', face_edge_only=True, face_fraction=.005,
                landmark_contact=bad == 'landmark', pose_fraction=0., competing_head=bad == 'conflict')
    change(r, contact_face_evidence=dict(face='border', version=VERSION, reason='peer_mask_contact',
                                        head_error=.04, peers=[peer]))
    control = items[3][0]
    g = json.loads(control['geometry'])
    g['pose_refinement'].update(foreign_prompt_hits=1, mask_score=.95)
    control['geometry'] = json.dumps(g)
    if bad == 'weak':
        items[0][0]['scores']['r1'] = .2
    if bad == 'rival':
        items[0][0]['scores']['b1'] = .23
    if bad == 'face':
        control['_face_vector'] = .26
    if bad == 'third':
        items.append(sample(0, person='third', name='third'))
    if bad == 'duplicate':
        change(control, pixel_digest='b0')
    if bad == 'missing':
        change(control, contact_face_evidence={})
    if bad == 'changed':
        control['face'] = 'updated'
    result = trial(items[::-1], min_support=3 if bad == 'support' else 2)
    if bad:
        assert all(d['status'] == 'provisional' for d in result.values())
    else:
        assert result['r1']['person'] == 'left'
        assert result['b1']['person'] == 'control'
        assert all(d['reason'] == 'mask_pair_confirmed' and d['reference_scope'] == 'scene'
                   for d in result.values())


def crossing():
    items = [sample(0, person='solo'), sample(1, person=None), sample(2, person=None),
             sample(3, person='pair'), sample(1, person='pair', name='control')]
    for r, d in items:
        separated(r, 0)
        change(r, mask_overlap_peak=0., transition_verified=True)
        g = json.loads(r['geometry'])
        x = 485 if r['id'] == 'control' else 150 + r['cue'] * 25
        g['keypoints'] = [[x, 240]] * 17
        ref = g['pose_refinement']
        ref.update(support_indices=[0, 1, 2, 5, 6, 11], mask_score=.85)
        if not d['person']:
            d.update(status='withheld', reason='body_anchor_keypoint_rules')
            ref.update(support_indices=[5, 11, 12], foreign_prompt_hits=int(r['cue'] == 2))
        r['geometry'] = json.dumps(g)
    items[4][0].update(linked_geometry='[455,175,60,60]', face_rejected='face_visibility_unmeasurable',
                       scores={'r2': .52, 'r3': .76})
    items[1][0]['scores'] = dict(r2=.77, r3=.41)
    items[2][0]['scores'] = dict(r3=.54)
    items[0][0]['scores'] = dict(r3=.17)
    regions = {i: [[450, 160, 510, 225]] for i in (0, 2, 3)}
    return items, dict(face_regions=regions)


@pytest.mark.parametrize('bad', [None, 'cut', 'long', 'jump', 'no_other_head', 'crowd', 'motion',
                                 'root', 'claim', 'mixed', 'weak', 'support', 'repeat', 'gap', 'face'])
def test_occlusion_can_veto_the_wrong_highest_scoring_pair(bad):
    items, record = crossing()
    mid = items[2][0]
    if bad == 'cut':
        change(mid, view_shot=2)
    if bad == 'long':
        items[3][0]['seconds'] = 7.
    if bad == 'jump':
        g = json.loads(mid['geometry'])
        g['keypoints'] = [[400, 240]] * 17
        mid['geometry'] = json.dumps(g)
    if bad == 'no_other_head':
        record['face_regions'].pop(3)
    if bad == 'crowd':
        items.append(sample(2, person='outside', name='extra'))
        record['face_regions'][2].append([490, 170, 550, 240])
    if bad == 'motion':
        change(mid, transition_verified=False)
    if bad == 'root':
        record['protected_turn_owners'] = ['pair']
    if bad == 'claim':
        record['masked_face_claims'] = [(1, 'solo', 'existing')]
    if bad == 'mixed':
        change(mid, query_only=True)
    if bad == 'weak':
        mid['scores']['r3'] = .32
    if bad == 'repeat':
        change(mid, pixel_digest='r3')
    if bad == 'gap':
        change(mid, source_gap=True)
    if bad == 'face':
        mid['face_person'] = 'elsewhere'
    result = trial(items[::-1], record=record, min_support=3 if bad == 'support' else 2)
    if bad:
        assert result['r3']['person'] == 'pair' and result['r1']['status'] == 'withheld'
    else:
        for i in (0, 1, 3):
            assert result[f'r{i}']['person'] == 'solo'
            assert result[f'r{i}']['reason'] == 'mask_occlusion_path'
            assert result[f'r{i}']['reference_scope'] == 'scene'
        assert result['r2']['status'] == 'withheld'
        assert result['control']['reason'] == 'mask_separate_subject'
        assert result['control']['person'] == 'pair'
        assert result['r3']['previous_attempts'][-1]['person'] == 'pair'


@pytest.mark.parametrize('keep', [None, 'normal', 'supported', 'face', 'accepted', 'reserved',
                                  'group', 'protected', 'disabled'])
def test_close_up_alone_does_not_create_an_extra_performer(keep):
    r, d = lone(1)
    items = [(r, d)]
    g = json.loads(r['geometry'])
    if keep != 'supported':
        g['pose_refinement']['support_indices'] = [1, 5]
    r['geometry'] = json.dumps(g)
    if keep != 'normal':
        change(r, contact_review=dict(signals=['incomplete_close_view']))
    if keep == 'face':
        r['_face_vector'] = .4
    if keep == 'reserved':
        r['face_person'] = 'known'
    if keep == 'accepted':
        d['status'] = 'accepted'
    if keep == 'group':
        items.append(lone(2))
    if keep == 'protected':
        record = dict(protected_turn_owners=['loose'])
    else:
        record = {}
    trial(items, record=record, defer_contact_births=keep != 'disabled')
    if keep:
        assert d['person'] == 'loose'
    else:
        assert d['person'] is None and d['status'] == 'withheld'
        assert d['reason'] == 'incomplete_mask_singleton'
        assert d['previous_attempts'][-1]['person'] == 'loose'


@pytest.mark.parametrize('bad', [None, 'outside', 'corrupt', 'owned', 'hip', 'eyes', 'missing',
                                 'room', 'disabled', 'anchor', 'partial', 'stale', 'no_count', 'text', 'bounds'])
def test_unexplained_head_uses_real_mask_intersection_without_dropping_anchors(bad):
    import sqlite3
    import zlib
    from stash_ai.recognition.foreground_occupancy import unsupported_heads
    row, d = sample(0)
    d.update(reason='body_core_attachment', status='accepted')
    if bad == 'anchor':
        d['role'] = 'anchor'
    if bad == 'owned':
        row['face'] = 'existing'
    ids = [3, 4, 5, 6]
    if bad in ('hip', 'eyes'):
        ids.append(11 if bad == 'hip' else 1)
    bounds = [80, 90, 144, 154]
    if bad == 'bounds':
        bounds[0] = 80.5
    ref = dict(bounds=bounds, mask_valid=True, support_indices=ids, mask_pixels=700 if bad == 'stale' else 2048)
    if bad == 'no_count':
        ref.pop('mask_pixels')
    row['geometry'] = json.dumps(dict(bounds=bounds, pose_refinement=ref,
                                      mask_usage=dict(contact_confirmation=bad != 'disabled')))
    change(row, detected_people=1)
    db = sqlite3.connect(':memory:')
    try:
        db.execute('CREATE TABLE body_quality_masks (observation TEXT,mask BLOB)')
        if bad != 'missing':
            data = zlib.compress(b'\xff' * 256 + b'\x00' * 256)
            if bad == 'text':
                data = 'invalid'
            db.execute('INSERT INTO body_quality_masks VALUES (?,?)', ('r0', data[:4] if bad == 'corrupt' else data))
        y = 122 if bad == 'outside' else 110 if bad == 'partial' else 90
        proof = unsupported_heads(db, [row], {0: [[80, y, 110, y+30]]}, 10 if bad == 'room' else 16384)
    finally:
        db.close()
    trial([(row, d)], record={'unsupported_heads': proof})
    if bad:
        assert d['status'] == 'accepted'
    else:
        assert d['person'] is None and d['reason'] == 'mask_unexplained_head'
        assert d['unexplained_face_fraction'] == 1.
        assert d['previous_attempts'][-1]['reason'] == 'body_core_attachment'


@pytest.mark.parametrize('bad', [None, 'partner', 'low', 'landmark', 'support', 'strict', 'same',
                                 'reused', 'wrong', 'disabled', 'competitor', 'conflict'])
def test_only_independent_strict_faces_can_settle_peer_mask_contact(bad):
    from stash_ai.recognition.contact_face_evidence import VERSION
    items = []
    for i in [1, 3]:
        r, d = sample(i, person=None)
        r.update(face=f'f{i}', face_anchor=True, face_person='known', _face_vector=.46)
        d.update(status='withheld', reason='unconfirmed_contact_face')
        g = json.loads(r['geometry'])
        g['pose_refinement'].update(mask_score=.8, support_indices=[0, 1, 2, 6])
        r['geometry'] = json.dumps(g)
        partner, p = sample(i, person='other', name=f'b{i}')
        p.update(status='accepted', reason='body_core_attachment')
        peer = dict(observation=partner['id'], competing_head=False, landmark_contact=False,
                    face_fraction=.11, pose_fraction=.15, reason='peer_mask_contact')
        checks = dict.fromkeys(('head', 'shoulders', 'faces', 'face_landmark_mask'), 'confirmed')
        upper = dict(face_landmark_mask_support=1., peers=[peer], checks=checks)
        link = dict(face=r['face'], version=VERSION, reason='peer_mask_contact',
                    head_error=.07, head_points=[0, 1, 2], upper_body=upper)
        if i == 3:
            if bad == 'partner':
                p.update(person='different')
            if bad == 'low':
                r['_face_vector'] = .38
            if bad == 'landmark':
                peer['landmark_contact'] = True
            if bad == 'support':
                upper['face_landmark_mask_support'] = .77
            if bad == 'strict':
                r['face_anchor'] = False
            if bad == 'same':
                change(r, pixel_digest='r1')
            if bad == 'reused':
                link['face'] = r['face'] = 'f1'
            if bad == 'wrong':
                link['face'] = 'relinked'
            if bad == 'disabled':
                upper['disabled_mask_settings'] = ['overlap']
            if bad == 'competitor':
                peer['competing_head'] = True
            if bad == 'conflict':
                items.append(sample(i, person='known', name='co-visible'))
        change(r, contact_face_evidence=link, mask_overlap_peak=0.)
        items.extend(((r, d), (partner, p)))
    result = trial(items[::-1])
    for key in ('r1', 'r3'):
        d = result[key]
        if bad:
            assert d['status'] == 'withheld'
        else:
            assert d['person'] == 'known' and d['reason'] == 'mask_face_consensus'
            assert d['role'] == 'auxiliary' and d['reference_scope'] == 'scene'


@pytest.mark.parametrize('bad', [None, 'long', 'shared', 'duplicate', 'small', 'changed', 'incomplete',
                                 'dimensions', 'strong', 'conflicting', 'owned', 'room', 'gap'])
def test_mask_split_is_a_veto_only_and_uses_crop_coordinates(bad):
    import sqlite3
    import zlib
    from stash_ai.recognition.foreground_occupancy import split_masks
    items = [lone(1), sample(0, person='other', name='left'), sample(0, person='third', name='right')]
    db = sqlite3.connect(':memory:')
    try:
        db.execute('CREATE TABLE body_quality_masks (observation TEXT,mask BLOB)')
        for i, (row, d) in enumerate(items):
            x = [16, 16, 64][i]
            width = 96 if not i else 48
            if i == 2:
                if bad == 'shared':
                    x = 56
                if bad == 'small':
                    x = 96
                if bad == 'duplicate':
                    x = 16
            shape = [192, 128] if bad == 'dimensions' and i == 1 else [160, 128]
            change(row, source_gap=bad == 'gap', frame_size=shape, mask_overlap_peak=0., box_overlap=.05)
            bounds = [x, 20, x + width, 84]
            ref = dict(bounds=bounds, mask_valid=True, mask_pixels=width * 64, separated=bool(i),
                       mask_score=.9, support_indices=[5, 11])
            if bad == 'changed' and i == 1:
                ref['mask_pixels'] -= 1
            row['geometry'] = json.dumps(dict(bounds=bounds, pose_refinement=ref))
            row['seconds'] = row['cue'] * (1 if bad == 'long' else .5)
            if not (bad == 'incomplete' and i == 1):
                db.execute('INSERT INTO body_quality_masks VALUES (?,?)',
                           (row['id'], zlib.compress(b'\xff' * (width * 8))))
        if bad == 'owned':
            items[0][0]['face_person'] = 'known'
        if bad == 'strong':
            items[0][1].update(status='accepted')
        proof = split_masks(db, [r for r, _ in items], 100 if bad == 'room' else 50000)
    finally:
        db.close()
    record = dict(split_masks=proof, protected_turn_owners=['loose'] if bad == 'conflicting' else [])
    result = trial(items, record=record)
    if bad:
        assert result['r1']['person'] == 'loose'
    else:
        assert result['r1']['reason'] == 'mask_multiple_foregrounds'
        assert result['r1']['mask_split']['mask_fraction'] == [.5, .5]
        assert result['r1']['person'] is None
    assert result['left']['status'] == result['right']['status'] == 'provisional'


def obscured_pair():
    from stash_ai.recognition.contact_face_evidence import VERSION
    items = []
    for i in range(3):
        torso, t = sample(i, person=None)
        head, h = sample(i, person='other', name=f'b{i}')
        for r in (torso, head):
            separated(r, 0)
            change(r, transition_verified=bool(i), mask_overlap_peak=0.)
            g = json.loads(r['geometry'])
            g['pose_refinement'].update(mask_score=.95, support_indices=[5, 6, 11])
            r['geometry'] = json.dumps(g)
            r['score'] = .05
            r['scores'] = {r['id'][0] + str(j): .77 for j in range(3)}
        t.update(status='withheld', reason='body_anchor_keypoint_rules')
        if not i:
            h.update(person=None, status='withheld', reason='body_anchor_keypoint_rules')
        head.update(_face_vector=.72, face='f'+str(i))
        change(head, contact_face_evidence=dict(face=head['face'], version=VERSION, confirmed=True,
                                               head_error=.07, head_points=[0, 1, 2]))
        items.extend(((torso, t), (head, h)))
    return items


@pytest.mark.parametrize('bad', [None, 'rival', 'unmeasured', 'cut', 'long', 'prompts', 'repeat',
                                 'overlap', 'face', 'control', 'occupied'])
def test_occluded_person_needs_three_cues_and_a_verified_second_person(bad):
    record = dict(scope='test', scene='3', namespace='test', input_sha='input')
    items = obscured_pair()
    row = items[2][0]
    if bad == 'rival':
        row['scores']['b2'] = .8
    if bad == 'unmeasured':
        change(items[1][0], contact_face_evidence={})
    if bad == 'cut':
        change(row, view_shot=1)
    if bad == 'long':
        row['seconds'] = 8.
    if bad == 'prompts':
        g = json.loads(row['geometry'])
        g['pose_refinement']['foreign_prompt_hits'] = 1
        row['geometry'] = json.dumps(g)
    if bad == 'repeat':
        change(row, pixel_digest='r0')
    if bad == 'overlap':
        change(row, mask_overlap_peak=.1)
    if bad == 'face':
        row['face_person'] = 'bound'
    if bad == 'control':
        items[1][0]['_face_vector'] = .32
    if bad == 'occupied':
        record['masked_face_claims'] = [(1, 'other', 'missing')]
    result = trial(items[::-1], record=record)
    if bad:
        assert result['r1']['status'] == 'withheld' and result['b1']['status'] == 'provisional'
    else:
        identity = result['r1']['person']
        assert identity == result['r2']['person'] and identity not in (None, 'other')
        assert identity == trial(obscured_pair(), record=record)['r1']['person']
        assert result['r0']['status'] == result['b0']['status'] == 'withheld'
        for key in ('r1', 'r2', 'b1', 'b2'):
            assert result[key]['status'] == 'accepted' and result[key]['reference_scope'] == 'scene'


@pytest.mark.parametrize('bad', [None, 'rival', 'weak', 'conflict', 'extra', 'same', 'disabled', 'protected'])
def test_joint_assignment_needs_an_independently_confirmed_companion(bad):
    from stash_ai.recognition.contact_face_evidence import VERSION
    items = [sample(0), sample(1), sample(2, person=None), sample(3, person=None),
             sample(2, person='left', name='left'), sample(3, person='right', name='right')]
    for r, d in items:
        separated(r, r['cue'])
        change(r, mask_overlap_peak=0.)
        g = json.loads(r['geometry'])
        g['pose_refinement'].update(mask_score=.95, support_indices=[0, 1, 2, 5, 6, 11])
        r['geometry'] = json.dumps(g)
        if not d['person']:
            d.update(status='withheld', reason='body_anchor_keypoint_rules')
        r['score'] = .47 if r['id'].startswith('r') and r['id'] != 'right' else .2
    left = items[4][0]
    left.update(face='f', _face_vector=.6, scores=dict(right=.355))
    change(left, contact_face_evidence=dict(face='f', version=VERSION, confirmed=True))
    record = {}
    if bad == 'rival':
        left['scores']['r3'] = .34
    if bad == 'weak':
        left['scores']['right'] = .34
    if bad == 'conflict':
        items[2][0]['face_person'] = 'occupied'
    if bad == 'extra':
        items[0][0]['scores'] = dict(r2=.26)
    if bad == 'same':
        change(items[3][0], pixel_digest='r0')
    if bad == 'protected':
        record['protected_turn_owners'] = ['left']
    result = trial(items[::-1], record=record, track_similarity_threshold=None if bad == 'disabled' else .34)
    if bad:
        assert result['right']['person'] == 'right' and result['r2']['status'] == 'withheld'
    else:
        assert result['right']['person'] == 'left'
        assert result['left']['reason'] == 'mask_pair_assignment'
        for i in range(4):
            assert result[f'r{i}']['reason'] == 'mask_supported_companion'
            assert result[f'r{i}']['person'] == 'p'


@pytest.mark.parametrize('bad', [None, 'low', 'rival', 'duplicate', 'missing', 'long', 'support',
                                 'unseparated', 'occupied', 'face', 'size'])
def test_torso_query_needs_a_unique_high_match_and_three_torso_points(bad):
    a, d = lone(2)
    a['score'] = .6
    b, p = sample(1, person=None)
    p.update(status='withheld', reason='body_anchor_keypoint_rules')
    if bad != 'unseparated':
        separated(b)
    items = [(a, d), (b, p)]
    record = {}
    if bad == 'low':
        a['score'] = .52
    if bad == 'rival':
        items.append(sample(0, person='other', score=.58))
    if bad == 'duplicate':
        change(b, pixel_digest=a['id'])
    if bad == 'long':
        a['seconds'] = 5.
    if bad == 'missing':
        change(b, source_gap=True)
    if bad == 'occupied':
        record['masked_face_claims'] = [(1, 'loose', 'owner')]
    if bad == 'face':
        b['_face_vector'] = .9
    if bad == 'size':
        change(b, frame_size=[1280, 960])
    trial(items, record=record, min_support=3 if bad == 'support' else 2)
    if bad:
        assert d['status'] == 'provisional' and p['status'] == 'withheld'
    else:
        assert p['person'] == d['person'] == 'loose'
        assert d['reason'] == p['reason'] == 'mask_torso_support'
        assert p['reference_scope'] == 'scene' and d['role'] == 'auxiliary'


def sparse_pair():
    from stash_ai.recognition.contact_face_evidence import VERSION
    items = [sample(0), sample(2)] + [sample(i, person=None, name=f'b{i}') for i in range(3)]
    for r, d in items:
        change(r, mask_overlap_peak=0.)
        r['score'] = .1
        g = json.loads(r['geometry'])
        ref = g['pose_refinement']
        if d['person']:
            ref.update(support_indices=[0, 1, 2, 5, 6, 11])
        else:
            d.update(status='withheld', reason='body_anchor_keypoint_rules')
            ref.update(support_indices=[5, 6, 11, 12], mask_score=.9)
            r['scores'] = dict(b0=.56, b1=.62, b2=.58)
        if r['id'] == 'b2':
            ref['foreign_prompt_hits'] = 1
            review = json.loads(r['quality'])['quality']['contact_review']
            review.update(signals=['joints_in_peer_mask'], peers=dict(complete=1, max_peer_core_hits=1))
            change(r, contact_review=review, mask_overlap_peak=0.)
        r['geometry'] = json.dumps(g)
    a = items[0][0]
    a.update(scores=dict(r2=.5), face='f', _face_vector=.6)
    peer = dict(competing_head=False, landmark_contact=False, face_fraction=.15, pose_fraction=.12,
                mask_available=True, reason='peer_mask_contact')
    change(a, contact_face_evidence=dict(version=VERSION, face='f', reason='peer_mask_contact',
                                          head_error=.05, head_points=[0, 1, 2], peers=[peer]))
    return items


@pytest.mark.parametrize('bad', [None, 'contact', 'head', 'face', 'rival', 'weak', 'repeat', 'gap', 'long',
                                 'extra', 'missing', 'reserved', 'overlap', 'support', 'disabled', 'foreign'])
def test_sparse_companion_requires_two_separate_uncontested_tracks(bad):
    record = dict(scope='test', scene='1', namespace='test', input_sha='input')
    items = sparse_pair()
    a, _, first, mid, last = [r for r, _ in items]
    if bad in ('contact', 'head'):
        link = json.loads(a['quality'])['quality']['contact_face_evidence']
        link['peers'][0]['competing_head' if bad == 'head' else 'landmark_contact'] = True
        change(a, contact_face_evidence=link)
    if bad == 'face':
        first['face_person'] = 'bound'
    if bad == 'rival':
        a['scores']['b2'] = .45
    if bad == 'weak':
        first['scores']['b2'] = .4
    if bad == 'repeat':
        change(mid, pixel_digest='b0')
    if bad == 'gap':
        change(mid, source_gap=True)
    if bad == 'long':
        items[1][0]['seconds'] = 8.
    if bad == 'extra':
        items.append(sample(0, person='other', name='x'))
    if bad == 'missing':
        items.pop(3)
    if bad == 'reserved':
        record['masked_face_claims'] = [(0, 'p', 'f')]
    if bad == 'overlap':
        change(last, mask_overlap_peak=.1)
    if bad == 'foreign':
        g = json.loads(last['geometry'])
        g['pose_refinement']['foreign_prompt_hits'] = 2
        last['geometry'] = json.dumps(g)
    result = trial(items[::-1], record=record, min_support=3 if bad == 'support' else 2,
                   tracklet_matching=bad != 'disabled')
    assert result['b2']['status'] == 'withheld' and not result['b2']['person']
    if bad:
        assert result['b0']['status'] == 'withheld' and result['r0']['status'] == 'provisional'
    else:
        identity = result['b1']['person']
        assert result['b0']['person'] == identity and identity not in (None, 'p')
        assert trial(sparse_pair(), record=record)['b0']['person'] == identity
        assert result['r0']['person'] == result['r2']['person'] == 'p'
        for key in ('r0', 'r2', 'b0', 'b1'):
            assert result[key]['status'] == 'accepted' and result[key]['reference_scope'] == 'scene'
            assert len(result[key]['mask_companion']['witness_ids']) == 5
