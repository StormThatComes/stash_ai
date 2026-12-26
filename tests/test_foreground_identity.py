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


def trial(items, **overrides):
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
    scores = SimpleNamespace(compare_query=compare)
    reconcile(rows, decisions, cfg, scores, SimpleNamespace(allows=lambda *args: True), {})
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
