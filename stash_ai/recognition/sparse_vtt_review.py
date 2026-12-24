"""Diagnostic-only alternatives for sparse samples. Never grant membership or train."""
from collections import defaultdict

from .body_numeric import domain, domain_adjusted_score, pixel
from .contact_anchors import clean_witness
from .cue_continuity import continuous
from .unopposed_claims import WEAK_COSINE


def neighbour_status(neighbour):
    rejected = neighbour.get('rejected', {})
    if not neighbour.get('candidates'):
        return 'missing_neighbour'
    if rejected.get('different_shot') == neighbour['candidates']:
        return 'different_shot'
    if (neighbour.get('gap_seconds') or 0) > 2:
        return 'long_gap'
    return neighbour.get('reason') or 'unmeasured'


def _score(a, b, settings):
    return domain_adjusted_score(float(a['_vector'] @ b['_vector']), domain(a), domain(b),
                                 settings.get('mixed_mask_score_penalty', 0.))


def _independent(rows, settings):
    from .body_identity import independent
    return all(pixel(r) for r in rows) and len(independent(rows, settings)) == len(rows)


def _weak(d):
    if d.get('reason') == 'body_owner_unconfirmed' and d.get('previous_attempts'):
        d = d['previous_attempts'][-1]
    if (d.get('reason') == 'frozen_face_body_bank' and d.get('status') == 'accepted'
            and d.get('role') == 'auxiliary' and not d.get('rival') and d.get('runner', -1.) == -1.
            and not d.get('failed_checks') and d.get('query_owner', d.get('person')) == d.get('person')):
        return d


def _window(block, owner, anchors, cuts, settings):
    from .body_identity import quality
    if not all(block):
        return dict(reason='missing_neighbour')
    gaps = [b['seconds'] - a['seconds'] for a, b in zip(block, block[1:])]
    if min(gaps) <= 0 or max(gaps) <= 2:
        return dict(reason='invalid_time' if min(gaps) <= 0 else 'dense')
    meta = [quality(r) for r in block]
    if any(r['cue'] in cuts for r in block[1:]) or len({q.get('view_shot') for q in meta}) != 1:
        return dict(reason='different_shot')
    if meta[0].get('view_shot') is None or any(not q.get('frame_signature') for q in meta):
        return dict(reason='missing_continuity')
    if any(q.get('detected_people') != 1 or q.get('expected_people', 1) > 1
           or q.get('query_only') or q.get('query_only_reason') or q.get('merged_pose_risk')
           or (q.get('foreground_probe') or {}).get('status') in ('rival', 'inconsistent') for q in meta):
        return dict(reason='unsafe_scene')
    if any(anchors.get(r['id']) != owner for r in (block[0], block[-1])):
        return dict(reason='missing_clean_endpoint')
    try:
        if not all(continuous(a['frame_signature'], b['frame_signature']) for a, b in zip(meta, meta[1:])):
            return dict(reason='visual_cut')
    except (TypeError, ValueError):
        return dict(reason='missing_continuity')
    if not _independent(block, settings):
        return dict(reason='dependent_samples')
    threshold = max(settings['match_threshold'], settings['cohesion_threshold'])
    scores = [_score(r, end, settings) for r in block[1:3] for end in (block[0], block[3])]
    scores.append(_score(block[1], block[2], settings))
    return dict(reason='auxiliary_candidate' if all(v >= threshold for v in scores) else 'insufficient_scores',
                scores=scores, max_gap=max(gaps), threshold=threshold, witnesses=[block[0]['id'], block[3]['id']])


def _continuity(row, selected, cuts):
    from .body_identity import quality
    if not selected:
        return 'insufficient_anchors'
    block = [row, *selected]
    cues = [r['cue'] for r in block]
    if any(min(cues) < c <= max(cues) for c in cuts):
        return 'different_shot'
    meta = [quality(r) for r in block]
    if any(q.get('view_shot') is None or not q.get('frame_signature') for q in meta):
        return 'missing_continuity'
    if len({q['view_shot'] for q in meta}) != 1:
        return 'different_shot'
    return 'same_shot'


def _contact(row, owner, check, clean, occupied, settings, cuts):
    trial = check.get('attachment_review', {}).get('calibration', {})
    temporal = check.get('temporal', {})
    for veto, blocked in (
            ('unresolved_face', not owner), ('competing_body', check.get('competing_body')),
            ('occupied', (row['cue'], owner) in occupied),
            ('temporal_conflict', temporal.get('reason') == 'temporal_identity_conflict'),
            ('credible_rival', any(n.get('credible_rival') for n in temporal.get('neighbours', ())))):
        if blocked:
            return dict(reason='disputed', veto=veto)
    if trial.get('blockers') != ['independent_neighbour']:
        return dict(reason='other_blockers')
    if len(clean) > 512:
        return dict(reason='budget')
    threshold = max(settings['match_threshold'], settings['cohesion_threshold'])
    own, rivals = [], []
    for peer, person in clean:
        if peer['cue'] == row['cue'] or not _independent([row, peer], settings):
            continue
        score = _score(row, peer, settings)
        if person != owner:
            rivals.append((score, peer['id']))
        elif score >= threshold:
            own.append((score, peer))
    ordered = sorted(own, key=lambda x: (-x[0], x[1]['id']))
    # Only the support pool changes. All scene-wide competitors retain veto power.
    def select(peers):
        return _pair(row, peers, settings, cuts, threshold, max(rivals, default=(None, None)))
    scene = select(ordered)
    local = select((score, peer) for score, peer in ordered
                   if _continuity(row, [peer], cuts) == 'same_shot')
    return dict(scene, same_shot=local)


def _pair(row, peers, settings, cuts, threshold, competitor):
    selected, scores = [], []
    for score, peer in peers:
        if _independent([row, *selected, peer], settings):
            selected.append(peer)
            scores.append(score)
            if len(selected) == 2:
                break
    rival, rival_id = competitor
    reason = ('insufficient_anchors' if len(selected) < 2 else
              'competing_anchor' if rival is not None and min(scores)-rival < settings['ambiguity_margin']
              else 'auxiliary_candidate')
    return dict(reason=reason, scores=scores, rival=rival, threshold=threshold,
                witnesses=[r['id'] for r in selected], rival_witness=rival_id,
                continuity=_continuity(row, selected, cuts) if len(selected) == 2 else 'insufficient_anchors',
                missing_anchors=2-len(selected), required_margin=settings['ambiguity_margin'],
                observed_margin=min(scores)-rival if scores and rival is not None else None)


def review(rows, decisions, checks, roots, settings, cuts):
    from .body_identity import quality
    clean, occupied, anchors = [], set(), {}
    cues = defaultdict(list)
    for r in rows:
        d = decisions[r['id']]
        cues[r['cue']].append(r)
        if d.get('person'):
            occupied.add((r['cue'], d['person']))
        if (d.get('status') == 'accepted' and d.get('role') == 'anchor' and r.get('face_anchor')
                and d.get('reason') == 'measured_face_association' and d.get('person')
                and not d.get('contested_by') and not d.get('view_exclusion')
                and clean_witness(r, quality(r))):
            anchors[r['id']] = d['person']
            clean.append((r, d['person']))
    single = {cue: items[0] for cue, items in cues.items() if len(items) == 1}
    for cue, row in single.items():
        first = _weak(decisions[row['id']])
        if not first or cue+1 not in single:
            continue
        other = single[cue+1]
        second = _weak(decisions[other['id']])
        if (not second or not first.get('person') or first['person'] != second.get('person')
                or min(first.get('score', 1.), second.get('score', 1.)) >= WEAK_COSINE):
            continue
        block = [single.get(i) for i in range(cue-1, cue+3)]
        result = _window(block, first['person'], anchors, cuts, settings)
        for r in (row, other):
            decisions[r['id']]['sparse_review'] = dict(result, route='endpoints')
    budget = 4096
    for row in rows:
        oid = row['id']
        if decisions[oid].get('reason') == 'unconfirmed_contact_face':
            result = (_contact(row, roots.get(row.get('face_person')), checks.get(oid, {}), clean, occupied, settings, cuts)
                      if budget >= len(clean) else dict(reason='budget'))
            if 'scores' in result:
                budget -= len(clean)
            endpoint = decisions[oid].get('contact_endpoint')
            if endpoint and checks.get(oid, {}).get('same_frame', {}).get('upper_body', {}).get('local_path')=='exclusive':
                local = result.get('same_shot') or {}
                peer = next((p for p, _ in clean if p['id']==endpoint), None)
                valid = (peer and row.get('scan') and row['scan']==peer.get('scan')
                         and abs(row['cue']-peer['cue'])==1 and local.get('witnesses')==[endpoint]
                         and local.get('reason')=='insufficient_anchors'
                         and (local.get('observed_margin') is None or
                              local['observed_margin']>=settings['ambiguity_margin']))
                result['contact_endpoint'] = 'auxiliary_candidate' if valid else 'unconfirmed'
            decisions[oid]['sparse_review'] = dict(result, route='contact')


def export(record):
    result = _export_pair(record)
    if record.get('contact_endpoint') in ('auxiliary_candidate', 'unconfirmed'):
        result['contact_endpoint'] = record['contact_endpoint']
    if isinstance(local := record.get('same_shot'), dict):
        result['same_shot'] = _export_pair(local)
    return result


def _export_pair(record):
    from .fragmentation_records import obs, code, numbers, numeric
    return dict(route=code(record.get('route')), reason=code(record.get('reason')), diagnostic_only=True,
                witnesses=[obs(i) for i in record.get('witnesses', ())[:2]],
                scores=[v for v in record.get('scores', ())[:5] if numeric(v)],
                continuity=code(record.get('continuity')), veto=code(record.get('veto')),
                rival_witness=obs(record.get('rival_witness')),
                **numbers(record, ('rival', 'threshold', 'max_gap', 'required_margin', 'observed_margin', 'missing_anchors')))
