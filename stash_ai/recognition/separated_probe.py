"""One-way auxiliary support. Never promote a query or mix input domains."""
from collections import defaultdict


def request(q, refinement, face_accepted):
    if (q.get('embedding_foreground')!='full' or not refinement.get('mask_valid')
            or refinement.get('mask_conflict') or refinement.get('foreign_prompt_hits')):
        return False
    if q.get('query_only_reason')=='unresolved_single_box':
        details = q.get('single_box_review',{})
        if details.get('encoder')=='full_input' and details.get('separated'):
            details['alternate_requested'] = True
            return True
        return False
    return bool(face_accepted and not q.get('query_only'))


def masked(query, frozen, settings):
    from .body_identity import independent
    from .body_numeric import domain, pixel
    from .paired_body_banks import _pair
    def vector(r):
        if domain(r)=='masked':
            return r['_vector']
        if r.get('_paired_input') and (pair:=_pair(r)):
            return pair[1]
    q = vector(query)
    if q is None:
        return dict(status='unavailable', vector=False, skip='masked_vector_unavailable')
    if not frozen or not frozen.modes:
        return dict(status='unavailable', vector=True, skip='no_banks')
    results = {}
    for owner,modes in frozen.modes.items():
        for mode in modes:
            rows = [r for r in mode if r.get('face_anchor') and r['cue']!=query['cue']
                    and (not pixel(query) or pixel(r)!=pixel(query)) and vector(r) is not None]
            refs = independent(rows,settings)
            if len(refs)<max(settings['attach_min_support'],2):
                return dict(status='incomplete', vector=True, skip='incomplete_banks')
            from .paired_consumers import compared
            compared(query,(r['id'] for r in refs if domain(r)=='full'))
            from .paired_consumers import reserve
            reserve(len(refs))
            sims = [float(q@vector(r)) for r in refs]
            score = sum(sims)/len(sims),min(sims),len(refs)
            results[owner] = max(score,results.get(owner,score))
    if not results or len(results)!=len(frozen.modes):
        return dict(status='incomplete', vector=True, skip='incomplete_banks')
    order = sorted(results,key=lambda p:(-results[p][0],p))
    owner = order[0]
    score,low,count = results[owner]
    margin = score-results[order[1]][0] if len(order)>1 else None
    good = (score>=settings['match_threshold'] and low>=settings['cohesion_threshold']
            and (margin is None or margin>=settings['ambiguity_margin']))
    return dict(status='supported' if good else 'disputed',owner=owner,score=score,
                minimum=low,support=count,margin=margin,vector=True,complete=True)


def witness(ref, step, row, shot, owner, decisions):
    from .body_identity import quality
    if ref.get('scan') != row.get('scan') or row.get('scan') is None:
        return 'different_scan'
    if ref['cue'] != row['cue'] + step:
        return 'missing_neighbor'
    from .cue_origin import consecutive
    before, after = (ref,row) if step<0 else (row,ref)
    if not consecutive(quality(before),quality(after)):
        return 'missing_neighbor'
    if quality(ref).get('view_shot') != shot:
        return 'different_shot'
    claim = decisions[ref['id']]
    if claim.get('person') and claim['person'] != owner:
        return 'different_owner'
    if (not ref.get('face_anchor') or claim.get('person') != owner
            or claim.get('reason') != 'measured_face_association'
            or claim.get('status') != 'accepted' or claim.get('role') != 'anchor'):
        return 'missing_anchor'


def refusal(row, q, d, result, occupied):
    if result.get('skip'):
        return result['skip']
    if result['status'] != 'supported':
        return 'score_rejected'
    if d.get('status') != 'withheld' or d.get('reason') != 'ambiguous_or_insufficient_face_body_bank':
        return 'ineligible_decision'
    if d.get('query_owner') != result['owner'] or d.get('rival') is not None or d.get('contested_by'):
        return 'owner_conflict'
    if d.get('track_blocker') or d.get('view_exclusion') or row.get('face_person'):
        return 'blocked'
    if (q.get('foreground_probe') or {}).get('status') != 'consistent':
        return 'inconsistent_inputs'
    if (row['cue'], result['owner']) in occupied:
        return 'owner_present'
    if q.get('view_shot') is None:
        return 'unknown_shot'


def _bracket(row, q, by_cue, settings, scores):
    """Test exactly two edges, without putting a query-only row in the training graph."""
    import json
    from .body_tracklets import paths
    if (scores is None or not q.get('query_only') or q.get('query_only_reason')!='unresolved_single_box'
            or not q['single_box_review'].get('separated') or not row.get('_paired_input')):
        return
    window = [by_cue.get((row.get('scan'),row['cue']+i), ()) for i in (-1,0,1)]
    if not all(len(group)==1 for group in window):
        return
    left, middle, right = (group[0] for group in window)
    if not left.get('face_anchor') or not right.get('face_anchor'):
        return
    if any(not r.get('geometry') for r in (left,middle,right)):
        return
    # Retain frame continuity, pose, overlap and similarity checks in paths().
    data = json.loads(row['quality'])
    data['quality']['query_only'] = False
    shadow = dict(row,quality=json.dumps(data))
    chains = list(paths([left,shadow,right], settings, scores))
    if len(chains)==1 and len(chains[0][0])==3:
        return left, right


def verify(rows, decisions, frozen, settings, graph, starts, *, scores=None):
    from .body_identity import independent, quality
    from .body_attempts import transition
    cuts = set(starts)
    occupied = {(r['cue'], decisions[r['id']].get('person')) for r in rows}
    proposed, interiors = defaultdict(list), defaultdict(list)
    by_cue = defaultdict(list)
    for r in rows:
        by_cue[r.get('scan'),r['cue']].append(r)
    connected = set()
    for chain, _ in graph or ():
        connected.update(r['id'] for r in chain)
        for left, row, right in zip(chain, chain[1:], chain[2:]):
            interiors[row['id']].append((left, right))
    for row in rows:
        q = quality(row)
        if not q.get('single_box_review', {}).get('alternate_requested'):
            continue
        oid = row['id']
        d = decisions[oid]
        result = d['separated_probe'] = masked(row, frozen, settings)
        pairs = interiors.get(oid)
        result['path'] = 'interior' if pairs else 'endpoint' if oid in connected else 'absent'
        if skip := refusal(row, q, d, result, occupied):
            result['skip'] = skip
            continue
        if not pairs and oid not in connected and not cuts.intersection((row['cue'],row['cue']+1)):
            bracket = _bracket(row, q, by_cue, settings, scores)
            if bracket:
                pairs = [bracket]
                result['path'] = 'isolated_bracket'
        if pairs and len(pairs)>1:
            same = len({(a['id'],b['id']) for a,b in pairs})==1
            result['skip'] = 'duplicate_claim' if same else 'ambiguous_path'
            continue
        if not pairs:
            result['skip'] = 'missing_neighbor' if oid in connected else 'no_path'
            continue
        owner = result['owner']
        for left, right in pairs:
            a = witness(left, -1, row, q['view_shot'], owner, decisions)
            b = witness(right, 1, row, q['view_shot'], owner, decisions)
            result.update(left=a is None, right=b is None)
            if a or b:
                result['skip'] = a or b
            elif cuts.intersection((row['cue'], right['cue'])):
                result['skip'] = 'cut'
            elif len(independent([left, row, right], settings)) != 3:
                result['skip'] = 'repeated_pixels'
            else:
                proposed[row['cue'], owner].append(d)
    for (_, owner), items in proposed.items():
        for d in items:
            result = d['separated_probe']
            result.update(left=True, right=True)
            if len(items) != 1:
                result['skip'] = 'duplicate_claim'
                continue
            transition(d, status='accepted', person=owner, role='auxiliary',
                       reason='separated_masked_attachment', reference_scope='none')
            result.pop('skip', None)
            result['confirmed'] = True


def stages(record):
    yield 'requested'
    item = (record.get('decision') or {}).get('separated_probe') or {}
    for key in ('vector', 'complete', 'left', 'right', 'confirmed'):
        if item.get(key):
            yield key
    if item.get('status') == 'supported':
        yield 'supported'
    if item.get('left') and item.get('right'):
        yield 'both_witnesses'
    if item.get('path'):
        yield 'path.' + item['path']
    if not item.get('confirmed'):
        yield 'skip.' + (item.get('skip') or ('collection_rejected' if record.get('rejection') else 'not_recorded'))
