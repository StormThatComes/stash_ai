"""Last-pass corroboration of risky bank queries without changing the bank."""
from .body_attempts import transition
from .sparse_claims import defended

# Diagnostic band for otherwise unopposed cosine scores. Never relax configured gates.
WEAK_COSINE = .13


def _intervals(graph, decisions, cuts, settings):
    """Bound a two-cue gap by independent, directly measured references."""
    from .body_identity import independent, quality
    threshold = max(settings['match_threshold'], settings['cohesion_threshold'])
    for chain, strengths in graph or ():
        for i in range(len(chain)-3):
            block = chain[i:i+4]
            first, a, b, last = block
            d = [decisions[r['id']] for r in block]
            owner = d[0].get('person')
            if not owner or any(v.get('person')!=owner or v['status']!='accepted'
                                or v.get('contested_by') or v.get('view_exclusion') for v in d):
                continue
            if any(v['role']!='anchor' or v['reason']!='measured_face_association' for v in (d[0],d[3])):
                continue
            if any(v['reason']!='frozen_face_body_bank' or v['role']!='auxiliary'
                   or v.get('rival') is not None or v.get('runner',-1.)!=-1.
                   or v.get('failed_checks') or v.get('query_owner',owner)!=owner for v in d[1:3]):
                continue
            if not any(v.get('score',1.) < WEAK_COSINE for v in d[1:3]):
                continue
            q = [quality(r) for r in block]
            if (q[0].get('view_shot') is None or any(x.get('view_shot')!=q[0]['view_shot']
                    or x.get('query_only') or x.get('query_only_reason') or x.get('merged_pose_risk')
                    or x.get('detected_people')!=1 or x.get('expected_people',1)>1
                    or (x.get('foreground_probe') or {}).get('status') in ('rival','inconsistent')
                    for x in q)):
                continue
            if any(right['cue']!=left['cue']+1 or right['cue'] in cuts
                   or not 0 < right['seconds']-left['seconds'] <= 2
                   for left,right in zip(block,block[1:])):
                continue
            links = strengths[i:i+3]
            if len(links)!=3 or not all(s >= threshold for s in links):
                continue
            if len(independent(block,settings))==4:
                yield first, a, b, last


def _confirmed(graph, decisions, cuts, settings, scores):
    results = {}
    if scores is None:
        return results
    threshold = max(settings['match_threshold'],settings['cohesion_threshold'])
    for left,a,b,right in _intervals(graph, decisions, cuts, settings):
        # Both endpoints must directly support both interiors. No transitive vote.
        values = [[scores.compare_query(r,[end])[0] for end in (left,right)] for r in (a,b)]
        if all(v >= threshold for pair in values for v in pair):
            for r,pair in zip((a,b),values):
                results[r['id']] = dict(endpoints=[left['id'],right['id']], scores=pair)
    return results


def review(rows, decisions, graph, settings, cuts, *, scores=None):
    from .body_identity import quality

    protected = None
    pairs = separated_pair(graph,decisions,set(cuts),settings,scores)
    intervals = None
    for row in rows:
        d = decisions[row['id']]
        if (d.get('reason') != 'frozen_face_body_bank' or d.get('status') != 'accepted'
                or d.get('role') != 'auxiliary' or row.get('face_person')):
            continue
        unresolved = quality(row).get('query_only_reason') == 'unresolved_single_box'
        weak = (d.get('rival') is None and d.get('runner', -1.) == -1.
                and d.get('score', 1.) < WEAK_COSINE)
        if not unresolved and not weak:
            continue
        if unresolved and row['id'] in pairs:
            d.update(claim_review='supported_separated_pair',endpoint_review=pairs[row['id']])
            continue
        if protected is None:
            protected = set(defended(graph, decisions, settings, set(cuts)))
        if row['id'] in protected:
            d['claim_review'] = 'supported_by_both_endpoints'
            continue
        if weak and not unresolved and scores is not None:
            if intervals is None:
                intervals = _confirmed(graph, decisions, set(cuts), settings, scores)
            if row['id'] in intervals:
                d.update(claim_review='supported_by_contiguous_endpoints',
                         endpoint_review=intervals[row['id']])
                continue
        transition(d, person=None, status='withheld', reason='body_owner_unconfirmed',
                   claim_review='unresolved_single_box' if unresolved else 'weak_unopposed_bank',
                   track_blocker=dict(reason='unresolved_partner', cue=row['cue']))
        for key in ('rooted_view', 'rooted_track', 'retry_when'):
            d.pop(key, None)


def separated_pair(graph,decisions,cuts,settings,scores):
    """Both query-only bodies need their own separated mask and two face witnesses."""
    import json
    from .body_identity import independent,quality
    from .rf_single_box import separated
    floor = max(settings['match_threshold'],settings['cohesion_threshold'])
    result = {}
    if scores is None:
        return result
    for chain,strengths in graph or ():
        for i in range(len(chain)-3):
            block = chain[i:i+4]
            first,a,b,last = block
            d = [decisions[r['id']] for r in block]
            if not all(quality(r).get('query_only_reason')=='unresolved_single_box' for r in (a,b)):
                continue
            if (not d[0].get('person') or any(v.get('person')!=d[0]['person'] or v.get('status')!='accepted'
                    or v.get('contested_by') or v.get('view_exclusion') for v in d)
                    or any(v.get('role')!='anchor' or v.get('reason')!='measured_face_association' for v in (d[0],d[3]))
                    or any(v.get('role')!='auxiliary' or v.get('reason')!='frozen_face_body_bank'
                           or v.get('rival') is not None or v.get('runner',-1.)!=-1.
                           or v.get('failed_checks') or v.get('track_blocker') for v in d[1:3])):
                continue
            shot = quality(first).get('view_shot')
            if shot is None or any(quality(r).get('view_shot')!=shot for r in block):
                continue
            if any(y['cue'] in cuts or y['cue']!=x['cue']+1 or not 0<y['seconds']-x['seconds']<=2
                   for x,y in zip(block,block[1:])):
                continue
            def safe(row):
                pose = row.get('geometry') or {}
                if isinstance(pose,str):
                    pose = json.loads(pose)
                ref = pose.get('pose_refinement') or {}
                return (ref.get('mask_valid') and not ref.get('mask_conflict') and separated(ref)
                        and not ref.get('foreign_prompt_hits') and
                        (quality(row).get('foreground_probe') or {}).get('status') not in ('inconsistent','rival'))
            if not all(safe(r) for r in (a,b)) or len(independent(block,settings))!=4:
                continue
            if len(strengths[i:i+3])!=3 or min(strengths[i:i+3])<floor:
                continue
            direct = [[scores.compare_query(r,[w])[0] for w in (first,last)] for r in (a,b)]
            if min(map(min,direct))>=floor:
                for r,values in zip((a,b),direct):
                    result[r['id']] = dict(scores=values,endpoints=[first['id'],last['id']])
    return result
