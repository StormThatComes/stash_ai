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
    if q is None or not frozen or not frozen.modes:
        return dict(status='unavailable')
    results = {}
    for owner,modes in frozen.modes.items():
        for mode in modes:
            rows = [r for r in mode if r.get('face_anchor') and r['cue']!=query['cue']
                    and (not pixel(query) or pixel(r)!=pixel(query)) and vector(r) is not None]
            refs = independent(rows,settings)
            if len(refs)<max(settings['attach_min_support'],2):
                return dict(status='incomplete')
            sims = [float(q@vector(r)) for r in refs]
            score = sum(sims)/len(sims),min(sims),len(refs)
            results[owner] = max(score,results.get(owner,score))
    if not results or len(results)!=len(frozen.modes):
        return dict(status='incomplete')
    order = sorted(results,key=lambda p:(-results[p][0],p))
    owner = order[0]
    score,low,count = results[owner]
    margin = score-results[order[1]][0] if len(order)>1 else None
    good = (score>=settings['match_threshold'] and low>=settings['cohesion_threshold']
            and (margin is None or margin>=settings['ambiguity_margin']))
    return dict(status='supported' if good else 'disputed',owner=owner,score=score,
                minimum=low,support=count,margin=margin)


def verify(rows, decisions, frozen, settings, graph, starts):
    from .body_identity import independent,quality
    from .body_attempts import transition
    cuts = set(starts)
    occupied = {(r['cue'],decisions[r['id']].get('person')) for r in rows}
    proposed = defaultdict(list)
    for chain,_ in graph or ():
        for left,row,right in zip(chain,chain[1:],chain[2:]):
            q = quality(row)
            if not q.get('single_box_review',{}).get('alternate_requested'):
                continue
            d = decisions[row['id']]
            result = d['separated_probe'] = masked(row,frozen,settings)
            if (result['status']!='supported' or d.get('status')!='withheld'
                    or d.get('reason')!='ambiguous_or_insufficient_face_body_bank'
                    or d.get('query_owner')!=result['owner'] or d.get('rival') is not None
                    or d.get('contested_by') or d.get('track_blocker') or d.get('view_exclusion')
                    or row.get('face_person') or (q.get('foreground_probe') or {}).get('status')!='consistent'):
                continue
            owner = result['owner']
            if (row['cue'],owner) in occupied or q.get('view_shot') is None:
                continue
            if any(w['cue']!=row['cue']+step or quality(w).get('view_shot')!=q['view_shot']
                    or not w.get('face_anchor') or (a:=decisions[w['id']]).get('person')!=owner
                    or a.get('reason')!='measured_face_association' or a.get('status')!='accepted'
                    or a.get('role')!='anchor' for step,w in ((-1,left),(1,right))):
                continue
            if cuts.intersection((row['cue'],right['cue'])) or len(independent([left,row,right],settings))!=3:
                continue
            proposed[row['cue'],owner].append(d)
    for (_,owner),items in proposed.items():
        if len(items)==1:
            d = items[0]
            transition(d,status='accepted',person=owner,role='auxiliary',reason='separated_masked_attachment',
                       reference_scope='none')
            d['separated_probe']['confirmed'] = True
