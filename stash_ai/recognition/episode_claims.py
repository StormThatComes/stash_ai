"""Reassess auxiliary ownership on frozen witnesses outside the query episode."""
from collections import defaultdict
from types import SimpleNamespace

from .body_attempts import transition
from .paired_body_banks import rank


def condition(proof):
    if not proof.get('query_owner'):
        return dict(reason='no_owner')
    tests = [('support','independent_support','required_support'),
             ('minimum','minimum','cohesion_threshold'),('mean','score','threshold'),
             ('rival','margin','required_margin')]
    for reason,field,gate in tests:
        value = proof.get(field)
        if field=='margin' and None not in (proof.get('score'),proof.get('runner')):
            value = proof['score']-proof['runner']
        if value is None or proof.get(gate) is None:
            return dict(reason='input_unavailable')
        if value < proof[gate]:
            return dict(reason=reason,value=value,threshold=proof[gate],gap=value-proof[gate])
    return dict(reason='unknown')


def deficits(proof):
    if not proof.get('query_owner'):
        return
    for name,key,gate in (('support','independent_support','required_support'),
                          ('minimum','minimum','cohesion_threshold'),('mean','score','threshold'),
                          ('rival','margin','required_margin')):
        value = proof.get(key)
        if name=='rival' and None not in (proof.get('score'),proof.get('runner')):
            value = proof['score']-proof['runner']
        if value is not None and proof.get(gate) is not None and value < proof[gate]:
            yield name


def improved(prior, mean, low, count, runner):
    gate = condition(prior)
    value = dict(support=count,minimum=low,mean=mean,rival=mean-runner).get(gate['reason'])
    return value is None or value > gate['value']


def shot(row):
    from .body_identity import quality
    value = quality(row).get('view_shot')
    return (row.get('scan'),value) if value is not None else None


def external(row, frozen, prepared, *, excluded=(), cache=None):
    """Preserve every owner, including a rival left with zero eligible votes."""
    here = shot(row)
    if here is None or not frozen or not frozen.modes:
        return dict(status='unknown_shot_or_bank')
    # Cache lifetime is one review of one immutable scene bank. Each projection
    # owns its mode arrays, so eviction cannot recycle an id in another cache.
    if cache is not None and not excluded and here in cache:
        bank, modes_cache = cache[here]
        return rank(row, bank, prepared, mode_cache=modes_cache)
    modes = {}
    for owner, groups in frozen.modes.items():
        modes[owner] = [[w for w in group if shot(w) not in (None,here) and
                         w['id'] not in excluded and w.get('face_anchor')] for group in groups]
    held = {id(projected) for owner, groups in frozen.modes.items()
            for group, projected in zip(groups, modes[owner]) if not projected and group
            and all(shot(w)==here or w['id'] in excluded for w in group)}
    projected = SimpleNamespace(settings=frozen.settings,modes=modes,held_out=held)
    if cache is None or excluded:
        return rank(row,projected,prepared)
    if len(cache)>=4:
        cache.pop(next(iter(cache)))
    cache[here] = projected, {}
    return rank(row, projected, prepared, mode_cache=cache[here][1])


def strong(proof, owner, settings):
    return proof['status']=='same' and all(
        v['owner']==owner and v['minimum']>=settings['cohesion_threshold']
        and v['score']>=settings['match_threshold'] and v['margin'] is not None
        and v['margin']>=settings['ambiguity_margin'] for v in (proof['full'],proof['masked']))


def segments(rows, decisions, cuts):
    groups = defaultdict(list)
    for row in rows:
        d = decisions[row['id']]
        if d.get('reason')=='fragment_body_attachment' and d.get('person'):
            groups[d['person'],d.get('anonymous_fragment') or d.get('fragment')].append(row)
    for items in groups.values():
        part = []
        for row in sorted(items,key=lambda r:(r['cue'],r['id'])):
            if part and (row['cue'] in cuts or row['cue']!=part[-1]['cue']+1 or shot(row)!=shot(part[-1])):
                yield part
                part = []
            part.append(row)
        if part:
            yield part


def review(rows, decisions, frozen, settings, cuts, faces):
    from .fragment_claim_review import _withdraw
    if not frozen or not frozen.modes:
        return
    by_cue = defaultdict(set)
    for cue, person, _ in faces:
        by_cue[cue].add(person)
    for r in rows:
        if r.get('face_person'):
            by_cue[r['cue']].add(r['face_person'])
    collisions = defaultdict(set)
    for r in rows:
        d = decisions[r['id']]
        if d.get('status')=='accepted' and d.get('person'):
            for peer in by_cue[r['cue']]-{d['person']}:
                collisions[d['person'],peer].add(r['cue'])
    prepared, cache = {}, {}
    for r in rows:
        d = decisions[r['id']]
        if (d.get('reason')=='ambiguous_or_insufficient_face_body_bank'
                and d.get('status')=='withheld' and 'rival' in deficits(d)
                and r.get('_paired_input')):
            d['outside_shot'] = external(r, frozen, prepared, cache=cache)
        if d.get('role')!='auxiliary' or not d.get('person') or d.get('status')!='accepted':
            continue
        owner = d['person']
        counts = [len(collisions[owner,p]) for p in by_cue[r['cue']]-{owner}]
        if d['reason'] not in ('frozen_face_body_bank','joint_body_claim','fragment_body_attachment'):
            continue
        if not counts and d['reason']!='frozen_face_body_bank':
            continue
        if d['reason']=='fragment_body_attachment':
            continue  # the segment pass below includes all fragment exclusions
        result = external(r,frozen,prepared,cache=cache)
        result['confirmed'] = strong(result,owner,settings)
        result['other_collision_cues'] = max(counts)-1 if counts else None
        d['outside_shot'] = result
        # Audit-only alternates and joint claims cannot change a production owner.
        if (counts and max(counts)==1 and d['reason']=='frozen_face_body_bank'
                and r.get('_paired_input') and not r.get('face_person')
                and result['status']=='same' and result['full']['owner']!=owner
                and strong(result,result['full']['owner'],settings)
                and all(w.get('_paired_input') for modes in frozen.modes.values()
                        for mode in modes for w in mode if w.get('face_anchor') and shot(w)!=shot(r))):
            _withdraw(d,'off_shot_ownership_lost')
            d.pop('retry_when',None)
    for part in segments(rows,decisions,set(cuts)):
        # All rows in one segment have the same shot, already excluded.
        for r in part:
            d = decisions[r['id']]
            result = external(r,frozen,prepared,cache=cache)
            result['confirmed'] = strong(result,d['person'],settings)
            result.update(segment_size=len(part), surviving_size=0, segment_endpoint=False)
            d['outside_shot'] = result
            if (r.get('_paired_input') and result['status']=='changed'
                    and all(v['margin']>=settings['ambiguity_margin'] for v in (result['full'],result['masked']))
                    and all(w.get('_paired_input') for modes in frozen.modes.values()
                            for mode in modes for w in mode if w.get('face_anchor') and shot(w)!=shot(r))):
                credible = all(v['score'] >= settings['match_threshold'] and
                               v['minimum'] >= settings['cohesion_threshold']
                               for v in (result['full'],result['masked']))
                result['credible_switch'] = credible
                cause = 'fragment_domain_switch' if credible else 'weak_fragment_alternative'
                transition(d, person=None, status='withheld', reason=cause, claim_review=cause)
                for key in ('retry_when','rooted_view','rooted_track','fragment_support'):
                    d.pop(key,None)
    # Re-segment the survivors. The original off-shot measurement excluded the
    # whole shot, so neither a withdrawn bridge nor its peers can support an end.
    for part in segments(rows,decisions,set(cuts)):
        for i,r in enumerate(part):
            result = decisions[r['id']]['outside_shot']
            end = i == 0 or i == len(part)-1
            result.update(surviving_size=len(part),segment_endpoint=end)
            if end:
                result['endpoint_confirmed'] = result['confirmed']


def large_cores(rows, decisions, banks, scores, settings, graph, cuts):
    from .body_identity import independent
    attached, occupied = defaultdict(list), defaultdict(set)
    for row in rows:
        d = decisions[row['id']]
        if d.get('status')=='accepted' and d.get('person'):
            occupied[row['cue']].add(d['person'])
            if d.get('reason') in ('body_core_attachment','joint_body_claim'):
                attached[d['person']].append(row)
    for owner,bank in banks:
        group = attached[owner]
        if len(bank)<3 or len(group)<3*len(bank):
            continue
        clashes = {r['cue'] for r in [*bank,*group] if occupied[r['cue']]-{owner}}
        if len(clashes)<2:
            continue
        local = set()
        keys = {w['id'] for w in bank}
        for chain,_ in graph or ():
            for left,right in zip(chain,chain[1:]):
                if (right['cue'] in cuts or right['cue']!=left['cue']+1 or not shot(left)
                        or shot(left)!=shot(right)):
                    continue
                if left['id'] in keys:
                    local.add(right['id'])
                if right['id'] in keys:
                    local.add(left['id'])
        from .body_numeric import pixel
        from collections import OrderedDict
        # Keep the working set bounded even in rapidly alternating shots.
        projections = OrderedDict()
        source = [(shot(w), pixel(w), w) for w in bank if shot(w)]
        for r in [*bank,*group]:
            d = decisions[r['id']]
            here, digest = shot(r), pixel(r)
            if here not in projections:
                candidates = [(p, w) for s, p, w in source if here and s != here]
                projections[here] = (candidates, {p for p, _ in candidates},
                                     independent([w for _, w in candidates], settings))
                if len(projections) > 4:
                    projections.popitem(last=False)
            candidates, pixels, refs = projections[here]
            # Filter before maximum matching so an alternative cue edge survives.
            if digest and digest in pixels:
                refs = independent([w for p, w in candidates if p != digest], settings)
            proof = d['shot_stability'] = dict(anchors=len(bank),attachments=len(group),collisions=len(clashes),
                    support=len(refs),local=r['id'] in local,stable=False, evaluated=False)
            if len(refs)<settings["attach_min_support"] or '_vector' not in r:
                continue
            # Transient projections must not accumulate in Scores.banks.
            mean,low = (scores.compare_query(r,refs) if hasattr(scores,'compare_query')
                        else scores.compare([r],refs))
            stable = mean>=settings['match_threshold'] and low>=settings['cohesion_threshold']
            proof.update(mean=mean,minimum=low,stable=stable,evaluated=True)
            if r['id'] not in keys and not stable and not proof['local'] and d['reason']=='body_core_attachment':
                transition(d,person=None,status='withheld',role='auxiliary',reason='large_core_unconfirmed')


def contact_endpoints(graph, decisions, checks, roots, settings, scores, cuts):
    from .body_identity import independent
    for chain,_ in graph or ():
        for i,row in enumerate(chain):
            d = decisions[row['id']]
            if d.get('reason')!='unconfirmed_contact_face' or not row.get('face_person') or not shot(row):
                continue
            upper = checks.get(row['id'],{}).get('same_frame',{}).get('upper_body',{})
            if upper.get('local_path')!='exclusive':
                continue
            owner = roots[row['face_person']]
            for step in (-1,1):
                prev = row
                for j in range(i+step,len(chain) if step==1 else -1,step):
                    other = chain[j]
                    target = decisions[other['id']]
                    if (shot(other)!=shot(row) or other['cue']!=prev['cue']+step
                            or max(other['cue'],prev['cue']) in cuts or target.get('person') not in (None,owner)):
                        break
                    prev = other
                    if target.get('reason')!='measured_face_association' or target.get('role')!='anchor':
                        continue
                    if (target.get('person')==owner and len(independent([row,other],settings))==2
                            and scores.compare_query(row,[other])[0]>=max(settings['match_threshold'],settings['cohesion_threshold'])):
                        d['contact_endpoint'] = other['id']
                    break
