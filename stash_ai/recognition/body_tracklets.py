"""Short, mutually separated SapiensID paths on retained VTT observations."""
from .body_attempts import transition
from .body_numeric import body_similarity
from collections import defaultdict
import json
import uuid
import numpy as np

from .perspective_shots import change
from .cue_continuity import adjacent, continuous as cue_continuous, recorded
from .track_geometry import rejection, torso_points, translation


def paths(rows, settings, scores, occupied=(), *, extended=False, gap_boxes=None, motion=''):
    cues = defaultdict(list)
    geometry = {}
    physical = {}
    occupied = set(occupied)
    for row in rows:
        q = json.loads(row['quality']).get('quality',{})
        person = json.loads(row['geometry'])
        cues[row['cue']].append(row)
        physical[row['id']] = person
        if (q.get('frame_signature') or recorded(q)) and person.get('bounds') and q.get('view_shot') is not None:
            signature = (np.frombuffer(bytes.fromhex(q['frame_signature']),np.uint8).astype(float).reshape(-1,3)
                         if q.get('frame_signature') else None)
            geometry[row['id']] = q,person['bounds'],torso_points(person),signature
    threshold = settings.get('track_similarity_threshold')
    threshold = settings['cohesion_threshold'] if threshold is None else threshold
    margin = max(.025,settings['ambiguity_margin'])
    def complete(members):
        return bool(members) and all(r['id'] in geometry and
            not geometry[r['id']][0].get('query_only') and
            max(geometry[r['id']][0].get('detected_people',len(members)),
                geometry[r['id']][0].get('expected_people',0))==len(members) for r in members)
    links, incoming = {},set()
    ordered = sorted(cues)
    times = {cue: cues[cue][0].get('seconds') for cue in ordered}
    steps = [(times[b]-times[a])/(b-a) for a,b in zip(ordered,ordered[1:])
             if times[a] is not None and times[b] is not None and times[b]>times[a]]
    cadence = float(np.median(steps)) if len(steps)>=3 else None
    from bisect import bisect_right
    occupied = sorted(occupied)
    for cue,target in zip(ordered,ordered[1:]):
        gap = target-cue
        if cadence and times[target] is not None and times[cue] is not None:
            if times[target]-times[cue] > cadence*(5 if extended else 3):
                continue
        skipped = gap>1
        middle = occupied[bisect_right(occupied,cue):bisect_right(occupied,target-1)]
        verified = len(motion)>target and '0' not in motion[cue+1:target+1]
        if gap>(5 if extended else 3) or middle and (gap_boxes is None or not verified):
            continue
        left,right = cues[cue],cues[target]
        if not right:
            continue
        partial = not (complete(left) and complete(right))
        left_valid = [r for r in left if r['id'] in geometry]
        right_valid = [r for r in right if r['id'] in geometry]
        if not left_valid or not right_valid or skipped and partial:
            continue
        if partial and not any(len(side)>=2 and all(len(torso_points(physical[r['id']]))>=3 for r in side)
                               for side in (left,right)):
            continue
        qa,_,_,sa = geometry[left_valid[0]['id']]
        qb,_,_,sb = geometry[right_valid[0]['id']]
        from .cue_origin import consecutive
        if not consecutive(qa,qb,gap):
            continue
        if sa is None or sb is None:
            offset = None
            continuous = not skipped and adjacent(qa,qb)
        else:
            offset = translation(qa,qb,sa,sb)
            continuous = (np.abs(sa-sb).mean()<=8 or offset is not None) if skipped else cue_continuous(qa['frame_signature'],qb['frame_signature'],verified=qb.get('transition_verified',False))
        if qa['view_shot']!=qb['view_shot'] or not (continuous or verified):
            continue
        edges = {}
        for a in left_valid:
            _,ba,ta,_ = geometry[a['id']]
            for b in right_valid:
                _,bb,tb,_ = geometry[b['id']]
                if middle:
                    from .cue_gaps import clear
                    if not clear(ba,bb,[gap_boxes.get(i,[None]) for i in middle]):
                        continue
                if not rejection(ba,bb,ta,tb,translation=offset):
                    edges[a['id'],b['id']] = body_similarity(scores,a,b)
        solo = verified and len(left)==len(right)==1 and not partial
        if gap>2 and solo:
            edges = {key:v for key,v in edges.items() if v>=max(threshold,settings['match_threshold'])}
        if gap>2 and not solo:
            # Long empty intervals only nominate two independently plausible
            # paths in a visually continuous shot with the same complete roster.
            from .crowd_context import pair
            if (len(left)!=2 or len(right)!=2 or not pair([physical[r['id']] for r in left])
                    or not pair([physical[r['id']] for r in right])):
                continue
            strong = [(a,b) for (a,b),s in edges.items() if s>=max(threshold,settings['match_threshold'])
                      and s-max((v for (x,y),v in edges.items() if (a==x)!=(b==y)),default=-1)>=margin]
            if len(strong)!=2 or len({a for a,b in strong})!=2 or len({b for a,b in strong})!=2:
                continue
            edges = {key:edges[key] for key in strong}
        if not partial:
            from .track_assignment import joint_links
            for a,b,value in joint_links(edges, physical, threshold, margin):
                links[a] = b,value
                incoming.add(b)
        if max(len(left),len(right)) > 4:
            continue
        for (a,b),value in edges.items():
            rival = max((s for (i,j),s in edges.items() if (i==a)!=(j==b)),default=-1.)
            if partial:
                from .crowd_context import pair
                # An incomplete rival must be physically separated at its own cue
                # and physically unable to take the other endpoint across the transition.
                def excluded(r, own, dest, reverse):
                    p = physical[r['id']]
                    if r['id'] in geometry:
                        return True
                    if not p.get('bounds') or pair([p,physical[own]]) is None:
                        return False
                    boxes = [p['bounds'],geometry[dest][1]]
                    torsos = [torso_points(p),geometry[dest][2]]
                    if reverse:
                        boxes.reverse()
                        torsos.reverse()
                    return bool(rejection(*boxes,*torsos,translation=offset))
                if not all(excluded(r,a,b,False) for r in left) or not all(excluded(r,b,a,True) for r in right):
                    continue
                left_q,_,left_torso,_ = geometry[a]
                right_q,_,right_torso,_ = geometry[b]
                if (left_q.get('query_only') or right_q.get('query_only') or
                        len(left_torso.keys() & right_torso.keys())<3 or rival!=-1. or
                        max(left_q.get('expected_people',0),right_q.get('expected_people',0),
                            left_q.get('detected_people',0),right_q.get('detected_people',0))>max(len(left),len(right))):
                    continue
            if a not in links and b not in incoming and value>=threshold and value-rival>=margin:
                links[a] = b,value
                incoming.add(b)
    lookup = {r['id']:r for r in rows}
    for start in sorted(set(links)-incoming):
        chain = [lookup[start]]
        strengths = []
        oid = start
        while oid in links:
            oid,strength = links[oid]
            chain.append(lookup[oid])
            strengths.append(strength)
        yield chain,strengths


def compatible_segments(chain, strengths, decisions, *, side=None, soft=()):
    """Only the interval between contradictory measured owners is ambiguous."""
    start = 0
    previous = None
    for i,row in enumerate(chain):
        if row['id'] not in decisions or row['id'] in soft:
            continue
        owner = decisions[row['id']].get('person')
        if owner is None:
            if decisions[row['id']].get('reason')=='unconfirmed_contact_face':
                continue
            if i>start:
                yield chain[start:i],strengths[start:i-1]
            start,previous = i+1,None
        elif previous is not None and previous[1]!=owner:
            j = previous[0]
            left, right = j+1, i
            if side:
                while left < right and side(chain[left], chain[j], chain[i]):
                    left += 1
                while right > left and side(chain[right-1], chain[i], chain[j]):
                    right -= 1
            yield chain[start:left],strengths[start:left-1]
            for member in chain[left:right]:
                decisions[member['id']] = dict(person=None,status='withheld',role='auxiliary',
                    reason='different_face_root',track_blocker=dict(reason='different_face_root',cue=row['cue']))
            start,previous = right,(i,owner)
        else:
            previous = i,owner
    if start<len(chain):
        yield chain[start:],strengths[start:len(chain)-1]


def plan(record, rows, seeds, decisions, settings, scores, guard, frozen, *, graph=None):
    """Name paths only from strict roots. Anonymous paths stay scene-local."""
    from .body_identity import copresent, independent
    from .body_origins import physical_key
    roots = {r['id']:owner for owner,bank in seeds.items() for r in bank}
    anonymous = {}
    split_sides = {}
    def side(row, own, other):
        if own['id'] not in roots or other['id'] not in roots:
            return False
        score = body_similarity(scores,row,own)
        rival = body_similarity(scores,row,other)
        if score >= settings['match_threshold'] and score-rival >= max(.025,settings['ambiguity_margin']):
            split_sides[row['id']] = (own['id'], other['id'])
            return True
        return False
    soft = {r['id'] for r in rows if not r.get('face_anchor') and
            decisions.get(r['id'],{}).get('reason') == 'measured_face_association'}
    root_rows = {r['id']: r for bank in seeds.values() for r in bank}
    if graph is None:
        graph = paths(rows,settings,scores,record.get('occupied_cues',()))
    segments = (part for chain,strengths in graph
                for part in compatible_segments(chain,strengths,decisions,side=side,soft=soft))
    for chain,strengths in segments:
        known = {roots[r['id']] for r in chain if r['id'] in roots}
        if not known:
            if len(independent(chain,settings))>=2:
                key = uuid.uuid5(uuid.NAMESPACE_URL,'anonymous-track:'+physical_key(record,chain[0]))
                for row in chain:
                    prior = decisions.get(row['id'])
                    if prior is None:
                        anonymous[row['id']] = str(key)
                    elif prior.get('person') is not None:
                        prior['anonymous_fragment'] = str(key)
            continue
        owner = next(iter(known))
        # Nearest roots on either side dominate more distant roots on that side.
        left_routes, right_routes = {}, {}
        for indices, routes, step in ((range(len(chain)),left_routes,1),
                                      (range(len(chain)-1,-1,-1),right_routes,-1)):
            root_id = None
            for i in indices:
                if chain[i]['id'] in roots:
                    root_id, position, floor = chain[i]['id'], i, 1.
                elif root_id is not None:
                    floor = min(floor, strengths[i-1 if step==1 else i])
                    routes[i] = (floor, -abs(chain[i]['cue']-chain[position]['cue']), root_id)
        contact = {j for j,r in enumerate(chain) if decisions.get(r['id'],{}).get('reason')=='unconfirmed_contact_face'}
        indices = {r['id']:j for j,r in enumerate(chain)}
        for i,row in enumerate(chain):
            weak = decisions.get(row['id']) if row['id'] in soft else None
            if (row['id'] in decisions and not weak or weak and weak['person']==owner or
                    copresent([row],seeds[owner]) or not guard.allows(row,seeds[owner],owner)):
                continue
            bracketed = i in left_routes and i in right_routes
            routes = [bank[i] for bank in (left_routes,right_routes)
                      if i in bank and (bank[i][1]>=-settings.get('contact_max_cues',12) or bracketed)]
            if contact and not bracketed:
                routes = [route for route in routes if not any(
                    min(i,indices[route[2]])<j<max(i,indices[route[2]]) for j in contact)]
            if not routes:
                continue
            floor, _, root_id = max(routes)
            ranked = frozen.rank(row,guard)
            rival, rival_owner = max(((v[5],v[2]) for v in ranked if v[2]!=owner),default=(-1.,None))
            if floor-rival < max(.025,settings['ambiguity_margin']):
                continue
            if weak:
                measured_owner = weak['person']
                proof = dict(face_owner=measured_owner, track_owner=owner, track_root=root_id)
                from .independent_evidence import unit
                endpoints = [root_rows[route[i][2]] for route in (left_routes,right_routes) if i in route]
                units = {unit(dict(scan=r['scan'],seconds=r['seconds'],quality=r.get('face_quality') or '{}'))
                         for r in endpoints}
                if len(units)<2 or min(route[i][0] for route in (left_routes,right_routes) if i in route)-rival < max(.025,settings['ambiguity_margin']):
                    transition(weak, person=None,status='withheld',reason='weak_face_track_conflict',face_track=proof)
                    continue
                proof['witness_ids'] = [r['id'] for r in endpoints]
            decisions[row['id']] = dict(person=owner,status='accepted',role='auxiliary',
                reason='local_body_track',root=root_id,track_floor=floor,runner=rival,rival=rival_owner,
                threshold=settings.get('track_similarity_threshold') if settings.get('track_similarity_threshold') is not None else settings['cohesion_threshold'],
                required_margin=max(.025,settings['ambiguity_margin']))
            if weak:
                decisions[row['id']]['face_track'] = proof
            if row['id'] in split_sides:
                decisions[row['id']]['conflict_endpoints'] = split_sides[row['id']]
    return anonymous


def claim_fragments(rows,anonymous,decisions,frozen,guard,settings):
    """Challenge an entire anonymous path against independent frozen face-seeded modes."""
    from .body_identity import independent
    if not anonymous or not frozen or not frozen.seeds:
        return
    from .body_identity import quality
    components = defaultdict(list)
    for row in rows:
        key = anonymous.get(row['id']) or decisions.get(row['id'],{}).get('anonymous_fragment')
        if key:
            components[key].append(row)
    for fragment,members in components.items():
        queries = [r for r in members if r['id'] in anonymous]
        votes = independent(queries,settings)
        if len(votes)<2:
            continue
        known = {decisions[r['id']]['person'] for r in members if r['id'] in decisions}
        rankings = {r['id']:{v[2]:v for v in frozen.rank(r,guard)} for r in queries}
        common = set.intersection(*(set(bank) for bank in rankings.values()))
        if known:
            common &= known if len(known)==1 else set()
        options = []
        for owner in sorted(common):
            matches = [rankings[r['id']][owner] for r in queries]
            if any(v[1]<settings['cohesion_threshold'] or frozen.support.get(id(v[3]),getattr(v[3],'support',len(v[3])))<settings['attach_min_support']
                   for v in matches):
                continue
            def rival(oid):
                return max((v[5] for p,v in rankings[oid].items() if p!=owner),default=-1.)
            if any(rival(r['id'])>=v[0]+settings['ambiguity_margin'] for r,v in zip(queries,matches)):
                continue
            # In a crowded cue the other pose may explain the very strong
            # neighbouring samples. Do not propagate an average across it.
            if any((quality(r).get('detected_people', 0) > 1 or quality(r).get('expected_people', 0) > 1)
                   and (not v[4] or v[0] - rival(r['id']) < settings['ambiguity_margin'])
                   for r,v in zip(queries,matches)):
                continue
            mean = sum(rankings[r['id']][owner][0] for r in votes)/len(votes)
            # A rival identity must explain the same physical votes. An
            # ineligible owner cannot explain that cue; keep the per-cue veto above.
            peers = set().union(*(rankings[r['id']] for r in votes)) - {owner}
            runner = max((sum(rankings[r['id']][p][5] if p in rankings[r['id']] else -1.
                              for r in votes)/len(votes) for p in peers), default=-1.)
            if mean>=settings['match_threshold'] and mean-runner>=settings['ambiguity_margin']:
                options.append((owner,mean,runner))
        segments = []
        if len(options)==1:
            owner,mean,runner = options[0]
            segments.append((queries,owner,mean,runner,len(votes)))
        elif len(known)<=1:
            from itertools import groupby
            # A difficult observation is a boundary. Each side must have its own
            # independently supported, separated bank at every cue it claims.
            def winner(row):
                if row['id'] not in anonymous:
                    return None
                ranking = rankings[row['id']]
                valid = []
                for p,v in ranking.items():
                    rival = max((w[5] for k,w in ranking.items() if k!=p),default=-1.)
                    if v[4] and (not known or p in known) and v[0]-rival>=settings['ambiguity_margin']:
                        valid.append(p)
                return valid[0] if len(valid)==1 else None
            for owner,group in groupby(sorted(members,key=lambda r:(r['cue'],r['id'])),winner):
                if owner is None:
                    continue
                part = list(group)
                witnesses = independent(part,settings)
                if len(witnesses)<max(2,settings['attach_min_support']):
                    continue
                mean = sum(rankings[r['id']][owner][0] for r in witnesses)/len(witnesses)
                runner = sum(max((v[5] for p,v in rankings[r['id']].items() if p!=owner),default=-1.)
                             for r in witnesses)/len(witnesses)
                segments.append((part,owner,mean,runner,len(witnesses)))
        for part,owner,mean,runner,support in segments:
            for row in part:
                decisions[row['id']] = dict(person=owner,status='accepted',role='auxiliary',
                    reason='fragment_body_attachment',fragment=fragment,score=mean,runner=runner,
                    witness_ids=[r['id'] for r in rankings[row['id']][owner][3][:8]],
                    fragment_support=support,threshold=settings['match_threshold'],
                    required_margin=settings['ambiguity_margin'])


def split_members(core, proposed, occupied, minimum):
    """Release a contiguous supported side only across a physical contradiction."""
    from .body_identity import independent
    destinations = {proposed[r['id']] for r in core if r['id'] in proposed}
    if len(destinations)==2:
        # Independently supported, disjoint prefix/suffix proposals. A measured
        # contradiction with each opposite owner guards the physical boundary.
        sides = sorted(([r for r in core if proposed.get(r['id'])==p] for p in destinations),
                       key=lambda rows:min(r['cue'] for r in rows))
        left,right = sides
        if (len(independent(left,minimum))<max(2,minimum['attach_min_support']) or
                len(independent(right,minimum))<max(2,minimum['attach_min_support'])):
            return set()
        end = max(r['cue'] for r in left)
        start = min(r['cue'] for r in right)
        if (end>=start or any(r['id'] not in proposed and not end<r['cue']<start for r in core)
                or not any(occupied(r,proposed[right[0]['id']]) for r in left)
                or not any(occupied(r,proposed[left[0]['id']]) for r in right)):
            return set()
        return {r['id'] for side in sides for r in side}
    if len(destinations)!=1:
        return set()
    target = destinations.pop()
    yes = [r for r in core if proposed.get(r['id'])==target]
    no = [r for r in core if proposed.get(r['id'])!=target]
    if not yes or not no or len(independent(yes,minimum))<max(2,minimum['attach_min_support']):
        return set()
    ordered = sorted(core,key=lambda r:r['cue'])
    from itertools import groupby
    runs = [(matched,list(rows)) for matched,rows in groupby(ordered,lambda r:r['id'] in proposed)]
    if len(runs)==3 and runs[0][0] and runs[2][0]:
        if all(len(independent(part,minimum))>=max(2,minimum['attach_min_support'])
               for _,part in (runs[0],runs[2])) and not any(occupied(r,target) for r in yes):
            return {r['id'] for r in yes}
    before = max(r['cue'] for r in yes)<min(r['cue'] for r in no)
    after = max(r['cue'] for r in no)<min(r['cue'] for r in yes)
    boundary = (min if before else max)(no,key=lambda r:r['cue'])
    if not (before or after) or not occupied(boundary,target):
        return set()
    return {r['id'] for r in yes}
