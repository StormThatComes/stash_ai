"""Audit sparse attachments to a two-witness body core before publication."""
from collections import defaultdict
import json

from .body_attempts import transition
from .face_pose_points import pose_points


def review(rows, decisions, banks, scores, settings, graph, cuts):
    from .unopposed_claims import review as corroborate
    corroborate(rows, decisions, graph, settings, cuts, scores=scores)
    from .body_identity import independent, quality
    attachments = defaultdict(list)
    for row in rows:
        d = decisions[row['id']]
        if d.get('reason')=='body_core_attachment' and d['status']=='accepted':
            attachments[d['person']].append(row)
    risky = {owner:independent(bank,settings) for owner,bank in banks
             if attachments[owner] and decisions[bank[0]['id']].get('independent_support')==2}
    if not risky:
        return
    # Propagate continuity only through a measured adjacent path, never across a cut.
    linked,contested = set(),set()
    cuts = set(cuts)
    anchors = {r['id']:owner for owner,pair in risky.items() for r in pair}

    def check(segment):
        roots = {decisions[r['id']]['person'] for r in segment
                 if r.get('face_person') and decisions[r['id']].get('status')=='accepted'}
        owners = {anchors[r['id']] for r in segment if r['id'] in anchors}
        for r in segment:
            owner = decisions[r['id']].get('person')
            if owner in owners:
                linked.add((owner,r['id']))
                if roots-{owner}:
                    contested.add((owner,r['id']))

    for chain,_ in graph or ():
        segment = []
        for row in chain:
            if segment and (row['cue'] in cuts or segment[-1]['cue']+1!=row['cue']):
                check(segment)
                segment = []
            segment.append(row)
        check(segment)
    for owner,pair in risky.items():
        if len(pair)!=2:
            continue
        for row in attachments[owner]:
            d = decisions[row['id']]
            values = [float(scores.compare_query(row,[w])[0]) for w in pair]
            shot = quality(row).get('view_shot')
            adjacent = {w['id'] for w in pair if shot is not None and w.get('scan')==row.get('scan')
                        and quality(w).get('view_shot')==shot and abs(w['cue']-row['cue'])==1
                        and max(w['cue'],row['cue']) not in cuts}
            d['two_anchor_review'] = dict(scores=values, adjacent=len(adjacent),
                independent=len(independent([row,*pair],settings))==3,
                weak=min(values)<max(settings['match_threshold'], settings['cohesion_threshold']))
            if len(attachments[owner])<=2:
                continue
            pose = json.loads(row.get('geometry') or '{}')
            if (row.get('face') or not pose.get('bounds') or not pose.get('keypoints')
                    or pose_points(pose,count=3) or not pose_points(pose)):
                continue
            same = bool(adjacent)
            path = (owner,row['id'])
            conflict = path in contested or bool(d.get('query_owner') and d['query_owner']!=owner)
            stable = path in linked or same
            d['small_core'] = dict(scores=values,continuous=stable,face_conflict=conflict,
                                   attachments=len(attachments[owner]))
            if (not conflict and stable and
                    min(values)>=max(settings['match_threshold'],settings['cohesion_threshold'])):
                continue
            fragment = d.get('anonymous_fragment')
            transition(d, person=fragment, status='provisional' if fragment else 'withheld',
                       reason='small_core_pending', role='auxiliary')
            d.update(candidate_owner=owner,track_blocker=dict(reason='competing_transition',cue=row['cue']))
