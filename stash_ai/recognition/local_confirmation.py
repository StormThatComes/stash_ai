"""Query-only corroboration against immutable, independently supported sources."""
from collections import defaultdict

from .body_attempts import transition


def alternate(group, target, cuts):
    """Two independent returns to a known face, without crossing a shot boundary."""
    events = sorted((r['cue'], side) for side, rows in enumerate((group, target)) for r in rows)
    cuts = sorted(cuts)
    previous = None
    changes = 0
    for cue, side in events:
        if previous is not None:
            if cue == previous[0] and side != previous[1]:
                return False
            if any(previous[0] < cut <= cue for cut in cuts):
                changes = 0
            elif previous[1] != side:
                changes += 1
        if changes >= 3:
            return True
        previous = cue, side
    return False


def attach(groups, seeds, decisions, settings, scores, guard, cuts):
    """Only provisional, never accepted, cores can be entirely demoted to attachments."""
    from .body_identity import independent, copresent
    from .body_seed_modes import FrozenSeeds
    if not seeds or not groups or not settings.get('tracklet_matching'):
        return
    candidates = []
    banks = {owner:list(rows) for owner, rows in seeds.items() if rows}
    for group in groups:
        d = decisions[group[0]['id']]
        if d['status']=='provisional' and d['reason']=='body_scene_core':
            candidates.append(group)
        banks.setdefault(d['person'], []).extend(group)
    if not candidates:
        return
    modes = FrozenSeeds(banks, scores, settings)
    for group in candidates:
        source = decisions[group[0]['id']]['person']
        if (source in seeds or len(independent(group,settings)) < 2 or
                any(r.get('face_person') or decisions[r['id']]['person']!=source for r in group)):
            continue
        proposals = []
        for row in group:
            rank = [entry for entry in modes.rank(row,guard) if entry[2]!=source]
            if not rank:
                break
            mean,low,owner,mode,valid,_ = rank[0]
            other = max((x[5] for x in rank[1:]), default=-1.)
            if (not valid or owner not in seeds or low-other < settings['ambiguity_margin']
                    or low < settings['match_threshold'] or copresent(group,banks[owner])):
                break
            refs = independent([r for r in mode if r.get('face_anchor') and r.get('face_person')==owner],settings)
            if len(refs)<max(settings['min_support'], len(group)+1) or not alternate(group,refs,cuts):
                break
            proposals.append((owner,mean,low,other,refs))
        if len(proposals)!=len(group) or len({p[0] for p in proposals})!=1:
            continue
        for row,(owner,mean,low,runner,refs) in zip(group,proposals):
            transition(decisions[row['id']], person=owner, status='accepted', role='auxiliary',
                       reason='alternating_face_body_attachment', score=mean, minimum=low, runner=runner,
                       threshold=settings['match_threshold'], required_margin=settings['ambiguity_margin'],
                       reference_count=len(refs), witness_ids=[r['id'] for r in refs[:8]], anonymous_fragment=source)


def final_pairs(stream, supported, diagnostics, required, config, origins):
    """Two previously distinct targets may corroborate each other after an alias.

    Restrict the exception to an entire two-query family in one scan. This
    tests the actual pair instead of requiring a third observed centre.
    """
    import numpy as np
    from .independent_evidence import count
    from .clustering import vector
    pending = defaultdict(list)
    size = 0
    for row in stream():
        family = pending[row['person']]
        if len(family) < 3:
            size += 2048 + len(row['embedding']) + len(row['quality'] or '')
            if size > config.data['clustering']['max_reference_bytes']//4:
                return
            family.append(dict(row))
    threshold = max(config.data['clustering']['view_cohesion_threshold'],
                    config.data['clustering']['view_match_threshold'], config.data['recognition']['match_threshold'])
    for owner, rows in pending.items():
        for row in rows:
            if row['id'] in supported:
                continue
            others = [r for r in rows if r['id'] != row['id']]
            info = diagnostics.setdefault(row['id'], {})
            info.update(canonical_owner=owner, prior_owners=sorted(origins.get(row['id'], ())),
                        other_cues=[r['cue'] for r in others if r['scan']==row['scan'] and 'cue' in r],
                        mutual_reason=('no_second_query' if not others else 'requires_more_support'
                                       if required[owner] > 2 else 'outside_mutual_pair'))
        if len(rows)!=2 or required[owner]!=2 or any(r['id'] in supported for r in rows):
            continue
        a,b = rows
        score = float(np.dot(vector(a),vector(b)))
        sources = [set(origins.get(r['id'], ())) for r in rows]
        reason = ('different_scan' if a['scan']!=b['scan'] else 'duplicate_vote' if count(rows)<2 else
                  'shared_or_unknown_origin' if not all(sources) or sources[0] & sources[1] else
                  'below_pair_threshold' if score<threshold else 'confirmed_pair')
        for row, source in zip(rows,sources):
            diagnostics[row['id']] = dict(diagnostics.get(row['id'],{}), mutual_score=score,
                mutual_threshold=threshold, mutual_reason=reason, prior_owners=sorted(source),
                canonical_owner=owner)
            if reason=='confirmed_pair':
                supported.add(row['id'])
                diagnostics[row['id']].update(independent_support=2, minimum_query_support=2)
