"""Attach pose-limited faces only to previously established anchor identities.

Attachments are not reference samples, new identities, or merge votes.
"""
import json
import uuid

from .clustering import _groups, vector, co_presence_allows, matching_policy
from .database import encoded
from .evidence_cache import current as evidence_for
from .parallel_scores import scored_rows, contributions
from .pose_policy import anchor_sql,restricted,query_allows
from .progress import tracking
from .ranking import best_two
from .reference_usage import ReferenceUsage
from .view_prototypes import confirmed_views, pose_view, pose_matches
from .replay_addresses import address


def contested_entry(db, row, ranked, settings, qualifying=None, eligible_scores=None):
    """A borderline or locally contested remote witness needs corroboration."""
    if not ranked:
        return False
    score, owner, group, _ = ranked[0]
    if len(group.sample_ids) != 1:
        return False
    threshold, margin = settings['match_threshold'], settings['ambiguity_margin']
    borderline = score < threshold + margin
    close_rival = (len(ranked) > 1 and ranked[1][0] >= threshold
                   and score - ranked[1][0] < 2 * margin)
    if not borderline and not close_rival:
        return False
    from .reference_roles import strict_sql
    rival = ranked[1][1] if close_rival else None
    # rank_person retains two owners. The runner-up can itself be remote
    # and hide a competitive local identity just below it. Only consider
    # alternatives which passed the actual match and cohesion checks.
    contenders = {owner}
    if close_rival:
        contenders.add(rival)
        contenders.update(p for p, mean in (eligible_scores or {}).items()
                          if mean >= threshold and score - mean < 2 * margin)
    local = {r[0] for r in db.execute(
        'SELECT DISTINCT m.person FROM observations o JOIN members m ON m.observation=o.id '
        'WHERE o.scan=? AND o.id!=? AND o.rejected IS NULL AND '
        'm.person IN (SELECT value FROM json_each(?)) AND ' + strict_sql(),
        (row['scan'], row['id'], encoded(sorted(contenders))))}
    if owner in local:
        return False
    if local:
        return True
    if not borderline:
        return False
    # Another independently matched view may have been collapsed by rank_person.
    # Require distinct times AND pixels, never another query awaiting publication.
    from .independent_evidence import count
    ids = set((qualifying or {}).get(owner, ())) | set(group.sample_ids)
    ids.discard(row['id'])
    witnesses = list(db.execute(
        'SELECT o.scan,o.seconds,o.quality FROM observations o '
        'WHERE o.id IN (SELECT value FROM json_each(?)) AND o.rejected IS NULL',
        (encoded(sorted(ids)),)))
    return not any(w['scan'] == row['scan'] for w in witnesses) and count(witnesses) < 2


def apply_auxiliary(database, selected, config, *, progress=None, reference_groups=None, reference_views=(),
                    reference_confirmations=()):
    grouping, settings = config.data['clustering'], config.data['recognition']
    if not selected:
        return
    db, policy = database.connection, matching_policy(config)
    if restricted(grouping):
        condition = 'NOT (' + anchor_sql('o', grouping) + ')'
    else:
        # Weak detections and faces demoted during replay cannot seed an identity,
        # even when ordinary faces have no additional anchor quality floors.
        condition = "json_extract(o.quality,'$.query_only')"
        scans = encoded([item['scan'] for item in selected])
        if not db.execute(f'SELECT 1 FROM observations o WHERE o.scan IN (SELECT value FROM json_each(?)) '
                          f'AND o.rejected IS NULL AND {condition} LIMIT 1', (scans,)).fetchone():
            return
    cache = evidence_for(db)
    first = db.execute('SELECT scope,namespace FROM scans WHERE id=?', (selected[0]['scan'],)).fetchone()
    usage = ReferenceUsage(grouping['max_reference_bytes'], progress)
    if reference_groups is None:
        groups = _groups(db, first['scope'], first['namespace'], grouping, usage=usage, stage='auxiliary')
    else:
        groups = reference_groups
        usage.begin('auxiliary')
        for group in groups:
            usage.add(group.samples,people=1,kind='Shared strict')
    for view in reference_views:
        usage.add(view.group.samples,kind='Shared view')
    if grouping['view_prototypes_enabled'] and grouping['auxiliary_matching']:
        from .global_views import catalogue
        from .clustering import Group
        cohorts=catalogue(db,config,*first,usage=usage,policy=policy,minimum=1,complete=True)
        for view in reference_confirmations:
            usage.add(view.examples,kind='Historical confirmation evidence')
        groups=list(groups)+[Group(v.group.identifier,v.examples,True,v.support)
                            for v in tuple(cohorts)+tuple(reference_confirmations)]
    for item in selected:
        scan = item['scan']
        rows = db.execute(
            f'SELECT o.* FROM observations o WHERE o.scan=? AND o.rejected IS NULL '
            f'AND {condition} ORDER BY o.cue,o.geometry,o.embedding,o.id', (scan,))
        total = db.execute(
            f'SELECT COUNT(*) FROM observations o WHERE o.scan=? AND o.rejected IS NULL '
            f'AND {condition}', (scan,)).fetchone()[0]
        with tracking(scored_rows(rows, groups, settings['match_threshold'] - settings['ambiguity_margin']),
                      'Attach auxiliary face observations', unit='observation', total=total) as tracked:
            for row, frozen in tracked:
                person, status, reason, scores = None, 'withheld', 'auxiliary_unmatched', []
                confirmation=None
                ranking = {}
                if not query_allows(row['quality'],grouping):
                    reason='auxiliary_visibility_insufficient'
                elif grouping['auxiliary_matching'] and groups:
                    query = cache.vector(row) if cache is not None else vector(row)
                    ranked = []
                    qualifying = {}
                    eligible_scores = {}
                    for group, mean, low in contributions(
                            groups, query, frozen, len(groups),
                            settings['match_threshold'] - settings['ambiguity_margin'],
                            exact=(lambda g, q: cache.scores(g, q, row['id'])) if cache is not None else None):
                        prior = ranking.get(group.identifier)
                        if prior is None or mean > prior['score']:
                            ranking[group.identifier] = dict(owner=group.identifier, score=mean, minimum=low,
                                                             support=len(group.sample_ids))
                        if low >= grouping['cohesion_threshold']:
                            if mean >= settings['match_threshold']:
                                qualifying.setdefault(group.identifier, set()).update(group.sample_ids)
                                eligible_scores[group.identifier] = max(mean, eligible_scores.get(group.identifier, -1.))
                            from .global_views import rank_person
                            rank_person(ranked, (mean, group.identifier, group, low))
                    scores = [entry[0] for entry in ranked[:2]]
                    if ranked and ranked[0][0] >= settings['match_threshold']:
                        if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < settings['ambiguity_margin']:
                            reason = 'auxiliary_ambiguous'
                        elif contested_entry(db, row, ranked, settings, qualifying, eligible_scores):
                            reason = 'auxiliary_unconfirmed_entrant'
                        elif co_presence_allows(db, row, ranked[0][2], groups, query, config):
                            from .anchor_views import _competing_anchor
                            if not _competing_anchor(groups,ranked[0][1],query,ranked[0][0],settings['ambiguity_margin']):
                                person, status, reason = ranked[0][1], 'pending', 'auxiliary_identity'
                                confirmation=dict(format=1,frozen=True,identity=person,
                                    support_ids=ranked[0][2].sample_ids,score=ranked[0][0], minimum=ranked[0][3],
                                    ambiguity_margin=settings['ambiguity_margin'],
                                    **({'rival_cluster':ranked[1][1]} if len(ranked)>1 else {}),
                                    match_threshold=settings['match_threshold'],cohesion_threshold=grouping['cohesion_threshold'])
                            else:
                                reason='auxiliary_ambiguous'
                        else:
                            reason = 'auxiliary_co_presence'
                elif not grouping['auxiliary_matching']:
                    reason = 'auxiliary_disabled'
                candidate = str(uuid.uuid5(uuid.UUID(row['id']), policy))
                db.execute('INSERT INTO candidates VALUES (?,?,?,?,?,?)',
                           (candidate, scan, policy, person, status,
                            encoded({'observation': row['id'], 'reason': reason, 'scores': scores,
                                     'strict_confirmation':confirmation,
                                     'owner_ranking':sorted(ranking.values(),key=lambda v:(-v['score'],v['owner']))[:16],
                                     'owner_count':len(ranking),
                                     'policy': policy, 'representative_limit': grouping['max_samples_per_person']})))
    from .decision_resolution import resolve_pending
    resolve_pending(db, policy, config)
    # Duplicate detections at the same scene/time are only one support vote.
    source = (f'FROM candidates c JOIN observations o ON o.id={address(db, "c")} '
              "WHERE c.policy=? AND c.status='pending' "
              "AND json_extract(c.payload,'$.reason')='auxiliary_identity'")
    from collections import defaultdict
    from .independent_evidence import Votes
    votes=defaultdict(Votes)
    for row in db.execute(f'SELECT c.person,o.scan,o.seconds,o.quality {source}',(policy,)):
        votes[row['person']].add(row)
    supporters=[(person,len(support)) for person,support in votes.items()]
    eligible = {person for person, count in supporters if count >= grouping['auxiliary_min_support']}
    with db:
        for person, _ in supporters:
            if person in eligible:
                db.execute("UPDATE candidates SET status='accepted' WHERE person=? AND policy=? "
                           "AND json_extract(payload,'$.reason')='auxiliary_identity'", (person, policy))
            else:
                db.execute("UPDATE candidates SET person=NULL,status='withheld',"
                           "payload=json_set(payload,'$.reason','auxiliary_insufficient_support') "
                           "WHERE person=? AND policy=? AND json_extract(payload,'$.reason')='auxiliary_identity'",
                           (person, policy))
        db.execute(f'INSERT OR IGNORE INTO members(observation,person) '
                   f'SELECT {address(db, "c")},c.person FROM candidates c '
                   "WHERE c.policy=? AND c.status='accepted' "
                   "AND json_extract(c.payload,'$.reason')='auxiliary_identity'", (policy,))
    if config.data['detection'].get('small_query_min_pixels') is not None or config.data['detection'].get('mesh_retry_query_only'):
        from .face_recovery import enforce
        enforce(db,policy)
    if (grouping['view_prototypes_enabled'] or reference_views) and grouping['auxiliary_matching']:
        _attach_confirmed_views(db, selected, config, policy, groups, usage, cache,reference_views)


def distinct_anchored_peers(db, row, grouping, reflection_threshold):
    import math
    def box(record):
        try:
            x,y,w,h = json.loads(record['geometry'])[:4]
            if min(w,h)>0 and all(math.isfinite(n) for n in (x,y,w,h)):
                return x,y,x+w,y+h
        except (ValueError,TypeError):
            pass
        return None
    from .reference_roles import strict_sql
    current = box(row)
    if current is None:
        return {}
    query = vector(row)
    taken = {}
    for peer in db.execute("SELECT o.id,o.geometry,o.dimensions,o.embedding,m.person FROM observations o JOIN members m ON m.observation=o.id "
            "WHERE o.scan=? AND o.cue=? AND o.id<>? AND o.rejected IS NULL AND "+anchor_sql('o',grouping)+
            " AND "+strict_sql(),(row['scan'],row['cue'],row['id'])):
        other = box(peer)
        if other is None or float(query @ vector(peer))>=reflection_threshold:
            continue
        if any(min(current[i+2],other[i+2])<=max(current[i],other[i]) for i in (0,1)):
            taken.setdefault(peer['person'],[]).append(peer['id'])
    return taken


def _view_probe(db, candidate, reason):
    db.execute(
        "UPDATE candidates SET payload=json_set(payload,'$.auxiliary_view_probe',?) "
        'WHERE id=?', (reason, candidate))


def _attach_confirmed_views(db, selected, config, policy, anchors, usage, cache, extra_views=()):
    """A second, frozen pass: no new view evidence can promote another view.

    Only independently supported *anchor-matched* profiles are prototypes.
    Late matches are never used to train these prototypes in this replay.
    """
    from .replay_intervention import allow
    if not allow('auxiliary_view_query'):
        return
    grouping, settings = config.data['clustering'], config.data['recognition']
    views = (confirmed_views(db, policy, grouping,
                            remaining_bytes=grouping['max_reference_bytes'] - usage.bytes,complete=True,include_local=True)
             if grouping['view_prototypes_enabled'] else ())
    views=tuple({(v.group.identifier,v.pose,v.medoid):v for v in tuple(views)+tuple(extra_views)}.values())
    for view in views:
        db.execute(
            "UPDATE candidates SET payload=json_set(payload,"
            "'$.auxiliary_view_seeded',coalesce(json_extract(payload,'$.auxiliary_view_seeded'),0)+1) "
            f'WHERE policy=? AND {address(db, "candidates")}=?',
            (policy, view.medoid))
    db.execute(
        "UPDATE candidates SET payload=json_set(payload,'$.auxiliary_view_probe',"
        "'no_confirmed_prototype') WHERE policy=? AND status='withheld' "
        "AND json_extract(payload,'$.reason')='auxiliary_unmatched'",
        (policy,))
    if not views:
        return
    groups = [view.group for view in views]
    by_group = {id(view.group): view for view in views}
    threshold = max(settings['match_threshold'], grouping['view_match_threshold'])
    margin = max(settings['ambiguity_margin'], grouping['view_ambiguity_margin'])
    for item in selected:
        scan = item['scan']
        source = (f'FROM candidates c JOIN observations o ON o.id={address(db, "c")} '
                  "WHERE c.scan=? AND c.policy=? AND c.status='withheld' "
                  "AND json_extract(c.payload,'$.reason') IN ('auxiliary_ambiguous','auxiliary_unmatched','prior_attachment_query','insufficient_match_or_cohesion',"
                  "'candidate_group','anchor_view_insufficient_support','global_view_insufficient_support')")
        rows = db.execute("SELECT o.*,c.id AS candidate,json_extract(c.payload,'$.reason') AS prior_reason " + source +
                          ' ORDER BY o.cue,o.geometry,o.embedding,o.id', (scan, policy))
        total = db.execute('SELECT COUNT(*) ' + source, (scan, policy)).fetchone()[0]
        with tracking(scored_rows(rows, groups, threshold-margin),
                      'Match confirmed identity views', unit='observation', total=total) as tracked:
            for row, frozen in tracked:
                _view_probe(db, row['candidate'], 'below_match_or_cohesion')
                query = cache.vector(row) if cache is not None else vector(row)
                # Multiple prototypes of one person must *not* consume both
                # best/second-best slots and hide another person's rival view.
                by_person = {}
                saw_cohesion = False
                for group, mean, lowest in contributions(
                        groups, query, frozen, len(groups), threshold-margin,
                        exact=(lambda g, q: cache.scores(g, q, row['id'])) if cache is not None else None):
                    if lowest < grouping['view_cohesion_threshold']:
                        saw_cohesion = True
                        continue
                    view = by_group[id(group)]
                    if getattr(view,'local_scan',None) not in (None,scan) or not pose_matches(row['geometry'],view.pose):
                        continue
                    previous = by_person.get(group.identifier)
                    if previous is None or (mean, view.identifier) > (previous[0], previous[2].identifier):
                        by_person[group.identifier] = (mean, group, view, lowest)
                occupied = {}
                if row['prior_reason']=='auxiliary_ambiguous':
                    occupied = distinct_anchored_peers(db,row,grouping,settings['cooccurrence_merge_threshold'])
                    for other in occupied:
                        by_person.pop(other,None)
                ranked = sorted(by_person.items(), key=lambda item: (-item[1][0], item[0]))
                if not ranked:
                    if saw_cohesion:
                        _view_probe(db, row['candidate'], 'below_cohesion_threshold')
                    continue
                if ranked[0][1][0] < threshold:
                    _view_probe(db, row['candidate'], 'below_match_threshold')
                    continue
                _view_probe(db, row['candidate'], 'ambiguous_identity')
                if len(ranked) > 1 and ranked[0][1][0]-ranked[1][1][0] < margin:
                    continue
                person, (score, group, view, lowest) = ranked[0]
                if not pose_matches(row['geometry'],view.pose):
                    _view_probe(db, row['candidate'], 'pose_mismatch')
                    continue
                from .anchor_views import _competing_anchor
                if _competing_anchor((g for g in anchors if g.identifier not in occupied),person,query,score,margin):
                    _view_probe(db,row['candidate'],'competing_identity')
                    continue
                if not co_presence_allows(db, row, group, groups, query, config,
                                          peer_threshold=threshold,
                                          cohesion_threshold=grouping['view_cohesion_threshold'],
                                          resolved_peers={oid for ids in occupied.values() for oid in ids}):
                    _view_probe(db, row['candidate'], 'co_presence')
                    continue
                proof = {**({'previous_reason':'auxiliary_ambiguous','occupied_rivals':occupied} if row['prior_reason']=='auxiliary_ambiguous' else {}),
                         'pose': view.pose, 'medoid': view.medoid, 'authority': view.authority,
                         'anchor_verified_support': view.support_count,
                         'support_examples': list(view.support),
                         'match_score': score, 'threshold': threshold, 'minimum': lowest,
                    'cohesion_threshold': grouping['view_cohesion_threshold'],
                    **({'rival_cluster': ranked[1][0], 'runner': ranked[1][1][0]} if len(ranked)>1 else {}),
                         'ambiguity_margin': margin}
                db.execute("UPDATE candidates SET person=?,status='pending',"
                           "payload=json_set(payload,'$.reason','view_identity_pending',"
                           "'$.view_prototype',json(?),'$.scores',json(?),"
                           "'$.auxiliary_view_probe','pending_support') WHERE id=?",

                           (person, encoded(proof),
                            encoded([item[1][0] for item in ranked[:2]]), row['candidate']))
    from .decision_resolution import resolve_pending
    resolve_pending(db, policy, config)
    # A single false near-neighbour cannot establish a new view attachment.
    from .query_support import eligible
    source = (f'FROM candidates c JOIN observations o ON o.id={address(db, "c")} '
              "WHERE c.policy=? AND c.status='pending' "
              "AND json_extract(c.payload,'$.reason')='view_identity_pending'")
    rows=lambda:db.execute("SELECT o.id,o.scan,o.seconds,o.quality,o.dimensions,o.embedding,c.person,json_extract(c.payload,'$.view_prototype.medoid') AS medoid "+source+
                    ' ORDER BY o.embedding,o.geometry,o.id',(policy,))
    supported=eligible(rows,config,key=lambda r:r['person'],prototype=lambda r:r['medoid'])
    with db:
        db.execute("UPDATE candidates SET status='accepted',payload=json_set(payload,'$.reason','view_identity') "
            "WHERE policy=? AND status='pending' AND json_extract(payload,'$.reason')='view_identity_pending' "
            f"AND {address(db, 'candidates')} IN (SELECT value FROM json_each(?))",(policy,encoded(sorted(supported))))
        db.execute("UPDATE candidates SET person=NULL,status='withheld',"
                   "payload=json_set(payload,'$.reason','view_insufficient_support') "
                   "WHERE policy=? AND status='pending' "
                   "AND json_extract(payload,'$.reason')='view_identity_pending'", (policy,))
        db.execute(
            "UPDATE candidates SET payload=json_set(payload,'$.auxiliary_view_probe','accepted') "
            "WHERE policy=? AND json_extract(payload,'$.reason')='view_identity'",
            (policy,))
        db.execute(
            "UPDATE candidates SET payload=json_set(payload,'$.auxiliary_view_probe','insufficient_support') "
            "WHERE policy=? AND json_extract(payload,'$.reason')='view_insufficient_support'",
            (policy,))
        db.execute(f'INSERT OR IGNORE INTO members(observation,person) '
                   f'SELECT {address(db, "c")},c.person FROM candidates c '
                   "WHERE c.policy=? AND c.status='accepted' "
                   "AND json_extract(c.payload,'$.reason')='view_identity'", (policy,))

