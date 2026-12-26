"""Frozen strict appearance cohorts shared across selected scenes.

View-only members never train the catalogue. Identity consolidation requires
complete frozen strong components from independently supported cohorts; the
frozen nomination graph is not recomputed after a merge, preventing chaining.
"""
from .resource_errors import ResourceLimit
from dataclasses import dataclass, replace
from collections import deque
import time

from .clustering import Group, _groups, co_presence_allows, matching_policy, vector
from .database import encoded
from .identity_merges import canonical, redirect_candidates
from .pose_policy import anchor_sql
from .reference_roles import strict_sql
from .reference_usage import ReferenceUsage
from .replay_addresses import address
from .progress import tracking
from .scoring import comparisons,scoped
from .view_prototypes import pose_matches,add_cohort,coverage_threshold,supported_cohorts,witness_limit


@dataclass(frozen=True)
class IdentityView:
    group: Group
    pose: str
    medoid: str
    support: tuple
    support_count: int
    examples: tuple
    authority: str = 'strict'
    promotion: object = None
    source_scenes: tuple = ()
    scene_sources: tuple = ()

    @property
    def source_ids(self):
        return tuple(dict.fromkeys(self.support+tuple(i for _,ids in self.scene_sources for i in ids)+
            tuple((self.promotion or {}).get('source_reference_ids',()))))


def _catalogue(db, config, scope, namespace, *, usage, policy=None, excluded_scenes=(), scan_policy=None,
              complete=False, minimum=None,owner_filter=None, omit=None):
    from .scan_heads import predicate as current_scan
    grouping = config.data['clustering']
    condition = '' if policy is None else 'AND c.policy=? AND c.status=\'accepted\' AND c.person=m.person '
    from .reference_compatibility import fallback_sql
    scan_condition = ('' if scan_policy is None else
        'AND (s.policy_sha=? OR '+fallback_sql(db,config,namespace)+') ')
    join = '' if policy is None else f'JOIN candidates c ON {address(db, "c")}=o.id '
    parameters = [scope, namespace, encoded(list(excluded_scenes))]
    if policy is not None:
        parameters.append(policy)
    if scan_policy is not None:
        parameters.append(scan_policy)
    owner_clause=''
    if owner_filter is not None:
        owner_clause=' AND m.person=? '
        parameters.append(owner_filter)
    rows = db.execute(
        'SELECT m.person,o.id,o.scan,o.seconds,o.geometry,o.dimensions,o.embedding,o.quality,s.scene '
        'FROM members m JOIN people p ON p.id=m.person JOIN observations o ON o.id=m.observation '
        'JOIN scans s ON s.id=o.scan ' + join +
        "WHERE p.scope=? AND p.namespace=? AND s.scene NOT IN (SELECT value FROM json_each(?)) "
        "AND s.scope=p.scope AND s.namespace=p.namespace AND s.status='complete' AND o.rejected IS NULL "
        'AND NOT EXISTS (SELECT 1 FROM identity_merges WHERE source=p.id) '
        'AND '+current_scan()+' AND ' + anchor_sql('o', grouping) +
        ' AND ' + strict_sql() + ' ' + condition + scan_condition + owner_clause +
        'ORDER BY m.person,CAST(s.scene AS INTEGER),s.scene,o.cue,o.seconds,o.geometry,o.embedding,o.id', parameters)
    result, owner, slots, cover, scratch = [], None, [], [], 0
    scene_minimum=max(grouping['view_min_support'],config.data['recognition']['min_merge_support'])

    def emit():
        if owner is None:
            return
        maximum=grouping['max_view_prototypes_per_person']
        for slot in supported_cohorts(slots,cover,minimum or grouping['view_min_support'],maximum,complete=complete,cohesion=grouping['view_cohesion_threshold'],primary=not complete):
            sample, medoid = slot.medoid()
            from .paged_references import pack
            examples=pack(slot.examples)
            usage.add(examples, kind='Global view evidence')
            result.append(IdentityView(Group(owner, pack([sample]), True, (medoid,)), slot.pose,
                medoid, tuple(slot.observations), len(slot.cues), examples,
                source_scenes=tuple(sorted(slot.scene_witnesses)),
                scene_sources=tuple((scene,tuple(ids)) for scene,ids in sorted(slot.scene_witnesses.items())
                                    if len(ids)>=scene_minimum)[:2]))
    with tracking(rows, 'Build global strict identity views', unit='observation') as tracked:
        for row in tracked:
            if omit is not None and omit(row):
                continue
            if owner != row['person']:
                emit()
                owner, slots, cover, scratch = row['person'], [], [], 0
            sample=vector(row)
            scratch+=add_cohort(slots,row,sample,grouping['view_cohesion_threshold'],complete=complete,scene_minimum=scene_minimum,maximum=witness_limit(grouping),db=db)
            if complete:
                scratch+=add_cohort(cover,row,sample,coverage_threshold(grouping),complete=True,scene_minimum=scene_minimum,maximum=witness_limit(grouping),db=db)
            if complete and usage.bytes+scratch>usage.limit:
                raise ResourceLimit('Global view evidence exceeds clustering.max_reference_bytes.')
    emit()
    return tuple(result)


def catalogue(db,config,scope,namespace,*,usage,policy=None,excluded_scenes=(),scan_policy=None,complete=False,minimum=None):
    from .derived_cache import current,fingerprint
    from .local_dependencies import available
    from .dependencies import cached,version
    from .config import digest
    from .view_catalogue_cache import encode,decode
    store=current()
    options=dict(policy=policy,excluded_scenes=excluded_scenes,scan_policy=scan_policy,complete=complete,minimum=minimum)
    if store is None or not available(db):return _catalogue(db,config,scope,namespace,usage=usage,**options)
    from .evidence_pixels import _active_aliases
    active=_active_aliases.get()
    if active is not None:active.get('__prepare_views__','__prepare_views__')
    selected=[]
    from .scan_heads import predicate
    for (owner,) in db.execute('SELECT id FROM people WHERE scope=? AND namespace=? AND NOT EXISTS '
            '(SELECT 1 FROM identity_merges WHERE source=people.id) AND EXISTS '
            '(SELECT 1 FROM members WHERE person=people.id) ORDER BY id',(scope,namespace)):
        inputs=('SELECT o.id,o.scan,o.cue,o.seconds,o.geometry,o.dimensions,o.embedding,o.quality,o.rejected,'
                "s.scene,s.scope,s.namespace,s.policy_sha,s.status,(SELECT representative FROM pixel_catalogue_aliases a WHERE a.scope=s.scope AND a.namespace=s.namespace AND a.fingerprint=json_extract(o.quality,'$.evidence_pixel_sha256')),"+strict_sql()+','+predicate()+
                ' FROM members m JOIN observations o ON o.id=m.observation JOIN scans s ON s.id=o.scan '
                'WHERE m.person=? ORDER BY o.id')
        contract=digest(['global-views-v3',options,config.data['clustering'],config.data['recognition'],version(db,'heads')])
        candidate_inputs=('SELECT c.id,c.policy,c.person,c.status,c.payload FROM candidates c JOIN observations o '
            "ON o.id=CASE WHEN json_valid(c.payload) THEN json_extract(c.payload,'$.observation') END JOIN members m ON m.observation=o.id WHERE m.person=? ORDER BY c.id")
        signed=cached(db,'global-view-input',owner,contract,lambda:fingerprint(db,[(inputs,(owner,)),(candidate_inputs,(owner,))],contract),
                      dependency='owner',dependency_key=owner)
        key=digest([owner,signed,contract]);found=store.get('global-views',key)
        if found is None:
            views=_catalogue(db,config,scope,namespace,usage=usage,owner_filter=owner,**options)
            store.put('global-views',key,encode(views))
        else:
            views=decode(found)
            for view in views:usage.add(view.examples,kind='Cached global view evidence')
        selected.extend(views)
    return tuple(selected)


def rank_person(ranked, entry):
    previous = next((item for item in ranked if item[1] == entry[1]), None)
    if previous is not None:
        if previous[0] >= entry[0]:
            return
        ranked.remove(previous)
    ranked.append(entry)
    ranked.sort(key=lambda item: (-item[0], item[1]))
    del ranked[2:]


def unambiguous(ranked, threshold, margin):
    return bool(ranked and ranked[0][0] >= threshold and
                (len(ranked) == 1 or ranked[0][0]-ranked[1][0] >= margin))


def _cooccurs(db, left, right, config=None):
    from .run_cache import current, database_key, MISSING
    cache = current()
    generation = database_key(db)
    key = ('copresence', generation, left, right,
           bool(config and config.data['clustering'].get('deduplicate_detections')))
    result = cache.get(key) if generation is not None else MISSING
    if result is MISSING:
        result = _cooccurs_sql(db, left, right, config)
        if generation is not None:
            cache.put(key, result, 512 + len(left) + len(right))
    return result


def _cooccurs_sql(db, left, right, config=None):
    enabled=bool(config and config.data['clustering'].get('deduplicate_detections'))
    fields='x.geometry,x.embedding,y.geometry,y.embedding' if enabled else '1'
    rows=db.execute('SELECT '+fields+' FROM members a JOIN observations x ON x.id=a.observation '
        'JOIN observations y ON y.scan=x.scan AND y.cue=x.cue '
        'JOIN members b ON b.observation=y.id WHERE a.person=? AND b.person=? '
        'AND x.id<>y.id AND x.rejected IS NULL AND y.rejected IS NULL'+('' if enabled else ' LIMIT 1'),
        (left, right))
    if not enabled:
        return rows.fetchone() is not None
    from .physical_faces import distinct_pairs
    return distinct_pairs(rows,True)


def cohort_evidence(db, left, right, config, *, cooccurs=None):
    """The same frozen cohort checks serve consolidation and read-only reports."""
    import numpy as np
    grouping,settings=config.data['clustering'],config.data['recognition']
    threshold=max(settings['match_threshold'],grouping['view_match_threshold'])
    score=float(np.dot(left.group.samples[0],right.group.samples[0]))
    from .view_pair_cache import score as numeric_pair
    low,mean=numeric_pair(left,right,config)
    strict=left.authority==right.authority=='strict_core'
    if strict:
        score=mean # Normalized centroids only shortlist; original vectors decide.
        threshold=settings['match_threshold']
    cohesion=grouping['cohesion_threshold'] if strict else grouping['view_cohesion_threshold']
    minimum=1 if strict else settings['min_merge_support']
    copresent=(cooccurs or (lambda a,b:_cooccurs(db,a,b,config)))(left.group.identifier,right.group.identifier)
    blockers=[]
    floor = None
    if min(len(left.examples), len(right.examples)) >= 2 and grouping.get('anchor_view_matching'):
        from .clustering import core_floor
        floor = min(core_floor(left.examples, threshold), core_floor(right.examples, threshold))
        if mean < floor:
            blockers.append('cross_core_below_internal_support')
    if score<threshold:
        blockers.append('view_medoid_below_match_threshold')
    if min(left.support_count,right.support_count)<minimum:
        blockers.append('view_independent_merge_support_insufficient')
    corroboration = None
    if low < cohesion:
        if strict and not blockers and not copresent:
            from .strict_partition import reciprocal_support
            corroboration = reciprocal_support(db, left, right, config, low, mean)
        if not corroboration:
            blockers.append('view_cross_sample_below_cohesion_threshold')
    if mean<threshold:
        blockers.append('view_cross_mean_below_match_threshold')
    if copresent and low<max(threshold,settings['cooccurrence_merge_threshold']):
        blockers.append('view_copresence_requires_reflection_strength')
    return dict(cooccurring=copresent,
        **({'reciprocal_support': corroboration} if corroboration else {}),
        medoids=[left.medoid,right.medoid],
        authority='strict_core' if strict else 'strict_view',
        support=[left.support_count,right.support_count],support_ids=[left.support,right.support],
        minimum_cross_similarity=low,mean_cross_similarity=mean,match_score=score,
        threshold=threshold,internal_floor=floor,blockers=blockers)


@scoped
def consolidation_plan(db,views,config,*,neighbours=None,mixed=False,cooccurs=None,focus=None,subcomponents=True,trace=None,review_rivals=False,preview=None,shadow_trace=None):
    """Strong complete components with margin checks against frozen outsiders.

    Weak edges are competition evidence, not transitive component membership.
    Component counters are O(people); subgroup edges have a separate bounded budget.
    Only complete non-singleton components need the
    second scoring pass; unrelated people do not incur another lookup.
    With focus, visit only components reachable from those IDs, while retaining
    every outsider for competition. Focus requires a uniform reference authority.
    """
    from .config import digest
    grouping,settings=config.data['clustering'],config.data['recognition']
    threshold=max(settings['match_threshold'],grouping['view_match_threshold'])
    margin=max(settings['ambiguity_margin'],grouping['view_ambiguity_margin'])
    groups=[v.group for v in views]
    by_group={id(v.group):v for v in views}
    owned={}
    for view in views:
        owned.setdefault(view.group.identifier,[]).append(view)
    if focus is not None and len({v.authority for v in views})>1:
        raise ValueError('Focused consolidation requires one reference authority.')
    focus=None if focus is None else set(focus)
    processed=set()
    def focused_people():
        pending=deque(sorted(focus.intersection(owned)))
        scheduled=set(pending)
        while pending:
            person=pending.popleft()
            yield person
            processed.add(person)
            # Strong neighbours extend the whole component; all frozen outsiders
            # still participate in the unchanged competition check below.
            for other in owned:
                if other not in scheduled and root(other)==root(person):
                    scheduled.add(other);pending.append(other)
    parents={person:person for person in owned}
    degrees={person:0 for person in owned}
    floors={person:float('inf') for person in owned}
    best={}
    from .frozen_subgroups import Edges, nonoverlapping
    edges=Edges(grouping['max_reference_bytes']//4 if subcomponents else 0)
    def nominate(person,other,score):
        previous=best.get(person)
        if previous is None or score>previous[0]:
            best[person]=(score,other,False)
        elif score==previous[0]:
            best[person]=(score,previous[1],True)
    def root(person):
        while parents[person]!=person:
            parents[person]=parents[parents[person]]
            person=parents[person]
        return person
    def join(left,right):
        a,b=root(left),root(right)
        if a!=b:
            parents[max(a,b)]=min(a,b)
    from bisect import bisect_right
    by_owner=sorted(groups,key=lambda group:group.identifier)
    owners=[group.identifier for group in by_owner]
    from .scoring import FrozenFaceBlocks
    ordered=by_owner if focus is None else groups
    blocks=FrozenFaceBlocks(ordered,grouping['max_reference_bytes']//8)
    people=sorted(owned) if focus is None else focused_people()
    with tracking(people,'Validate frozen identity components',unit='person') as tracked:
        for person in tracked:
            candidates={}
            for view in owned[person]:
                strict=view.authority=='strict_core'
                effective=settings['match_threshold'] if strict else threshold
                first=bisect_right(owners,person) if focus is None else 0
                eligible_groups=blocks.candidates(view.group.samples[0],effective-margin,first)
                for other,score,_ in comparisons(eligible_groups,view.group.samples[0],effective-margin,
                                                   catalogue_size=len(groups)):
                    if (other.identifier==person or
                            (other.identifier<=person if focus is None else other.identifier in processed)):
                        continue
                    if mixed and view.authority!=by_group[id(other)].authority:
                        continue
                    if neighbours is not None:
                        neighbours.update((person,other.identifier))
                    previous=candidates.setdefault(other.identifier,None)
                    if (not strict and score<effective) or min(view.support_count,by_group[id(other)].support_count)<(1 if strict else settings['min_merge_support']):
                        continue
                    first,second=view,by_group[id(other)]
                    if first.group.identifier>second.group.identifier:
                        first,second=second,first
                    proof=cohort_evidence(db,first,second,config,cooccurs=cooccurs)
                    if not proof['blockers'] and (previous is None or proof['match_score']>previous['match_score']):
                        candidates[other.identifier]=proof
            for other,proof in candidates.items():
                if proof is not None:
                    edges.add(person,other,proof['match_score'])
                    join(person,other)
                    degrees[person]+=1;degrees[other]+=1
                    floors[person]=min(floors[person],proof['match_score'])
                    floors[other]=min(floors[other],proof['match_score'])
                    nominate(person,other,proof['match_score'])
                    nominate(other,person,proof['match_score'])
    components={}
    for person in owned:
        components.setdefault(root(person),[]).append(person)
    def decision(people,complete,*,parent=None):
        members=set(people)
        # A recovered pair has its own internal floor. Every other identity,
        # including neighbours in the original component, remains a rival.
        internal=(edges.floors(people) if parent is not None and edges.available else
                  {p:best[p][0] for p in people} if parent is not None else floors)
        rival=None
        rival_pair=None
        corroborated = None
        if complete:
            for person in people:
                for view in owned[person]:
                    strict=view.authority=='strict_core'
                    effective=settings['match_threshold'] if strict else threshold
                    for other,score,_ in comparisons(blocks.candidates(view.group.samples[0],effective-margin),
                            view.group.samples[0],effective-margin,catalogue_size=len(groups)):
                        if other.identifier in members:
                            continue
                        if mixed and view.authority!=by_group[id(other)].authority:
                            continue
                        if view.authority==by_group[id(other)].authority=='strict_core':
                            from .clustering import _similarities
                            raw=Group(other.identifier,by_group[id(other)].examples,True)
                            score=sum(_similarities(raw,q)[0] for q in view.examples)/len(view.examples)
                            if score<effective-margin:
                                continue
                        entry=dict(identity=person,rival=other.identifier,score=score,
                                   medoids=[view.medoid,by_group[id(other)].medoid],
                                   internal_score=internal[person],gap=internal[person]-score)
                        if review_rivals and trace is not None and entry['gap'] < margin:
                            evidence = cohort_evidence(db,view,by_group[id(other)],config,cooccurs=cooccurs)
                            if (not evidence['blockers'] and min(evidence['support'])>=2
                                    and (corroborated is None or entry['gap'] < corroborated['gap'])):
                                corroborated = entry
                        if rival is None or (entry['gap'],person,other.identifier)<(rival['gap'],rival['identity'],rival['rival']):
                            rival=entry
                            rival_pair=(view,by_group[id(other)])
        if rival is not None and rival['gap'] < margin:
            # Preserve the raw rival and veto. A low-support competitor is
            # different from a second independently corroborated identity.
            check=cohort_evidence(db,*rival_pair,config,cooccurs=cooccurs)
            rival.update(support=check['support'], blockers=check['blockers'],
                         minimum=check['minimum_cross_similarity'], mean=check['mean_cross_similarity'],
                         corroborated=not check['blockers'] and min(check['support'])>=2)
        blocker=('no_supported_pair' if len(people)<2 else 'incomplete_strong_component' if not complete else
                 'competing_view' if rival is not None and rival['gap']<margin else None)
        return dict(people=tuple(sorted(people)),format=3,frozen=True,
            component_context=digest(sorted(people)),component_size=len(people),
            **(dict(confirmed_competitor=corroborated) if review_rivals and trace is not None else {}),
            complete_component=complete,minimum_supported_degree=(len(people)-1 if parent is not None else min(degrees[p] for p in people)),
            required_degree=len(people)-1,nearest_rival=rival,ambiguity_margin=margin,
            outcome='merge' if blocker is None else 'blocked',blocker=blocker,
            partition_strategy=('reciprocal_supported_pair' if len(people)==2 else 'supported_complete_subgroup') if parent is not None else 'complete_component',
            parent_component=tuple(sorted(parent)) if parent is not None else None)
    result=[]
    with tracking(components.values(), 'Check frozen component competition', unit='component', position=1) as tracked:
        for people in tracked:
            if focus is not None and not focus.intersection(people):
                continue
            if shadow_trace is not None:
                shadow_trace(people,edges,threshold,decision)
            complete=len(people)>1 and all(degrees[p]==len(people)-1 for p in people)
            if complete or len(people)<3 or not subcomponents:
                result.append(decision(people,complete))
                continue
            if preview is not None:
                from .view_group_preview import evaluate
                review = {}
                for item in evaluate(people, edges, threshold, decision,audit=review):
                    preview(item)
                if hasattr(preview,'searches'):
                    preview.searches.append(review)
            candidates=set(edges.proposals(people, min(settings['match_threshold'],threshold), margin))
            # Retain bounded reciprocal-pair fallback when the graph budget fills.
            for person in sorted(people):
                proposal=best.get(person)
                if proposal is None or proposal[2]:continue
                other=proposal[1];opposite=best.get(other)
                if other>person and opposite is not None and not opposite[2] and opposite[1]==person:
                    candidates.add(tuple(sorted((person,other))))
            plans=[decision(p,True,parent=people) for p in sorted(candidates)]
            allowed=nonoverlapping([p['people'] for p in plans if p['outcome']=='merge'])
            accepted=[p for p in plans if p['people'] in allowed]
            if trace is not None:
                trace(people, plans, allowed, edges.available)
            used={person for p in accepted for person in p['people']}
            result.extend(accepted)
            remaining=[p for p in people if p not in used]
            if remaining:
                blocked=decision(remaining,False)
                blocked['parent_component']=tuple(sorted(people))
                blocked['blocker']='incomplete_strong_component'
                result.append(blocked)
    from .view_pair_cache import record as record_plan
    if subcomponents:
        record_plan(result,edges)
    return tuple(result)


def merge_views(database,views,config,policy,*,neighbours=None,evidence_field='global_view_merge',plan=None,subcomponents=True):
    """Apply a plan computed entirely from the original frozen catalogue."""
    db=database.connection
    owned={}
    for view in views:
        owned.setdefault(view.group.identifier,[]).append(view)
    order={r['id']:(r['created'],r['id']) for r in db.execute('SELECT id,created FROM people')}
    related=neighbours if neighbours is not None else set()
    decisions = consolidation_plan(db,views,config,neighbours=related,subcomponents=subcomponents) if plan is None else plan
    with tracking(decisions, 'Apply frozen identity components', unit='component', position=1) as tracked:
        for decision in tracked:
            people=decision['people']
            summary={k:v for k,v in decision.items() if k!='people'}
            if any(person in related for person in people):
                # A single summary can expand thousands of candidate rows.
                # Supply one payload per row to the replay writer so each batch
                # reserves enough pages, including when an outer transaction owns it.
                payload = encoded(summary)
                candidates = db.execute('SELECT id FROM candidates WHERE policy=? '
                                        'AND person IN (SELECT value FROM json_each(?)) ORDER BY id',
                                        (policy, encoded(people)))
                db.executemany("UPDATE candidates SET payload=json_set(payload,'$.global_view_consolidation',json(?)) "
                               'WHERE id=?', ((payload, oid) for oid, in candidates))
            if decision['outcome']!='merge':
                continue
            target,*sources=sorted(people,key=lambda p:order[p])
            proofs=[]
            for source in sources:
                candidates=[cohort_evidence(db,left,right,config) for left in owned[target] for right in owned[source]]
                candidates=[proof for proof in candidates if not proof['blockers']]
                if not candidates:
                    break
                proof=max(candidates,key=lambda p:p['match_score'])
                proofs.append((source,dict(proof,**summary,reciprocal=True,scan=None,policy=policy)))
            if len(proofs)!=len(sources):
                continue
            for source,proof in proofs:
                db.execute('INSERT INTO identity_merges VALUES (?,?,?,?,?)',(source,target,time.time(),encoded(proof),'local'))
                db.execute('UPDATE members SET person=? WHERE person=?',(target,source))
                redirect_candidates(db,source,target,field=evidence_field,proof=proof)
    return tuple(replace(view,group=Group(canonical(db,view.group.identifier),view.group.samples,True,
        view.group.sample_ids)) for view in views)


def recover(database, selected, config, views, anchors, policy):
    from .anchor_views import _competing_anchor
    db = database.connection
    grouping, settings = config.data['clustering'], config.data['recognition']
    threshold = max(settings['match_threshold'],grouping['view_match_threshold'])
    margin = max(settings['ambiguity_margin'],grouping['view_ambiguity_margin'])
    groups = [view.group for view in views]
    by_group = {id(view.group):view for view in views}
    with tracking(selected, 'Recover global scene identities', unit='scene', position=0) as tracked:
        for item in tracked:
            rows = db.execute('SELECT o.*,c.id AS candidate FROM candidates c JOIN observations o '
                f'ON o.id={address(db,"c")} WHERE c.scan=? AND c.policy=? AND c.status=\'withheld\' '
                "AND json_extract(c.payload,'$.reason') IN ('candidate_group','insufficient_match_or_cohesion',"
                "'anchor_view_insufficient_support') AND o.rejected IS NULL AND " + anchor_sql('o',grouping) +
                ' ORDER BY o.cue,o.geometry,o.embedding,o.id',(item['scan'],policy))
            with tracking(rows,'Recover global anchor views',unit='observation') as tracked:
                for row in tracked:
                    query, ranked = vector(row), []
                    for group, score, low in comparisons(groups,query,threshold-margin):
                        view = by_group[id(group)]
                        if low < grouping['view_cohesion_threshold'] or not pose_matches(row['geometry'],view.pose):
                            continue
                        rank_person(ranked,(score,group.identifier,view))
                    if not unambiguous(ranked,threshold,margin):
                        continue
                    score, person, view = ranked[0]
                    if _competing_anchor(anchors,person,query,score,margin):
                        continue
                    if db.execute('SELECT 1 FROM members m JOIN observations o ON o.id=m.observation '
                        'WHERE m.person=? AND o.scan=? AND o.cue=? AND o.id<>? LIMIT 1',
                        (person,row['scan'],row['cue'],row['id'])).fetchone():
                        continue
                    if not co_presence_allows(db,row,view.group,groups,query,config,
                            peer_threshold=threshold,cohesion_threshold=grouping['view_cohesion_threshold']):
                        continue
                    proof=dict(format=1,frozen=True,medoid=view.medoid,support=view.support_count,
                               support_ids=view.support,score=score,threshold=threshold,ambiguity_margin=margin)
                    db.execute("UPDATE candidates SET person=?,status='pending',payload=json_set(payload,"
                        "'$.reason','global_view_pending','$.global_view',json(?)) WHERE id=?",
                        (person,encoded(proof),row['candidate']))
    from .decision_resolution import resolve_pending
    resolve_pending(db, policy, config)
    votes=db.execute('SELECT person,medoid,COUNT(*) FROM (SELECT c.person,'
        "json_extract(c.payload,'$.global_view.medoid') AS medoid,o.scan,o.seconds "
        f'FROM candidates c JOIN observations o ON o.id={address(db,"c")} '
        "WHERE c.policy=? AND c.status='pending' AND json_extract(c.payload,'$.reason')='global_view_pending' "
        'GROUP BY c.person,medoid,o.scan,o.seconds) GROUP BY person,medoid',(policy,)).fetchall()
    for person,medoid,total in votes:
        if total >= grouping['view_attach_min_support']:
            db.execute("UPDATE candidates SET status='accepted',payload=json_set(payload,'$.reason','global_view_identity') "
                "WHERE policy=? AND person=? AND status='pending' AND json_extract(payload,'$.reason')='global_view_pending' "
                "AND json_extract(payload,'$.global_view.medoid')=?",(policy,person,medoid))
    db.execute(f'INSERT OR IGNORE INTO members SELECT {address(db,"c")},c.person FROM candidates c '
        "WHERE c.policy=? AND c.status='accepted' AND json_extract(c.payload,'$.reason')='global_view_identity'",(policy,))
    db.execute("UPDATE candidates SET person=NULL,status='withheld',payload=json_set(payload,"
        "'$.reason','global_view_insufficient_support') WHERE policy=? AND status='pending' "
        "AND json_extract(payload,'$.reason')='global_view_pending'",(policy,))


def apply_global_views(database, selected, config, *, progress=None):
    if not config.data['clustering']['anchor_view_matching'] or not selected:
        return
    db,policy = database.connection,matching_policy(config)
    first = db.execute('SELECT scope,namespace FROM scans WHERE id=?',(selected[0]['scan'],)).fetchone()
    usage = ReferenceUsage(config.data['clustering']['max_reference_bytes'],progress)
    anchors = _groups(db,first['scope'],first['namespace'],config.data['clustering'],usage=usage,stage='global_views')
    views = catalogue(db,config,first['scope'],first['namespace'],usage=usage,policy=policy,complete=True)
    if not views:
        return
    neighbours=set()
    # Freeze all merger nominations and competition before any attachment.
    plan=consolidation_plan(db,views,config,neighbours=neighbours,subcomponents=False)
    from .cohort_resolution import whole_views
    from .replay_intervention import allow
    attached=whole_views(db,config,anchors,views) if allow('global_whole_view') else set()
    views=tuple(v for v in views if v.group.identifier not in attached)
    plan=tuple(d for d in plan if not attached.intersection(d['people']))
    from .replay_intervention import checkpoint
    checkpoint('before_global_views',db)
    if allow('global_view_merge'):
        views = merge_views(database,views,config,policy,neighbours=neighbours,plan=plan)
    anchors = [Group(canonical(db,group.identifier),group.samples,True,group.sample_ids) for group in anchors
               if group.identifier not in attached]
    checkpoint('after_global_views',db)
    if allow('global_view_query'):
        recover(database,selected,config,views,anchors,policy)
    usage.emit(force=True)
    return views,{canonical(db,person) for person in neighbours}
