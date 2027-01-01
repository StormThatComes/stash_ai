"""Frozen, complete-component person consolidation; missing faces are not contradictions."""
from .resource_errors import ResourceLimit
import json
import time

from .body_identity import independent,policy,available
from .body_observations import compatible_contracts, contract
from .database import encoded
from .identity_merges import canonical
from .scan_heads import predicate as current_scan
from .progress import tracking
from .profiling import measured
from .body_global_banks import banks
from .body_face_witnesses import check_plan, proof_fields, scene_fields

ROUTES=('body_global','body_scene')


def defaults():
    return dict(enabled=False,match_threshold=.90,cohesion_threshold=.85,
                ambiguity_margin=.10,min_support=3,max_references=32)


def report(db,config,scope,namespace,*,focus=None,trace_modes=False):
    from copy import deepcopy
    from .run_cache import current, database_key, MISSING
    from .config import digest, plain
    from .body_cache import matching_settings
    from .memory_size import size
    cache=current();generation=database_key(db)
    labels = {} if focus is None else dict(focus) if isinstance(focus,dict) else {p:0 for p in focus}
    groups = {}
    normalized = [(p, groups.setdefault(label,len(groups))) for p,label in sorted(labels.items())]
    policy_key=digest([matching_settings(config), normalized, trace_modes])
    key=('body-global-report',generation,scope,namespace,policy_key)
    found=cache.get(key) if generation is not None else MISSING
    if found is MISSING:
        found=_report(db,config,scope,namespace,focus=focus,trace_modes=trace_modes)
        if generation is not None:
            cache.put(('body-global-report',database_key(db),scope,namespace,policy_key),found,size(found))
    # Solver relation tags and publication decisions belong to their caller.
    return deepcopy(found)


def _report(db,config,scope,namespace,*,focus=None,compact=False,decisions_only=False,trace_modes=False):
    """Retain candidate proofs and requested diagnostic pairs, not an N² graph."""
    result=dict(enabled=config.data['sapiensid']['global_matching']['enabled'],contract=contract(config),
                pairs=[],decisions=[],nearest_competitors=[],pair_coverage='candidates_and_requested')
    if not result['enabled'] or not available(db):return result
    from .incomplete_rivals import protect
    compatible = compatible_contracts(config, db=db)
    bank = banks(db,config,scope,namespace,compatible=compatible)
    result = plan(db,config,bank,focus=focus,compact=compact,decisions_only=decisions_only,trace_modes=trace_modes)
    from .endpoint_merges import verified
    verified(db,config,scope,namespace,bank,result)
    result = protect(db,scope,namespace,result)
    from .body_reference_gaps import protect as protect_contracts
    return protect_contracts(db,config,scope,namespace,result,compatible=compatible)


def plan(db,config,bank,*,focus=None,compact=False,decisions_only=False,trace_modes=False):
    """Plan on a frozen metadata catalogue; source evidence is only read."""
    from .body_global_search import Search,exact_pairs
    from .memory_size import Reservation,size
    settings=config.data['sapiensid']['global_matching']
    result=dict(enabled=settings['enabled'],contract=contract(config),pairs=[],decisions=[],
                nearest_competitors=[],pair_coverage='candidates_and_requested')
    focus={} if focus is None else dict(focus) if isinstance(focus,dict) else {p:0 for p in focus}
    # Solver group labels can be arbitrary; the tiled lookup uses dense integers.
    labels={label:i for i,label in enumerate(dict.fromkeys(focus.values()))}
    focus={p:labels[g] for p,g in focus.items() if p in bank}
    pairs={};edges={p:set() for p in bank};plan_bytes=size(edges)+size(focus)
    limit=config.data['sapiensid']['execution']['plan_bytes'];reservation=Reservation(limit, label='body-global-plan')
    def reserve(extra=0):
        nonlocal plan_bytes
        plan_bytes+=extra
        if plan_bytes>limit:raise ResourceLimit('Global body plan exceeds sapiensid.execution.plan_bytes.',
            budget='sapiensid.execution.plan_bytes',limit=limit,requested=plan_bytes)
        reservation.set(plan_bytes)
    reserve()
    store = None
    try:
        if decisions_only and config.data["execution"].get("rebuild_storage") != "disk":
            decisions_only = False
        if decisions_only:
            from .pair_proofs import PairProofs
            store = pairs = PairProofs()

        with Search(db,config,bank) as search:
            for pair in exact_pairs(search.nominations(focus),bank,config,search.evidence,compact=compact,
                                    trace_focus=focus if trace_modes else None):
                a,b=pair['people']
                from .face_link_review import adjudicate
                adjudicate(pair, bank, config, search.evidence)
                from .linked_recovery import adjudicate as check_scene_links
                check_scene_links(pair, bank, config, search.evidence)
                if decisions_only:
                    reserve(0 if pair['blockers'] else 512)
                else:
                    reserve(size(pair)+512)
                pairs[a,b]=pair
                if not decisions_only:
                    result['pairs'].append(pair)
                if not pair['blockers']:edges[a].add(b);edges[b].add(a)
            components=[];seen=set();membership={}
            for start in sorted(bank):
                if start in seen or not edges[start]:continue
                pending=[start];component=set()
                while pending:
                    current=pending.pop()
                    if current in component:continue
                    component.add(current);pending.extend(edges[current]-component)
                seen.update(component)
                membership.update((p,len(components)) for p in component)
                components.append(sorted(component))
            reserve(size(components)+size(membership))
            incomplete={i for i,people in enumerate(components)
                        if any(len(edges[p])!=len(people)-1 for p in people)}
            # Split only incomplete components; every retained subgraph is
            # re-scored against its outside owners by the ordinary nearest pass.
            from .frozen_subgroups import Edges, nonoverlapping
            groups = []
            for i, people in enumerate(components):
                if i not in incomplete:
                    groups.append(people)
                    continue
                if len(people) > 128:
                    from .frozen_subgroups import large_subgroups
                    chosen,reason = large_subgroups(people,edges,pairs,settings['match_threshold'],
                        max(settings['ambiguity_margin'],1e-6),max(0,limit-plan_bytes)//4)
                    result['decisions'].append(dict(people=people,outcome='blocked',blockers=[reason]))
                    groups.extend(list(group) for group in chosen)
                    continue
                graph = Edges(max(0, limit - plan_bytes) // 4)
                for owner in people:
                    for other in edges[owner]:
                        if owner < other:
                            graph.add(owner, other, pairs[owner, other]['score'])
                margin = max(settings['ambiguity_margin'], 1e-6)
                proposals = graph.proposals(people, settings['match_threshold'], margin)
                separated = []
                for proposal in proposals:
                    floors = graph.floors(proposal)
                    if all(floors[p] - graph.score(p, q) >= margin for p in proposal
                           for q in edges[p] if q not in proposal):
                        separated.append(proposal)
                chosen = nonoverlapping(separated)
                if chosen or compact:
                    result['decisions'].append(dict(people=people, outcome='blocked',
                                                    blockers=['incomplete_body_component']))
                    groups.extend(list(group) for group in chosen)
                else:
                    # Detailed reports preserve the original component's full veto proof.
                    groups.append(people)
            components = groups
            membership = {p: i for i, group in enumerate(groups) for p in group}
            search.trace_modes = trace_modes and not compact
            lanes = [membership, focus]
            if search.trace_modes:
                # The pair under review already vetoes itself. Keep every other
                # owner, including other fragments of the same requested group.
                lanes.append({owner:i for i,owner in enumerate(sorted(focus))})
            rivals, goal_rivals, *review = search.nearest(lanes, pairs)
            if review:
                result['veto_rivals'] = review[0]
                reserve(size(review[0]))
            result['nearest_competitors']=list(goal_rivals.values())
            for index,people in enumerate(components):
                blockers=[];nearest=-1.;tightest=None
                if any(b not in edges[a] for a in people for b in people if a!=b):
                    blockers.append('incomplete_body_component')
                for a in people:
                    runner=rivals.get(a,{}).get('score',-1.);nearest=max(nearest,runner)
                    inside=float('inf')
                    for b in people:
                        if a==b:continue
                        key=tuple(sorted((a,b)));known=pairs.get(key)
                        score=(known['score'] if known is not None else
                            search.evidence.compare(bank[key[0]]['refs'],bank[key[1]]['refs'])[0])
                        inside=min(inside,score)
                    if a in rivals and search.trace_modes and (tightest is None or inside-runner < tightest['gap']):
                        tightest = dict(rivals[a], internal_score=inside, gap=inside-runner)
                    if inside-runner<settings['ambiguity_margin'] and 'body_ambiguity' not in blockers:
                        blockers.append('body_ambiguity')
                decision=dict(people=people,outcome='blocked' if blockers else 'merge',blockers=blockers,
                    nearest_rival=nearest,cores={p:[r['id'] for core in bank[p]['cores'] for r in core] for p in people},
                    **proof_fields(bank, people, limit, plan_bytes))
                queries = [p for p in people if bank[p].get('foreground_query')]
                if queries:
                    decision['foreground_queries'] = queries
                links = [dict(people=[a,b], **pairs[a,b]['link_review']) for a in people for b in people
                         if a < b and (pairs.get((a,b)) or {}).get('link_review')]
                if links:
                    decision['link_reviews'] = links
                if tightest is not None:
                    decision['tightest_rival'] = tightest
                if any(bank[p].get('provisional') for p in people):
                    decision['confirmation_witnesses']={p:[r['id'] for r in bank[p]['witnesses']] for p in people}
                reserve(size(decision));result['decisions'].append(decision)
            result['search']=dict(search.stats)
        reserve(size(result['nearest_competitors'])+size(result['search']))
        if len(encoded(result))>limit:raise ResourceLimit('Global body proof exceeds sapiensid.execution.plan_bytes.')
        return result
    finally:
        if store is not None:
            store.close()
        reservation.set(0)


def _scenes(db,people):
    encoded_people=encoded(list(people))
    bodies=db.execute('SELECT DISTINCT s.scene FROM body_members m JOIN body_observations b ON b.id=m.observation '
        'JOIN scans s ON s.id=b.scan WHERE m.person IN (SELECT value FROM json_each(?))',(encoded_people,))
    faces=db.execute('SELECT DISTINCT s.scene FROM members m JOIN observations o ON o.id=m.observation '
        'JOIN scans s ON s.id=o.scan WHERE m.person IN (SELECT value FROM json_each(?))',(encoded_people,))
    candidates=db.execute('SELECT DISTINCT s.scene FROM candidates c JOIN scans s ON s.id=c.scan '
        'WHERE c.person IN (SELECT value FROM json_each(?))',(encoded_people,))
    scenes={r[0] for r in bodies}|{r[0] for r in faces}|{r[0] for r in candidates}
    from .alias_scene_index import inherited
    scenes.update(inherited(db,encoded_people))
    return scenes


@measured('body_global_reconciliation')
def reconcile(database,selected,config):
    """Caller owns the same transaction as local assignments; no partial plan."""
    db=database.connection;selection={s['scene'] for s in selected}
    first=db.execute('SELECT scope,namespace FROM scans WHERE id=?',(selected[0]['scan'],)).fetchone()
    scope,namespace=first
    for row in list(db.execute('SELECT m.* FROM identity_merges m JOIN people p ON p.id=m.source WHERE p.scope=? AND p.namespace=?',(scope,namespace))):
        proof=json.loads(row['evidence'])
        if proof.get('route') not in ROUTES:continue
        scenes=set(proof.get('scenes',()))|_scenes(db,[row['source'],row['target']])
        if scenes and scenes<=selection:
            db.execute('DELETE FROM identity_merges WHERE source=?',(row['source'],))
        else:
            # Recreated source cores need all original scenes to revalidate an
            # old alias. Do not publish a retired source or blindly trust it.
            db.execute("UPDATE body_members SET person=NULL,status='withheld',role='auxiliary',proof=? "
                'WHERE person=? AND observation IN (SELECT id FROM body_observations WHERE scan IN (SELECT value FROM json_each(?)))',
                (encoded(dict(reason='body_alias_requires_complete_selection',source=row['source'])),row['source'],encoded([s['scan'] for s in selected])))
    from .solver_execution import current as solver
    from .stage_checkpoints import report as checkpoint_report
    from .body_cache import GLOBAL_POLICY_VERSION
    checkpoint_kind = GLOBAL_POLICY_VERSION if config.data['sapiensid']['global_matching']['enabled'] else 'body-global-fragments-v3'
    result=(_report(db,config,scope,namespace,compact=True,decisions_only=True) if solver() is not None else
            checkpoint_report(db,selected,config,checkpoint_kind,lambda:_report(db,config,scope,namespace,compact=True,decisions_only=True)))
    from .publication_queue import enqueue
    from .alias_scene_index import remember, expire
    indexed = db.execute('PRAGMA user_version').fetchone()[0]>=17
    from .config import digest
    current_policy = digest([policy(config),config.data['sapiensid']['global_matching']])
    if indexed:
        expire(db,scope,namespace,current_policy,selection)
    proof_bytes=0
    plan_limit = config.data['sapiensid']['execution']['plan_bytes']
    fresh = None
    from .replay_intervention import allow
    from .replay_intervention import checkpoint
    checkpoint('before_global_body',db)
    decisions = result['decisions'] if config.data['sapiensid']['global_matching']['enabled'] and allow('global_body_merge') else ()
    applied = {}
    from .final_body_pass import after_changes
    for decision in after_changes(db, config, scope, namespace, selection, decisions, applied, result):
        if decision['outcome']!='merge':continue
        people=decision['people'];scenes=_scenes(db,people)
        if not scenes<=selection:
            from .staged_aliases import ready
            if indexed:
                remember(db,scope,namespace,current_policy,people,scenes)
            if not indexed or not ready(db,config,scope,namespace,current_policy,people,scenes,selection):
                decision.update(outcome='blocked',blockers=['identity_outside_selected_scenes'],required_scenes=sorted(scenes,key=int))
                continue
            if fresh is None:
                fresh = {tuple(sorted(d['people'])):d for d in _report(db,config,scope,namespace,compact=True,decisions_only=True)['decisions']
                         if d['outcome']=='merge'}
            verified = fresh.get(tuple(sorted(people)))
            if verified is None:
                decision.update(outcome='blocked', blockers=['staged_revalidation_failed'])
                continue
            decision = dict(verified,staged_retained_validation=True)
            db.execute('DELETE FROM pending_body_merges WHERE scope=? AND namespace=? AND people=?',
                       (scope,namespace,encoded(sorted(people))))
        rows=list(db.execute('SELECT p.id,p.created,EXISTS(SELECT 1 FROM members WHERE person=p.id) AS has_face FROM people p '
            'WHERE p.id IN (SELECT value FROM json_each(?)) ORDER BY has_face DESC,p.created,p.id',(encoded(people),)))
        queries = decision.get('foreground_queries', ())
        if queries:
            rows.sort(key=lambda r: r['id'] in queries)
        if consensus := decision.get('strict_consensus'):
            # Preserve the richest strict bank. A weak fragment cannot become
            # the sole authority merely because its label is older.
            rows.sort(key=lambda r: -consensus['support'][r['id']])
        target=rows[0]['id']
        provisional=bool(db.execute("SELECT 1 FROM body_members WHERE status='provisional' AND person IN (SELECT value FROM json_each(?)) LIMIT 1",(encoded(people),)).fetchone())
        proof=dict(decision,complete_body_witnesses=True,body_witness_format=2,provisional_confirmation=provisional,route='body_global',scenes=sorted(scenes,key=int),contract=contract(config),policy=policy(config))
        # Even an empty mapping marks a complete account of detector-link-only face witnesses.
        proof.setdefault('face_witness_body_links', {})
        saved_proof = encoded(proof)
        proof_bytes+=len(saved_proof)*(len(rows)-1)
        if proof_bytes>plan_limit:
            raise ResourceLimit('Body alias proofs exceed sapiensid.execution.plan_bytes.')
        if consensus and any(link.get('withdrawals') for link in consensus['links']):
            from .consensus_occupancy import apply as withdraw
            withdraw(db, consensus, target)
        for source in (r['id'] for r in rows[1:]):
            db.execute('INSERT INTO identity_merges VALUES (?,?,?,?,?)',(source,target,time.time(),saved_proof,'local'))
            db.execute("UPDATE body_members SET person=?,role='auxiliary',proof=json_set(proof,'$.global_merge',json(?)) WHERE person=?",
                       (target,encoded(dict(source=source,target=target,route='body_global')),source))
            # Original face anchors retain vetoes in the ordinary hybrid system;
            # a body-based alias cannot promote them into new face references.
            db.execute('UPDATE members SET person=? WHERE person=?',(target,source))
            db.execute("UPDATE candidates SET person=?,payload=json_set(payload,"
                "'$.body_merge_origin',json(COALESCE(json_extract(payload,'$.body_merge_origin'),json_object("
                "'person',person,'reason',json_extract(payload,'$.reason'),'reference_role',json_extract(payload,'$.reference_role'),"
                "'reference_selected',json_extract(payload,'$.reference_selected')))),"
                "'$.prior_reason',json_extract(payload,'$.reason'),'$.reason','body_global_identity',"
                "'$.reference_role','attachment','$.reference_selected',json('false')) WHERE person=?",(target,source))
        if queries:
            from .foreground_returns import record_confirmation
            record_confirmation(db, target)
        # Cross-scene proof can confirm individually provisional scene cores.
        db.execute("UPDATE body_members SET status='accepted' WHERE person=? AND status='provisional'",(target,))
        applied[tuple(people)] = target
        for scene in scenes:enqueue(db,scope,namespace,scene,config,'body_global_merge')
    if solver() is None and result.get('enabled'):
        from .global_body_audit import record
        record(db, config, scope, namespace, selected, result['decisions'], applied)
    # A body-born identity may become entirely associated with an existing face
    # identity within the scene. Record that promotion as an explicit alias.
    origins={r[0] for r in db.execute('SELECT DISTINCT i.person FROM body_origins i JOIN body_observations b ON b.id=i.observation '
        'JOIN scans s ON s.id=b.scan WHERE s.scope=? AND s.namespace=? AND b.scan IN (SELECT value FROM json_each(?)) AND '+current_scan(),
        (scope,namespace,encoded([item['scan'] for item in selected])))}
    from .frame_controls import BodyTiles
    tiles = BodyTiles(db)
    for source in sorted(origins):
        if canonical(db,source)!=source or db.execute('SELECT 1 FROM members WHERE person=? LIMIT 1',(source,)).fetchone():continue
        rows=list(db.execute("SELECT b.id,b.scan,b.cue,b.seconds,b.quality,b.face,m.person,m.status,s.scene,"
            "json_extract(m.proof,'$.contact_correction.original_face') AS corrected_face,"
            "json_extract(m.proof,'$.reason') AS reason FROM body_origins i "
            'JOIN body_observations b ON b.id=i.observation JOIN scans s ON s.id=b.scan LEFT JOIN body_members m ON m.observation=b.id '
            'WHERE i.person=? AND b.contract=? AND '+current_scan(),(source,contract(config))))
        targets={r['person'] for r in rows}
        if not rows or len(targets)!=1 or None in targets or source in targets or any(
                r['status']!='accepted' or r['reason'] in ('face_rooted_body_view','fragment_face_endpoints','contact_face_attachment') for r in rows):
            continue
        target=next(iter(targets));scenes={r['scene'] for r in rows}|_scenes(db,[source,target])
        if not scenes<=selection or not db.execute('SELECT 1 FROM members WHERE person=? LIMIT 1',(target,)).fetchone():continue
        votes = (tiles.mark(dict(row)) for row in rows)
        if len(independent(votes,config.data['sapiensid']['identities']))<config.data['sapiensid']['identities']['min_support']:continue
        proof=dict(route='body_scene',scenes=sorted(scenes,key=int),cores={source:[r['id'] for r in rows]},
                   contract=contract(config),reason='body_core_confirmed_by_face_bank')
        proof.update(scene_fields(source, rows, plan_limit, proof_bytes))
        saved_proof = encoded(proof)
        proof_bytes += len(saved_proof)
        check_plan(proof_bytes, plan_limit)
        db.execute('INSERT INTO identity_merges VALUES (?,?,?,?,?)',(source,target,time.time(),saved_proof,'local'))
    checkpoint("after_global_body",db)
    return result
