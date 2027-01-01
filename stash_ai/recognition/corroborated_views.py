"""One generation of attachment views with independently rooted confirmations.

Promotion is read-only and rebuilt from latest durable memberships. Neither a
corroborated view nor this replay's output can supply a promotion root. Keeping
the full source lineage makes lost ownership/support revoke the next capture.
"""
import math

from .clustering import vector,Group,co_presence_allows
from .database import encoded
from .global_views import IdentityView
from .view_prototypes import coverage_threshold,pose_matches
from .promotion_cohorts import PromotionCohorts
from .progress import tracking


def _independent(roots):
    for i,left in enumerate(roots):
        for right in roots[i+1:]:
            if not set(left.source_ids).intersection(right.source_ids):
                return left,right
    return None


def _single_root(view):
    """One strict look needs complete support in two independent source scenes."""
    return view.authority=='strict' and len(view.scene_sources)>=2


def enabled(config):
    grouping=config.data['clustering']
    return grouping['corroborated_view_enrichment'] and (grouping['anchor_view_matching'] or grouping['view_prototypes_enabled'])


def _prior_source(db, config, scope, namespace, *, attachment):
    """Only reuse a derived replay role under the policy that decided it.

    A hybrid merge can turn an entire strict source into attachments. Carrying
    that veto into a new policy would prevent even a cold replay from testing
    the raw faces. The latest candidate determines the role, including when
    switching back to a previously used policy. This never grants ownership.
    """
    from .clustering import matching_policy
    from .historical_references import _source, parameters
    from .reference_compatibility import fallback_sql
    from .reference_roles import latest_candidate_rowid

    source = _source(config, fallback_sql(db, config, namespace), attachment=attachment)
    latest = latest_candidate_rowid('o.id')
    current = f'(SELECT c.policy=? AND c.scan=o.scan FROM candidates c WHERE c.rowid={latest})'
    # Membership-only catalogues never recorded an attachment downgrade.
    source += ' AND ' + (current if attachment else f'COALESCE({current},1)')
    return source, parameters([],config,scope,namespace) + (matching_policy(config),)


def _previous(db, selected, config, scope, namespace, *, attachment):
    if not enabled(config):
        return ()
    source, args = _prior_source(db,config,scope,namespace,attachment=attachment)
    rows = db.execute('SELECT o.id ' + source +
        ' AND s.id IN (SELECT value FROM json_each(?)) ORDER BY o.id',
        args + (encoded([s['scan'] for s in selected]),))
    return (r['id'] for r in rows)


def previous_queries(db,selected,config,scope,namespace):
    return _previous(db,selected,config,scope,namespace,attachment=True)


def previous_strict(db,selected,config,scope,namespace):
    return _previous(db,selected,config,scope,namespace,attachment=False)


def previous_hints(db,config,scope,namespace):
    """Fresh rooted prior looks can defer births, never authorize ownership.

    One prior query scene is enough for a two-parent negative hint. Single-root
    hints and positive promotion require two independent query scenes; source
    evidence is freshly derived in both cases.
    """
    if not enabled(config):return ()
    from .historical_references import capture
    minimum=max(config.data['clustering']['view_min_support'],config.data['recognition']['min_merge_support'])
    source, args = _prior_source(db,config,scope,namespace,attachment=True)
    count=db.execute('SELECT COUNT(*) FROM (SELECT o.scan,o.seconds '+source+
        ' GROUP BY o.scan,o.seconds LIMIT ?)',args+(minimum,)).fetchone()[0]
    if count<minimum:return ()
    # This read-only bank supplies only label-free negative hints. Selected
    # sources must still obtain fresh ownership in the ordinary cold replay.
    history=capture(db,[],config,scope,namespace,'prior-rooted-birth-hints')
    from .reference_usage import ReferenceUsage
    usage=ReferenceUsage(config.data['clustering']['max_reference_bytes'])
    for g in history.groups:usage.add(g.samples,kind='Prior hint strict')
    for v in history.views:usage.add(v.examples,kind='Prior hint views')
    def current_queries():
        return db.execute('SELECT m.person,o.id,o.scan,o.cue,o.seconds,o.geometry,o.quality,'
            'o.dimensions,o.embedding,s.scene '+source+
            ' ORDER BY m.person,o.embedding,o.geometry,o.id',args)

    appearances=_build(db,config,scope,namespace,[],history,usage,minimum_scenes=1,
                       query_rows=current_queries)
    ids=tuple(a.medoid for a in appearances)
    return tuple(db.execute('SELECT o.id,o.geometry,o.dimensions,o.embedding '+source+
        ' AND o.id IN (SELECT value FROM json_each(?)) ORDER BY o.id',args+(encoded(ids),)))


def defer_new_groups(db,config,hints,established):
    if not hints:return ()
    from .clustering import _groups,matching_policy
    from .pose_policy import anchor_sql
    from .view_prototypes import pose_view
    scope,namespace=db.execute('SELECT scope,namespace FROM scans LIMIT 1').fetchone()
    grouping,settings=config.data['clustering'],config.data['recognition']
    threshold=max(settings['match_threshold'],grouping['view_match_threshold'])-max(settings['ambiguity_margin'],grouping['view_ambiguity_margin'])
    import numpy as np
    frozen=[(r['id'],vector(r),pose_view(r['geometry'])) for r in hints]
    used=set()
    for group in _groups(db,scope,namespace,grouping):
        if any(key in established for key in group.sample_ids):continue
        rows=db.execute('SELECT o.id,o.geometry,o.dimensions,o.embedding FROM members m JOIN observations o ON o.id=m.observation WHERE m.person=?',
                        (group.identifier,))
        common=None
        for row in rows:
            q=vector(row)
            angle = pose_view(row['geometry'])
            # Negative birth hints may defer a neutral/unknown mismatch.
            # These hints cannot authorize assignment or train a view.
            matches={i for i,v,p in frozen if float(np.dot(q,v))>=threshold and
                     (pose_matches(row['geometry'],p) or {angle,p} == {'neutral','unknown'})}
            common=matches if common is None else common.intersection(matches)
            if not common:break
        if not common:continue
        used.update(common)
        db.execute("UPDATE candidates SET person=NULL,status='withheld',payload=json_set(payload,'$.prior_reason',"
            "json_extract(payload,'$.reason'),'$.reason','prior_appearance_pending','$.prior_appearance_hints',json(?)) "
            'WHERE policy=? AND person=?',(encoded(sorted(common)),matching_policy(config),group.identifier))
        db.execute('DELETE FROM members WHERE person=?',(group.identifier,))
    return tuple(sorted(used))


def enrich(db,config,scope,namespace,selected,history,usage,*,eligible_ids=None,query_rows=None,validated_hints=None,hint_ids=()):
    """Freeze extra query-only views; no membership or reference-role writes."""
    return _build(db,config,scope,namespace,selected,history,usage,
                  eligible_ids=eligible_ids,query_rows=query_rows,validated_hints=validated_hints,hint_ids=hint_ids)


def _build(db,config,scope,namespace,selected,history,usage,*,eligible_ids=None,query_rows=None,minimum_scenes=2,validated_hints=None,hint_ids=()):
    grouping,settings=config.data['clustering'],config.data['recognition']
    if not enabled(config) or not history.groups or not history.views:
        return ()
    from .historical_references import History,rank,_source,parameters
    from .reference_compatibility import fallback_sql
    import numpy as np
    minimum=max(grouping['view_min_support'],settings['min_merge_support'])
    roots={v.medoid:v for v in history.views if v.authority in ('strict','verified_view')
           and v.support_count>=minimum}
    by_owner={}
    for v in roots.values():by_owner.setdefault(v.group.identifier,[]).append(v)
    by_owner={p:vs for p,vs in by_owner.items() if _independent(vs) is not None or any(_single_root(v) for v in vs)}
    if not by_owner:
        return ()
    # Promotion always uses the original rooted bank, even when called again.
    bank=History(history.groups,tuple(v for v in history.views if v.authority in ('strict','verified_view')),
                 history.people,history.context)
    references=bank.groups+tuple(v.group for v in bank.views)
    threshold=max(settings['match_threshold'],grouping['view_match_threshold'])
    margin=max(settings['ambiguity_margin'],grouping['view_ambiguity_margin'])
    radius=max(coverage_threshold(grouping),math.sqrt((1+grouping['view_cohesion_threshold'])/2))
    rows=(query_rows() if query_rows is not None else db.execute('SELECT m.person,o.id,o.scan,o.cue,o.seconds,o.geometry,o.quality,o.dimensions,o.embedding,s.scene '+
        _source(config,fallback_sql(db,config,namespace),attachment=True)+
        ' ORDER BY m.person,o.embedding,o.geometry,o.id',parameters(selected,config,scope,namespace)))
    output,owner,cohorts=[],None,None

    def emit():
        if owner is None:return
        strict_ids=tuple(i for g in bank.groups if g.identifier==owner for i in g.sample_ids)
        if validated_hints is not None:
            for appearance in cohorts.supported(minimum_scenes=1,track_ids=hint_ids):
                for identifier in (appearance.medoid,)+appearance.validated_ids:
                    validated_hints[identifier]=owner
        for appearance in cohorts.supported(minimum_scenes=minimum_scenes):
            usage.add(appearance.examples,kind='Corroborated attachment view')
            if minimum_scenes==1:
                # Negative hints have no identity, authority, or positive view.
                output.append(appearance)
                continue
            parents=tuple(roots[i] for i in appearance.parents)
            sample,medoid=appearance.sample,appearance.medoid
            queries=appearance.queries
            source_ids=tuple(dict.fromkeys(strict_ids+tuple(i for v in parents for i in v.source_ids)))
            proof=dict(format=2,frozen=True,generation=1,identity=owner,
                query_support=appearance.support,required_support=minimum,scenes=appearance.scenes,
                scene_count=appearance.scene_count,query_ids=queries,source_reference_ids=source_ids,
                parents=[dict(medoid=v.medoid,authority=v.authority,support_ids=v.source_ids,
                              source_scenes=v.source_scenes,source_scene_evidence=v.scene_sources) for v in parents],
                threshold=threshold,cohesion_threshold=grouping['view_cohesion_threshold'],support_radius=radius,
                validation=('one_strict_view_in_two_source_scenes_and_two_disjoint_query_scenes' if len(parents)==1
                            else 'two_disjoint_rooted_views_and_two_query_scenes'))
            output.append(IdentityView(Group(owner,(sample,),True,(medoid,)),appearance.pose,medoid,
                queries,appearance.support,appearance.examples,'corroborated_view',proof))

    with tracking(rows,'Validate rooted query confirmations',unit='observation') as tracked:
        for raw in tracked:
            if eligible_ids is not None and raw['id'] not in eligible_ids:continue
            row=dict(raw);row['person']=history.aliases.get(row['person'],row['person'])
            if owner!=row['person']:
                emit();owner=row['person'];cohorts=PromotionCohorts(roots,radius,minimum,usage)
            if owner not in by_owner:continue
            result=rank([row],bank,config)
            if result is None or result[0]!=owner:continue
            query=vector(row);qualified=[]
            for parent in by_owner[owner]:
                medoid=parent.medoid
                if not pose_matches(row['geometry'],parent.pose):continue
                score=float(np.dot(query,parent.group.samples[0]))
                if score<threshold:continue
                if any(float(np.dot(query,s))<grouping['view_cohesion_threshold'] for s in parent.examples):continue
                # Each root must independently beat all mixed rival identities.
                rival=result[1]['rival_score']
                if rival is not None and score-rival<margin:continue
                from .anchor_views import _competing_anchor
                if _competing_anchor(bank.groups,owner,query,score,margin):continue
                if not co_presence_allows(row.get('_database',db),row,parent.group,references,query,config):continue
                qualified.append(medoid)
            single=[i for i in qualified if _single_root(roots[i])
                    and row['scene'] not in roots[i].source_scenes and row['id'] not in roots[i].source_ids]
            if not single and _independent([roots[i] for i in qualified]) is None:continue
            cohorts.add(row,query,qualified,single=single)
    emit()
    return tuple(output)
