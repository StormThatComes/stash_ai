"""Resolve independently established scene cores using one frozen partition.

Only complete mutually compatible components can consolidate. The existing
consolidation engine also preserves outsider competition and co-presence; no
merged output becomes another nomination's evidence. This pass supplies strict
thresholds, rather than the stronger thresholds for appearance-only views.
"""
from dataclasses import replace

from .clustering import Group, _groups, matching_policy
from .config import plain
from .global_views import IdentityView, merge_views
from .reference_usage import ReferenceUsage


def resolve(database, selected, config, *, progress=None):
    if not selected or not config.data['clustering']['anchor_view_matching']:
        return
    db=database.connection
    scope=db.execute('SELECT scope,namespace FROM scans WHERE id=?',(selected[0]['scan'],)).fetchone()
    usage=ReferenceUsage(config.data['clustering']['max_reference_bytes'],progress)
    groups=_groups(db,*scope,config.data['clustering'],usage=usage,stage='frozen_local_cores')
    if len(groups)<2:
        return
    summaries=summary_views(groups,usage)
    from .replay_intervention import allow
    if not allow('strict_partition'):
        return
    merge_views(database,summaries,planner_config(config),matching_policy(config),
                evidence_field='strict_partition',subcomponents=False)


def summary_views(groups,usage):
    """Centroids shortlist only; complete-component proofs use original samples."""
    import numpy as np
    summaries=[]
    for group in groups:
        centre=np.mean(group.samples,axis=0,dtype='float64')
        length=float(np.linalg.norm(centre))
        if not length:
            continue
        # Packed scoring uses weak immutable owners; writable summaries would
        # force rebuilding the entire summary matrix for every lookup.
        sample=np.frombuffer(np.asarray(centre/length,dtype='<f4').tobytes(),dtype='<f4')
        usage.add((sample,),kind='Strict core summary')
        summaries.append(IdentityView(Group(group.identifier,(sample,),True,group.sample_ids),
            'other',group.sample_ids[0],group.sample_ids,len(group.samples),tuple(group.samples),'strict_core'))
    return tuple(summaries)


def planner_config(config):
    # The strict route already uses a minimum of one and the strict floor.
    # Retain the configured view floor and merge support for corroboration.
    data = plain(config.data)
    data['clustering'].update(view_match_threshold=data['recognition']['match_threshold'],
                              view_ambiguity_margin=data['recognition']['ambiguity_margin'])
    return replace(config, data=data)


def reciprocal_support(db, left, right, config, low, mean):
    """Allow one marginal edge between independently tight, separate scene cores.

    No sample may fail the mean match threshold. Keep the existing component,
    co-presence, outsider and binding checks on the original frozen catalogue.
    """
    import numpy as np
    from itertools import combinations
    settings, views = config.data['recognition'], config.data['clustering']
    margin = settings['ambiguity_margin']
    match = settings['match_threshold']
    cohesion = views['cohesion_threshold']
    required = max(2, settings['min_merge_support'], views['view_min_support'])
    lower = max(views['view_cohesion_threshold'], cohesion - min(.01, margin / 2))
    if (not views.get('anchor_view_matching') or low < lower or match <= 0
            or mean < match + max(.08, 4 * margin) or db is None):
        return
    for view in (left, right):
        if (not required <= len(view.examples) <= 8 or view.support_count != len(view.examples)
                or len(set(view.support)) != len(view.examples)
                or any(not match + 2 * margin <= float(a @ b) < .98
                       for a, b in combinations(view.examples, 2))):
            return
    scores = np.array([[float(a @ b) for b in right.examples] for a in left.examples])
    if (np.count_nonzero(scores < cohesion) != 1 or np.count_nonzero(scores < match + margin) != 1
            or min(scores.mean(axis=0).min(), scores.mean(axis=1).min()) < match
            or min(scores.max(axis=0).min(), scores.max(axis=1).min()) < match + 2 * margin):
        return
    # A different cue within the same scene is not an independent return.
    scenes = []
    for view in (left, right):
        from .database import encoded
        data = db.execute('SELECT s.scene,o.cue FROM observations o JOIN scans s ON o.scan=s.id '
                          'WHERE o.id IN (SELECT value FROM json_each(?))', (encoded(view.support),)).fetchall()
        if len(set(map(tuple, data))) != len(view.examples):
            return
        scenes.append({row[0] for row in data})
    if not scenes[0].isdisjoint(scenes[1]):
        return
    return dict(minimum=lower, cohesion=cohesion, marginal_pairs=1,
                weakest_mean=float(min(scores.mean(axis=0).min(), scores.mean(axis=1).min())))
