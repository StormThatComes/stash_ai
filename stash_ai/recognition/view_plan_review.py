"""Read-only subgroup experiments, separate from the assignment plan."""
from itertools import combinations

from .fragmentation_records import obs, person
from .frozen_subgroups import nonoverlapping


def alternatives(plans):
    candidates = [p['people'] for p in plans if p['outcome']=='merge' or
                  (p.get('blocker')=='competing_view' and 'confirmed_competitor' in p
                   and p['confirmed_competitor'] is None)]
    selected = nonoverlapping(candidates)
    return {p['people']: dict(selected=p['people'] in selected,
            rival=person((p.get('confirmed_competitor') or {}).get('rival')),
            eligible=p['people'] in candidates) for p in plans}


def checks(db, config, people):
    from .identity_merges import canonical
    from .view_diagnostics import physical_overlap
    from .global_views import _cooccurs
    from .reference_roles import strict_sql
    warnings = set()
    for owner in people:
        if db.execute('SELECT 1 FROM identity_merges WHERE source=? OR target=? LIMIT 1',
                      (owner,owner)).fetchone():
            warnings.add('merge_history')
        if not db.execute('SELECT 1 FROM members WHERE person=? LIMIT 1',(owner,)).fetchone():
            warnings.add('missing_owner')
        if db.execute('SELECT 1 FROM members m JOIN observations o ON m.observation=o.id '
                      'WHERE m.person=? AND NOT ('+strict_sql()+') LIMIT 1',(owner,)).fetchone():
            warnings.add('auxiliary_members')
    for pair in combinations(sorted(people), 2):
        if physical_overlap(db,pair)=='distinct_or_unresolved':
            warnings.add('body_copresence')
        if _cooccurs(db,*pair,config):
            warnings.add('face_copresence')
    mapping = [dict(owner=person(p), current=person(canonical(db,p))) for p in sorted(people)]
    if len({r['current'] for r in mapping}) != len(mapping):
        warnings.add('shared_mapping')
    return dict(observed=sorted(warnings), current_mapping=mapping,
                requires_replay=['history_protection','current_mapping'])


def rebuild(db,config,scope,namespace,focus,labels):
    from .fragmentation_audit import restrictions
    from .global_views import _catalogue
    from .reference_usage import ReferenceUsage
    from .scanning import scan_identity
    usage = ReferenceUsage(config.data['clustering']['max_reference_bytes'])
    result = {}
    for owner,group in focus.items():
        ids, scenes = restrictions(labels,group)
        result[owner] = _catalogue(db,config,scope,namespace,usage=usage,complete=True,
            owner_filter=owner,scan_policy=scan_identity(config,namespace),
            omit=lambda r: obs(r['id']) in ids or (group,r['scene']) in scenes)
    return result
