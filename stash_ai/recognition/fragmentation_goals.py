"""Resolve a Solver Builder draft using the same evidence rules as report-merge."""
from collections import Counter, defaultdict
from dataclasses import replace

from .database import encoded
from .fragmentation_records import code, obs, person
from .goal_builder_plan import command_parser
from .merge_goals import resolve


def resolve_plan(db, config, context, plan):
    # A saved checkpoint, holdout file or output path is never opened by an export.
    options = {k: v for k, v in plan.options.items()
               if k in ('goal-policy', 'physical-pair', 'include-performer-track')}
    args = command_parser().parse_args(replace(plan, options=options, resume=False).arguments(context))
    goals = resolve(db, config, args.performer_set or [], scope=context['scope'], policy=args.goal_policy,
                   split_performers=args.split_performer, complete_cast_scenes=args.complete_cast_scenes,
                   scene_exclusions=args.exclude_performer_scene or (),
                   observation_exclusions=args.exclude_performer_observation or (),
                   observation_inclusions=args.include_performer_observation or (),
                   physical_pairs=args.physical_pair, track_inclusions=args.include_performer_track or ())

    from .reference_roles import strict_sql
    from .body_identity import available
    for split in goals.get('performer_splits', ()):
        examples = split['examples']
        roles = {i: 'strict_face' if strict else 'face_attachment' for i, strict in db.execute(
            'SELECT o.id,'+strict_sql()+' FROM observations o JOIN members m ON m.observation=o.id '
            'WHERE o.id IN (SELECT value FROM json_each(?))', (encoded(examples),))}
        if available(db):
            for i, role, reason in db.execute("SELECT observation,role,json_extract(proof,'$.reason') FROM body_members "
                    "WHERE observation IN (SELECT value FROM json_each(?))", (encoded(examples),)):
                roles[i] = 'body_core' if role=='anchor' or reason=='body_scene_core' else 'body_attachment'
        split['review_roles'] = {obs(i): roles.get(i, 'unknown') for i in examples}
    return goals


def selected_scenes(db, goals):
    scenes = {r['scene'] for g in goals['groups'] for m in g['members'] for r in m['observations']}
    for field in ('complete_cast_scenes', 'positive_observations', 'observation_exclusions', 'scene_exclusions'):
        scenes.update(row['scene'] for row in goals.get(field, ()))
    from .performer_splits import addresses
    from .body_identity import available
    ids = list(addresses(goals)) + list(goals.get('explicit_physical_pairs', {}))
    if ids:
        for table in (['observations', 'body_observations'] if available(db) else ['observations']):
            scenes.update(row[0] for row in db.execute(
                f'SELECT DISTINCT s.scene FROM {table} o JOIN scans s ON o.scan=s.id '
                'WHERE o.id IN (SELECT value FROM json_each(?)) AND s.scope=? AND s.namespace=?',
                (encoded(ids), goals['scope'], goals['namespace'])))
    return scenes


def member_record(member, scans):
    rows = member['observations']
    current = [r for r in rows if scans[r['scene']]['id'] == r['scan']]
    counts = Counter((r['evidence_kind'], r['sample_role']) for r in current)
    return dict(identity=person(member['identity_id']), requested_performers=member['requested_ids'],
                retained_samples=len(rows), current_samples=len(current), superseded_samples=len(rows)-len(current),
                excluded_samples=len(member.get('excluded_observations', ())),
                role_counts={kind+'.'+role: n for (kind, role), n in counts.items()},
                body_availability=Counter(r['body_state'] for r in current),
                body_reasons=Counter(code(r['body_reason']) or 'unknown' for r in current if r['body_reason']),
                current_scenes=Counter(r['scene'] for r in current))


def prepare(goals, scans):
    focus, sources, memberships = {}, defaultdict(dict), {}
    groups = []
    for group in goals['groups']:
        index = group['index']
        members = []
        for member in group['members']:
            identity = member['identity_id']
            focus[identity] = index
            members.append(member_record(member, scans))
            for row in member['observations']:
                scene = row['scene']
                if scans[scene]['id'] != row['scan']:
                    continue
                sources[identity][scene] = row['scan']
                memberships[obs(row['id'])] = dict(group=index, role=row['goal_role'], sample_role=row['sample_role'],
                    body_role=row['body_role'], body_state=row['body_state'], body_reason=code(row['body_reason']))
        evidence = group.get('identity_evidence') or group['construction_evidence']
        sizes = [m['current_samples'] for m in members if m['current_samples']]
        scenes = Counter(scene for m in members for scene in m['current_scenes'])
        groups.append(dict(index=index, members=members, current_fragments=len(sizes),
                           current_samples=sum(sizes), largest_fragment_share=max(sizes)/sum(sizes) if sizes else None,
                           fragments_per_scene=scenes, within_scene_excess=sum(n-1 for n in scenes.values()),
                           retained_support=dict(basis=evidence['basis'], independent_core=len(evidence['core_units']),
                               required_core=evidence['core_required'], independent_soft=len(evidence['soft_units']),
                               protected_scenes=evidence['protected_scenes']),
                           excluded_members=[member_record(m, scans) for m in group.get('excluded_members', ())]))
    labels = dict(groups=groups, policy=goals.get('goal_policy'),
        splits=[dict(performer=s['performer_id'], identity=person(s['identity_id']), samples=len(s['samples']),
                     review_roles=s.get('review_roles', {}),
                     different_people=[obs(i) for i in s['examples']]) for s in goals.get('performer_splits', ())],
        complete_cast=[dict(scene=r['scene'], maximum=r['maximum']) for r in goals.get('complete_cast_scenes', ())],
        scene_exclusions=[dict(group=r['set'], scene=r['scene']) for r in goals.get('scene_exclusions', ())],
        physical_pairs=[dict(face=obs(a), body=obs(b)) for a, b in goals.get('explicit_physical_pairs', {}).items()])
    for name in ('positive_observations', 'observation_exclusions'):
        labels[name] = [dict(group=r['set'], scene=r['scene'], from_track='track' in r,
                            requested=[obs(i) for i in r['requested_observation_ids']],
                            physical_sample=[obs(i) for i in r['observation_ids']]) for r in goals.get(name, ())]
    return labels, focus, sources, memberships
