"""One offline ZIP from a consistent, read-only recognition snapshot."""
from collections import Counter, defaultdict
from contextlib import closing
from itertools import chain
import json
import os
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from . import fragmentation_goals, fragmentation_history
from .evidence_pixels import alias_scope
from .fragmentation_pairs import Comparisons, pair_counts
from .fragmentation_records import Records, code, key, numbers, obs, person, settings, tally
from .inspection_runtime import check_cancelled, open_readonly
from .run_cache import scope as cache_scope


def line(record):
    return (json.dumps(record, sort_keys=True, allow_nan=False, separators=(',', ':'))+'\n').encode()


def document(archive, name, record):
    # Bound transient JSON memory independently of the size of the catalogue.
    import io
    with archive.open(name+'.json', 'w', force_zip64=True) as raw:
        with io.TextIOWrapper(raw, encoding='utf-8', newline='\n') as stream:
            json.dump(record, stream, sort_keys=True, allow_nan=False, indent=2)
            stream.write('\n')


def boundaries(timeline):
    for group, cues in sorted(timeline.items()):
        previous = None
        for cue, people in sorted(cues.items()):
            if len(people) > 1:
                yield dict(group=group, cue=cue, together=sorted(people))
                previous = None
                continue
            current = next(iter(people))
            if previous and current != previous[1]:
                yield dict(group=group, from_cue=previous[0], to_cue=cue, gap=cue-previous[0]-1,
                           people=[previous[1], current])
            previous = cue, current


def scene_hints(records, scan):
    """Keep Inspect's nominations separate from explicit user labels."""
    from .fragment_pair_report import ranked
    candidates, rivals = ranked(records.db, scan['id'], records.config, 20)
    def hint(row):
        # A co-presence veto can identify only a cue and the two fragments.
        return dict(observation=obs(row.get('observation')), peer=obs(row.get('peer')),
                    reason=code(row['reason']), fragments=[person(p) for p in row['fragments']],
                    **numbers(row, ('cue', 'support_cues', 'opposing_cues', 'previous_cue', 'next_cue',
                                    'recorded', 'measured', 'limit', 'partner_score')))
    return dict(candidates=list(map(hint, candidates)), rivals=list(map(hint, rivals)))


def observations(archive, records, scans, memberships, summary, excluded, owners, review=None, impact=None):
    results = []
    with archive.open('observations.jsonl', 'w', force_zip64=True) as out:
        for scene, scan in scans.items():
            check_cancelled()
            item = {k: scan[k] for k in ('scene', 'rebuild', 'explicitly_selected', 'superseded_since_run') if k in scan}
            results.append(item)
            if scan.get('superseded_since_run'):
                continue
            item.update({k: scan[k] for k in ('total', 'cursor', 'complete', 'policy_matches_current')})
            item.update(scan=key('s', scan['id']), counts={}, identities={})
            timeline = defaultdict(lambda: defaultdict(set))
            for record in chain(records.faces(scan), records.bodies(scan)):
                record['scene'] = scene
                owner = record['member']
                if owner and record.get('contract_matches_current', True):
                    owners.update((owner,group) for group in excluded.get(record['id'], ()))
                if owner and record.get('contract_matches_current', True):
                    fragment = item['identities'].setdefault(owner, dict(first_cue=record['cue'],
                        last_cue=record['cue'], memberships=Counter(), reasons=Counter()))
                    fragment['first_cue'] = min(fragment['first_cue'], record['cue'])
                    fragment['last_cue'] = max(fragment['last_cue'], record['cue'])
                    fragment['memberships'][record['kind']] += 1
                    fragment['reasons'][(record['decision'] or {}).get('reason') or 'unknown'] += 1
                if goal := memberships.get(record['id']):
                    record['solver_member'] = goal
                    if owner:
                        timeline[goal['group']][record['cue']].add(owner)
                tally(item['counts'], record)
                tally(summary['counts'], record)
                if review is not None:
                    review.add(record)
                if impact is not None:
                    impact.add(record)
                out.write(line(record))
            item['fragment_boundaries'] = list(boundaries(timeline))
            if records.has_body and 'body' in item['counts'] and scan['complete'] and scan['policy_matches_current']:
                item['unlabelled_hints'] = scene_hints(records, scan)
    return results


def write_report(archive, db, config, context, plan, *, homogeneity=False, truth=None, vtt=True, mode='standard'):
    from .extended_review import MODES
    if mode not in MODES:
        raise ValueError('Unknown fragmentation export mode.')
    extended = mode != 'standard'
    scope, ns = context['scope'], context['namespace']
    if plan is None:
        goals = dict(groups=[])
        latest = fragmentation_history.latest(db, scope, ns)
        scenes = set(latest.values())
    else:
        latest = None
        goals = fragmentation_goals.resolve_plan(db, config, context, plan)
        scenes = fragmentation_goals.selected_scenes(db, goals)
    scans = fragmentation_history.select(db, config, context, scenes, latest_scans=latest)
    runs = fragmentation_history.history(db, config, scope, scans, latest_scans=latest)
    labels, focus, sources, memberships = fragmentation_goals.prepare(goals, scans)
    del goals
    records = Records(db, config, scope, ns)
    groups = labels['groups']
    from .run_diagnostics import _source_digest
    from .fragmentation_audit import conflicts, restrictions
    summary = dict(export_source_sha256=_source_digest(), format=1, kind='recognition_fragmentation_review',
                   selection='latest_rebuild' if plan is None else 'solver_builder',
                   scenes=len(scans), scenes_without_run=sum(not r['rebuild'] for r in scans.values()),
                   superseded_scenes=sum(bool(r.get('superseded_since_run')) for r in scans.values()),
                   groups=len(groups), fragmented_groups=sum(g['current_fragments'] > 1 for g in groups),
                   excess_fragments=sum(max(0, g['current_fragments']-1) for g in groups),
                   members_without_current_samples=sum(not m['current_samples'] for g in groups for m in g['members']),
                   counts={}, pairs={}, face_policy=key('m', records.face_policy), body_policy=key('m', records.body_policy),
                   gate_columns=['status', 'operator', 'measured', 'threshold', 'signed_margin'],
                   interpretation=[
                       'Stage counts per route are disjoint. Pair blockers and component blockers may overlap.',
                       'After exclusions rescores retained face witnesses only. No refit, new references or change to copresence.',
                       'Projected cast counts use observed current members only. Flags indicate review, never automatic approval.',
                       'Group indices start at zero. Group members indicate a requested merge. Individual memberships can be noisy.',
                       'Observation rows include context from other people and rejections. Linked face and body can be one sample.',
                       'Body diagnosis.* counts group retained rejected.* rows by display cause. Do not add these totals together.',
                       'Body evidence.* flags can overlap and include accepted samples. They never change admission or membership.',
                       'A boundary marks a change of assigned fragment among observed goal samples. Gaps do not identify their owner.',
                       'Unlabelled scene hints include up to 20 candidates and 20 rivals. These are inspection leads only.',
                       'Run counts refer to the original selection. Each scan points to its latest retained rebuild, when available.',
                       'Decisions are the last retained records. Only the matching policy comparison links them to current settings.',
                       'Pair measurements and components use current frozen references. They do not reconstruct an earlier veto or certify a replay.',
                       'Different-group controls are hard examples selected by similarity. They cannot estimate the population false merge rate.',
                       'Missing measurements are unknown. Witness examples are capped at 16 per decision.'])
    document(archive, 'goals', labels)
    document(archive, 'runs', dict(current=settings(config.data), retained=runs))
    excluded = defaultdict(set)
    for group in groups:
        for i in restrictions(labels, group['index'])[0]:
            excluded[i].add(group['index'])
    from .fragmentation_homogeneity import Review
    review=Review(labels,truth or {}) if extended or homogeneity or truth is not None else None
    from .review_geometry import Impact
    impact = Impact() if extended else None
    scenes = observations(archive, records, scans, memberships, summary, excluded, labels.setdefault('_excluded_owners', set()),review,impact)
    if impact is not None:
        with archive.open('withdrawals.jsonl','w',force_zip64=True) as out:
            for row in impact.results(labels):
                out.write(line(row))
        del impact
    if review is not None:
        document(archive,'homogeneity',review.report())
    if vtt:
        from .fragmentation_vtt import write
        summary['vtt'] = write(archive, records, scans, scenes, memberships, excluded)
    document(archive, 'scenes', scenes)
    del memberships
    comparisons = Comparisons(db, config, scope, ns, focus, labels=labels)
    comparisons.exclusions(labels)
    summary['cast_projection'] = dict(conflicts(comparisons.components, labels, scenes))
    summary['measurement_coverage'] = comparisons.coverage
    audit = {}
    if focus and config.data['sapiensid']['global_matching']['enabled']:
        from .global_body_audit import compare, changes
        audit = comparisons.optional('global_body_recheck', lambda: compare(db, config, scope, ns, scans))
        from .fragmentation_records import person as token
        def pairs(bank):
            return {tuple(sorted(map(token, pair))): proof for pair, proof in bank.items()}
        audit['changes'] = changes(audit, {token(p): g for p, g in focus.items()},
                                   pairs(comparisons.body), pairs(comparisons.hybrid), comparisons.split_ids)
        audit['coverage'] = comparisons.coverage.pop('global_body_recheck')
    document(archive, 'catalogue', dict(global_body_audit=audit, references=comparisons.references(), components=comparisons.components,
                                        subgroup_search=comparisons.subgroups))
    affected = defaultdict(set)
    with archive.open('pairs.jsonl', 'w', force_zip64=True) as out:
        for row in comparisons.rows(sources, exhaustive=extended):
            pair_counts(summary['pairs'], affected, row)
            out.write(line(row))
    summary['blockers_by_affected_group'] = [
        dict(blocker=name, groups=sorted(ids), count=len(ids))
        for name, ids in sorted(affected.items(), key=lambda item: (-len(item[1]), item[0]))]
    if extended:
        from .extended_review import write
        write(archive, records, scans, labels, summary, comparisons, mode)
    document(archive, 'summary', summary)
    return summary


def export(config, context, plan, output, *, homogeneity=False, truth=None, vtt=True, mode='standard', previous=None):
    """Publish a completed private archive only if the destination is still free."""
    path = Path(output).expanduser().absolute()
    if path.suffix.lower() != '.zip':
        raise ValueError('Choose a new .zip file for the fragmentation report.')
    if path.exists() or path.is_symlink():
        raise FileExistsError(f'Choose a new file. Output already exists at {path}')
    fd, staging = tempfile.mkstemp(prefix='.fragmentation-', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream, closing(open_readonly(config.database)) as db, cache_scope(config), \
                alias_scope(db, context['scope'], context['namespace'],
                            budget=config.data['clustering']['max_reference_bytes']), \
                ZipFile(stream, 'w', compression=ZIP_DEFLATED) as archive:
            summary = write_report(archive, db, config, context, plan, homogeneity=homogeneity, truth=truth, vtt=vtt, mode=mode)
        if previous is not None:
            from .review_compare import append
            summary['comparison']=append(previous,staging)
        check_cancelled()
        os.link(staging, path)
        return summary
    finally:
        os.unlink(staging)


def execute(args, config):
    from .goal_builder_catalogue import Catalogue
    from .goal_builder_plan import Plan
    context = Catalogue(config, args.scope).context
    plan = Plan.read(args.draft, context) if args.draft else None
    truth=None
    if getattr(args,'truth_labels',None):
        from .threshold_tuning import read_json, truth_split
        truth=read_json(args.truth_labels)
        truth_split(truth)  # same validation as tune
    summary = export(config, context, plan, args.output, homogeneity=getattr(args, 'homogeneity', False),
                     truth=truth, vtt=not getattr(args, 'no_vtt', False), mode=getattr(args,'export_mode','standard'),
                     previous=getattr(args,'compare_with',None))
    print(f"Fragmentation report written to {args.output} ({summary['groups']} groups, {summary['scenes']} scenes).")
    return 0
