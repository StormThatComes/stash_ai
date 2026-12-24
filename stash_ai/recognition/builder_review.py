"""Read-only pre-merge review of the proposed group's physical samples and audit votes."""
from collections import Counter
from contextlib import closing
from itertools import groupby
import json

from .body_reports import observation_contract
from .identity_report import _select
from .inspection_runtime import check_cancelled, open_readonly


def probe_warning(probe, owner, members):
    if not probe:
        return None
    votes = [probe.get(side) or {} for side in ('full','masked')]
    winners = [v.get('owner') for v in votes]
    if not all(winners):
        return None
    if winners[0]!=winners[1]:
        return 'Full / masked disagree'
    if (winners[0] != owner and winners[0] not in members
            and all((v.get('margin') or 0)>.05 and (v.get('score') or 0)>.05 for v in votes)):
        return 'Both votes outside group'


def prior_exclusions(catalogue, path):
    from .builder_labels import restore
    from .goal_builder_plan import Plan
    verified = set()

    def rebind(plan, frozen):
        _, unknown = restore(plan, catalogue, frozen)
        verified.update(oid for group in plan.groups for oid in group.exclude if oid not in unknown)

    Plan.read(path, catalogue.context, rebind=rebind)
    return verified


def review(catalogue, group, *, previous=None):
    prior = prior_exclusions(catalogue, previous) if previous else set()
    with closing(open_readonly(catalogue.config.database)) as db:
        members = {}
        for performer in group.members:
            _, row = _select(db,catalogue.ns,None,performer,catalogue.scope)
            members[row['id']] = performer
        if not members:
            return []
        sql, args = catalogue._members(db,physical=False)
        from . import final_owner_review as final
        last, data = None, None
        if observation_contract(db, catalogue.config) is not None:
            sql = ("SELECT r.*, b.face, json_extract(m.proof,'$.owner_probe') AS probe, "
                   "json_extract(m.proof,'$.paired_banks') AS paired, json_extract(m.proof,'$.reason') AS route, "
                   "json_extract(m.proof,'$.two_anchor_review') AS dual, b.geometry AS pose FROM ("+sql+
                   ") r LEFT JOIN body_observations b ON r.kind='body' AND b.id=r.id "
                   "LEFT JOIN body_members m ON m.observation=b.id")
        else:
            sql = "SELECT r.*,NULL AS face,NULL AS probe,NULL AS route,NULL AS dual FROM ("+sql+") r"
        query = db.execute(sql+' WHERE r.person IN (SELECT value FROM json_each(?)) '
                           'ORDER BY length(r.scene),r.scene,r.scan,r.cue,r.person,r.kind,r.id',
                           (*args,json.dumps(list(members))))
        from .probe_redirects import current, normalized
        from .fragmentation_records import person
        aliases = current(db, catalogue)
        owners = set(map(person, members)) if aliases else members
        excluded = set(group.exclude)
        output = []
        for _, cue in groupby(query,lambda row:(row['scan'],row['cue'])):
            check_cancelled()
            records = list(cue)
            counts = Counter(r['kind'] for r in records)
            warnings = []
            if len({r['person'] for r in records})>1:
                warnings.append('Shared cue')
            if counts['face']>1:
                warnings.append('Multiple faces')
            if counts['body']>1:
                warnings.append('Multiple bodies')
            linked = {r['face'] for r in records if r['face'] and r['id'] in excluded}
            excluded_here = excluded | linked
            earlier = prior | {r['face'] for r in records if r['face'] and r['id'] in prior}
            for r in records:
                probe = normalized(json.loads(r['probe'] or '{}'), aliases, raw=True)
                owner = person(r['person']) if aliases else r['person']
                signal = probe_warning(probe, owner, owners)
                notes = warnings + ([signal] if signal else [])
                if r['route'] in final.ROUTES:
                    if last != r['scan'] or data is None:
                        last, data = r['scan'], final.index(db, r['scan'])
                    collision = final.assess(data, r['cue'], r['person'], json.loads(r['pose'] or '{}'))
                    if collision:
                        notes.append(f"Recurring face · {collision['cues']} cues · {collision['spatial']}")
                    paired = normalized(json.loads(r['paired'] or '{}'), aliases, raw=True)
                    if warning := final.joint_warning(r['route'], probe, paired):
                        notes.append(warning)
                    if r['dual'] and json.loads(r['dual']).get('weak'):
                        notes.append('Two-anchor core · weak witness')
                if r['id'] in earlier or r['face'] in prior:
                    notes.append('Excluded in prior review')
                if notes:
                    marked = (r['id'] in excluded_here or r['face'] in excluded
                              or r['scene'] in group.excluded_scenes)
                    output.append((r['scene'],r['cue'],r['seconds'],members[r['person']],r['kind'],r['id'],
                                   marked, ' · '.join(notes)))
        return output
