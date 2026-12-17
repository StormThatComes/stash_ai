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


def review(catalogue, group):
    with closing(open_readonly(catalogue.config.database)) as db:
        members = {}
        for performer in group.members:
            _, row = _select(db,catalogue.ns,None,performer,catalogue.scope)
            members[row['id']] = performer
        if not members:
            return []
        sql, args = catalogue._members(db,physical=False)
        if observation_contract(db, catalogue.config) is not None:
            sql = ("SELECT r.*, b.face, json_extract(m.proof,'$.owner_probe') AS probe FROM ("+sql+
                   ") r LEFT JOIN body_observations b ON r.kind='body' AND b.id=r.id "
                   "LEFT JOIN body_members m ON m.observation=b.id")
        else:
            sql = "SELECT r.*,NULL AS face,NULL AS probe FROM ("+sql+") r"
        query = db.execute(sql+' WHERE r.person IN (SELECT value FROM json_each(?)) '
                           'ORDER BY length(r.scene),r.scene,r.scan,r.cue,r.person,r.kind,r.id',
                           (*args,json.dumps(list(members))))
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
            for r in records:
                signal = probe_warning(json.loads(r['probe'] or '{}'),r['person'],members)
                if warnings or signal:
                    marked = (r['id'] in excluded_here or r['face'] in excluded
                              or r['scene'] in group.excluded_scenes)
                    output.append((r['scene'],r['cue'],r['seconds'],members[r['person']],r['kind'],r['id'],
                                   marked, ' · '.join(warnings+([signal] if signal else []))))
        return output
