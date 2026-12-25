"""Browse the scene inspector's unassigned observations across one Stash scope."""
from collections import Counter, defaultdict
from contextlib import closing
from itertools import groupby
from operator import itemgetter

from .body_identity import available as bodies_available
from . import body_diagnostics
from .identity_inspection import PAGE_SIZE, TABLES
from .inspection_runtime import open_readonly, stamp
from .models import namespace
from .scene_inspection import UnassignedReader, _unassigned_query


class ScopeUnassignedReader:
    def __init__(self, config, scope=None, *, scene='', minimum=None, metric='', max_gap=None, evidence=''):
        import math
        if scene and (not scene.isascii() or not scene.isdecimal()):
            raise ValueError('Enter one numeric scene ID.')
        if metric not in ('', 'motion', 'defocus', 'blur', 'missing'):
            raise ValueError('Unknown Kim metric.')
        if evidence and evidence not in body_diagnostics.FILTERS:
            raise ValueError('Unknown body evidence filter.')
        self.evidence = evidence
        for limit in (minimum, max_gap):
            if limit is not None and (not math.isfinite(limit) or limit < 0):
                raise ValueError('Limits must be finite and nonnegative.')
        if max_gap is not None and (metric in ('', 'missing') or max_gap > 1):
            raise ValueError('Choose a Kim metric and enter a maximum excess in 0..1.')
        self.scene, self.minimum, self.metric, self.max_gap = scene, minimum, metric, max_gap
        self.config, self.scope = config, scope
        self.namespace = namespace(config)
        self._scene_counts = None

    def _scope(self, db):
        if self.scope is not None:
            return self.scope
        rows = db.execute('SELECT DISTINCT scope FROM scans WHERE namespace=? LIMIT 2',
                          (self.namespace,)).fetchall()
        if len(rows) > 1:
            raise ValueError('This database contains multiple Stash scopes. Start with --scope.')
        return rows[0][0] if rows else None

    def _query(self, scope, kinds):
        queries, args = [], []
        for kind in kinds:
            query, params = _unassigned_query(kind, self.config, scope=scope)
            if self.evidence:
                if kind == 'body':
                    query = ('SELECT base.* FROM (' + query + ') base JOIN body_observations o ON o.id=base.id '
                             'WHERE ' + body_diagnostics.filter_sql(self.evidence))
                    params.append(self.evidence)
                else:
                    query = 'SELECT * FROM (' + query + ') WHERE 0'
            if self.minimum is not None or self.metric:
                query, params = self._quality(kind, query, params)
            if self.scene:
                query = 'SELECT * FROM (' + query + ') WHERE scene=?'
                params.append(self.scene)
            queries.append(query)
            args.extend(params)
        observations = ' UNION ALL '.join(queries)
        return (f"SELECT u.*, CASE WHEN state IN ('withheld','provisional','{body_diagnostics.INSUFFICIENT}') THEN reason END AS group_reason "
                'FROM (' + observations + ') u'), args

    def _quality(self, kind, query, params):
        from .kim_policy import METHOD
        table = TABLES[kind][0]
        path = '$' if kind == 'face' else '$.quality'
        settings = self.config.data['detection'] if kind == 'face' else self.config.data['sapiensid']['collection']
        def number(name):
            field = f"q.quality,'{path}.{name}'"
            return f"CASE WHEN json_valid(q.quality) THEN CASE WHEN json_type({field}) IN ('real','integer') THEN json_extract({field}) END END"
        columns = number('sharpness') + ' AS sharpness'
        checks = []
        values = []
        if self.minimum is not None:
            checks.append('sharpness >= ?')
            values.append(self.minimum)
        if self.metric:
            value = number('kim_blur.' + ('blur' if self.metric == 'missing' else self.metric))
            complete = ' AND '.join(f"({number('kim_blur.' + name)}) BETWEEN 0 AND 1"
                                    for name in ('sharp', 'motion', 'defocus', 'blur'))
            columns += (f", CASE WHEN json_valid(q.quality) THEN CASE WHEN json_extract(q.quality,'{path}.kim_blur.method')=? "
                        f"AND json_extract(q.quality,'{path}.kim_blur.status')='measured' AND {complete} "
                        f"THEN ({value}) END END AS measured")
            params = [METHOD, *params]
            if self.metric == 'missing':
                checks.append('measured IS NULL')
            else:
                cap = settings.get('max_kim_' + self.metric, 0)
                columns += f', ({value}) - ? AS gap'
                params.insert(1, cap)
                # Compare the selected excess only. Prefer rows with no other
                # active Kim failure before sorting on that single score.
                others = [name for name in ('motion', 'defocus', 'blur')
                          if name != self.metric and settings.get('max_kim_' + name)]
                more = ' OR '.join(f"({number('kim_blur.' + name)}) > ?" for name in others) or '0'
                columns += f', ({more}) AS other_kim_failure'
                params[2:2] = [settings['max_kim_' + name] for name in others]
                checks.append('measured IS NOT NULL AND ? > 0 AND gap > 0')
                values.append(cap)
                if self.max_gap is not None:
                    checks.append('gap <= ?')
                    values.append(self.max_gap)
        sql = f'SELECT * FROM (SELECT base.*, {columns} FROM ({query}) base JOIN {table} q ON q.id=base.id)'
        return sql + ' WHERE ' + ' AND '.join(checks), [*params, *values]

    def _counts(self, db, revision):
        # Both the counts and the rows on a page must describe the same snapshot.
        saved = self._scene_counts
        if saved is not None and saved[0] == revision == stamp(self.config.database):
            return saved[1]
        scope = self._scope(db)
        kinds = tuple(TABLES) if bodies_available(db) else ('face',)
        query, args = self._query(scope, kinds)
        rows = db.execute('SELECT scene,kind,state,group_reason,COUNT(*) FROM (' + query +
                          ') GROUP BY scene,kind,state,group_reason ORDER BY length(scene),scene', args)
        result = scope, kinds, [tuple(row) for row in rows]
        if stamp(self.config.database) == revision:
            self._scene_counts = revision, result
        return result

    def groups(self):
        """Return the same kind, state and reason groups as the scene tree."""
        revision = stamp(self.config.database)
        with closing(open_readonly(self.config.database)) as db:
            scope, _, counts = self._counts(db, revision)
        totals = defaultdict(Counter)
        for _, kind, state, reason, count in counts:
            totals[kind, state][reason] += count
        groups = []
        for (kind, state), reasons in sorted(totals.items()):
            group = dict(kind=kind, state=state, count=sum(reasons.values()))
            if state in ('withheld', 'provisional', body_diagnostics.INSUFFICIENT):
                group['reasons'] = [dict(reason=reason, count=count) for reason, count in
                                    sorted(reasons.items(), key=lambda item: (-item[1], item[0]))]
            groups.append(group)
        return scope, groups

    def page(self, *, kind=None, state=None, reason=None, offset=0):
        if kind is not None and kind not in TABLES:
            raise ValueError('Observation kind must be face or body.')
        revision = stamp(self.config.database)
        with closing(open_readonly(self.config.database)) as db:
            scope, kinds, counts = self._counts(db, revision)
            if self.metric or self.minimum is not None:
                query, args = self._query(scope, (kind,) if kind in kinds else kinds)
                query = 'SELECT * FROM (' + query + ') WHERE 1'
                for column, value in (('kind', kind), ('state', state), ('group_reason', reason)):
                    if value is not None:
                        query += ' AND ' + column + '=?'
                        args.append(value)
                order = 'other_kim_failure,gap,' if self.metric and self.metric != 'missing' else ''
                rows = db.execute(query + ' ORDER BY ' + order + 'sharpness DESC,length(scene),scene,cue,kind,id LIMIT ? OFFSET ?',
                                  (*args, PAGE_SIZE + 1, offset)).fetchall()
                return [dict(row) for row in rows[:PAGE_SIZE]], len(rows) > PAGE_SIZE
            # Skip whole scenes using their counts. Only sort observations in
            # the scenes that contribute to this page (including its lookahead).
            scenes, size = [], 0
            for scene, entries in groupby(counts, itemgetter(0)):
                count = sum(n for _, row_kind, row_state, row_reason, n in entries
                            if (kind is None or row_kind == kind) and (state is None or row_state == state)
                            and (reason is None or row_reason == reason))
                if not count:
                    continue
                if not scenes and offset >= count:
                    offset -= count
                    continue
                scenes.append(scene)
                size += count
                if size >= offset + PAGE_SIZE + 1:
                    break
            if not scenes:
                return [], False
            query, args = self._query(scope, (kind,) if kind is not None else kinds)
            query = 'SELECT * FROM (' + query + ') WHERE scene IN (' + ','.join('?' for _ in scenes) + ')'
            args.extend(scenes)
            if state is not None:
                query += ' AND state=?'
                args.append(state)
            if reason is not None:
                query += ' AND group_reason=?'
                args.append(reason)
            rows = db.execute(query + ' ORDER BY length(scene),scene,cue,kind,id LIMIT ? OFFSET ?',
                              (*args, PAGE_SIZE + 1, offset)).fetchall()
            return [dict(row) for row in rows[:PAGE_SIZE]], len(rows) > PAGE_SIZE

    def owner(self, row):
        scan = dict(id=row['scan'], scene=row['scene'], scope=row['scope'], namespace=row['namespace'],
                    policy_sha=row['policy_sha'], status=row['scan_status'])
        return UnassignedReader(self.config, scan, expected_state=row['state'])
