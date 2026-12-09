"""Browse the scene inspector's unassigned observations across one Stash scope."""
from collections import Counter, defaultdict
from contextlib import closing
from itertools import groupby
from operator import itemgetter

from .body_identity import available as bodies_available
from .identity_inspection import PAGE_SIZE, TABLES
from .inspection_runtime import open_readonly, stamp
from .models import namespace
from .scene_inspection import UnassignedReader, _unassigned_query


class ScopeUnassignedReader:
    def __init__(self, config, scope=None):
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
            queries.append(query)
            args.extend(params)
        observations = ' UNION ALL '.join(queries)
        return ("SELECT u.*, CASE WHEN state='withheld' THEN reason END AS withheld_reason "
                'FROM (' + observations + ') u'), args

    def _counts(self, db, revision):
        # Both the counts and the rows on a page must describe the same snapshot.
        saved = self._scene_counts
        if saved is not None and saved[0] == revision == stamp(self.config.database):
            return saved[1]
        scope = self._scope(db)
        kinds = tuple(TABLES) if bodies_available(db) else ('face',)
        query, args = self._query(scope, kinds)
        rows = db.execute('SELECT scene,kind,state,withheld_reason,COUNT(*) FROM (' + query +
                          ') GROUP BY scene,kind,state,withheld_reason ORDER BY length(scene),scene', args)
        result = scope, kinds, [tuple(row) for row in rows]
        if stamp(self.config.database) == revision:
            self._scene_counts = revision, result
        return result

    def groups(self):
        """Return the same kind, state and withheld reason groups as the scene tree."""
        revision = stamp(self.config.database)
        with closing(open_readonly(self.config.database)) as db:
            scope, _, counts = self._counts(db, revision)
        totals = defaultdict(Counter)
        for _, kind, state, reason, count in counts:
            totals[kind, state][reason] += count
        groups = []
        for (kind, state), reasons in sorted(totals.items()):
            group = dict(kind=kind, state=state, count=sum(reasons.values()))
            if state == 'withheld':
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
                query += ' AND withheld_reason=?'
                args.append(reason)
            rows = db.execute(query + ' ORDER BY length(scene),scene,cue,kind,id LIMIT ? OFFSET ?',
                              (*args, PAGE_SIZE + 1, offset)).fetchall()
            return [dict(row) for row in rows[:PAGE_SIZE]], len(rows) > PAGE_SIZE

    def owner(self, row):
        scan = dict(id=row['scan'], scene=row['scene'], scope=row['scope'], namespace=row['namespace'],
                    policy_sha=row['policy_sha'], status=row['scan_status'])
        return UnassignedReader(self.config, scan, expected_state=row['state'])
