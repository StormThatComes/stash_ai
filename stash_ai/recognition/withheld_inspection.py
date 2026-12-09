"""Browse the scene inspector's withheld state across one Stash scope."""
from collections import Counter
from contextlib import closing
from itertools import groupby
from operator import itemgetter

from .body_identity import available as bodies_available
from .identity_inspection import PAGE_SIZE, TABLES
from .inspection_runtime import open_readonly, stamp
from .models import namespace
from .scene_inspection import UnassignedReader, _unassigned_query


class WithheldReader:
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
        return "SELECT * FROM (" + " UNION ALL ".join(queries) + ") WHERE state='withheld'", args

    def _counts(self, db, revision):
        # Both the counts and the rows on a page must describe the same snapshot.
        saved = self._scene_counts
        if saved is not None and saved[0] == revision == stamp(self.config.database):
            return saved[1]
        scope = self._scope(db)
        kinds = tuple(TABLES) if bodies_available(db) else ('face',)
        query, args = self._query(scope, kinds)
        rows = db.execute('SELECT scene,kind,reason,COUNT(*) FROM (' + query +
                          ') GROUP BY scene,kind,reason ORDER BY length(scene),scene', args)
        result = scope, kinds, [tuple(row) for row in rows]
        if stamp(self.config.database) == revision:
            self._scene_counts = revision, result
        return result

    def groups(self):
        """Only aggregate metadata is needed for the kind/reason selector."""
        revision = stamp(self.config.database)
        with closing(open_readonly(self.config.database)) as db:
            scope, _, counts = self._counts(db, revision)
        totals = Counter()
        for _, kind, reason, count in counts:
            totals[kind, reason] += count
        groups = [dict(kind=kind, reason=reason, count=count) for (kind, reason), count in totals.items()]
        return scope, sorted(groups, key=lambda group: (-group['count'], group['reason']))

    def page(self, *, kind=None, reason=None, offset=0):
        if kind is not None and kind not in TABLES:
            raise ValueError('Observation kind must be face or body.')
        revision = stamp(self.config.database)
        with closing(open_readonly(self.config.database)) as db:
            scope, kinds, counts = self._counts(db, revision)
            # Skip whole scenes using their counts. Only sort observations in
            # the scenes that contribute to this page (including its lookahead).
            scenes, size = [], 0
            for scene, entries in groupby(counts, itemgetter(0)):
                count = sum(n for _, row_kind, row_reason, n in entries
                            if (kind is None or row_kind == kind) and (reason is None or row_reason == reason))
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
            query += ' AND scene IN (' + ','.join('?' for _ in scenes) + ')'
            args.extend(scenes)
            if reason is not None:
                query += ' AND reason=?'
                args.append(reason)
            rows = db.execute(query + ' ORDER BY length(scene),scene,cue,kind,id LIMIT ? OFFSET ?',
                              (*args, PAGE_SIZE + 1, offset)).fetchall()
            return [dict(row) for row in rows[:PAGE_SIZE]], len(rows) > PAGE_SIZE

    def owner(self, row):
        scan = dict(id=row['scan'], scene=row['scene'], scope=row['scope'], namespace=row['namespace'],
                    policy_sha=row['policy_sha'], status=row['scan_status'])
        return UnassignedReader(self.config, scan, expected_state='withheld')
