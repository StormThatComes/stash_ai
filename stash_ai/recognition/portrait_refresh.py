"""Select existing portrait targets without recognition or Stash publication."""
from collections.abc import Mapping

from stash_ai.runtime.console import activity
from .database import encoded
from .models import namespace, ensure_assets, asset_selection
from .progress import tracking
from .scan_heads import predicate as current_scan


class LazyAssets(Mapping):
    """Prepare only model assets actually consumed by this invocation."""
    def __init__(self, config, factory, report):
        self.config, self.factory, self.report = config, factory, report
        from .kim_blur import Estimator
        self.kim_blur = Estimator(config)
        self.selective = factory is ensure_assets
        self.paths = {} if self.selective else None
        self.errors = {}

    def _load(self, keys=None):
        group = tuple(keys) if self.selective else ('all',)
        if group in self.errors:
            raise ValueError(self.errors[group])
        needed = self.paths is None or self.selective and any(key not in self.paths for key in group)
        if needed:
            try:
                with activity(self.report, 'prepare required recognition assets'):
                    if self.selective:
                        self.paths.update(self.factory(self.config, write=self.report.write, keys=group))
                    else:
                        self.paths = self.factory(self.config, write=self.report.write)
            except Exception as error:
                from .diagnostics import message
                self.errors[group] = message(error)[:500]
                raise
        return self.paths

    def prepare_identity(self):
        models = self.config.data['models']
        return self._load((models['detector'], models['recognizer']))

    def __getitem__(self, key):
        if key == 'expression_blendshapes':
            keys = ('expression_mesh', 'expression_blendshapes')
        elif key in (self.config.data['models']['detector'], self.config.data['models']['recognizer']):
            models = self.config.data['models']
            keys = (models['detector'], models['recognizer'])
        else:
            keys = (key,)
        return self._load(keys)[key]

    def __iter__(self):
        return iter(asset_selection(self.config)[0] if self.selective else self._load())

    def __len__(self):
        return len(asset_selection(self.config)[0] if self.selective else self._load())


def _target_rows(db, params, *, body=False):
    members, observations = ('body_members', 'body_observations') if body else ('members', 'observations')
    filters = " AND m.status='accepted' AND m.policy=:policy AND o.contract=:contract" if body else ''
    # CROSS JOIN keeps SQLite on the selected IDs and their indexed memberships.
    # An unfiltered refresh leaves the join order to the planner.
    if params['scenes'] is not None:
        source = f"""json_each(:scenes) chosen
            CROSS JOIN scans s ON s.scene=chosen.value AND s.scope=:scope AND s.namespace=:namespace
            CROSS JOIN {observations} o ON o.scan=s.id
            CROSS JOIN {members} m ON m.observation=o.id
            CROSS JOIN people p ON p.id=m.person"""
        if params['performers'] is not None:
            filters += ' AND p.performer IN (SELECT value FROM json_each(:performers))'
    else:
        source = 'people p'
        join = 'JOIN'
        if params['performers'] is not None:
            source = 'json_each(:performers) chosen CROSS JOIN people p ON p.scope=:scope AND p.performer=chosen.value'
            join = 'CROSS JOIN'
        source += f""" {join} {members} m ON m.person=p.id
            {join} {observations} o ON o.id=m.observation
            {join} scans s ON s.id=o.scan"""
    return db.execute(f"""SELECT DISTINCT p.id,p.performer,s.scene,s.id AS scan FROM {source}
        WHERE p.scope=:scope AND p.namespace=:namespace AND p.performer IS NOT NULL
        AND s.scope=p.scope AND s.namespace=p.namespace AND s.status='complete' AND o.rejected IS NULL
        AND {current_scan()} AND NOT EXISTS (SELECT 1 FROM identity_merges a WHERE a.source=p.id)
        {filters}""", params)


def retained_targets(database, config, scope, scene_ids=None, *, performer_ids=None):
    """Current memberships only; never resurrect historical candidate decisions.

    The normal canonical-target pass additionally excludes roots with unresolved
    performer merges. Model namespaces and Stash instances cannot be mixed.
    Performer and scene filters intersect; performer selection alone retains all
    of each selected person's eligible evidence.
    """
    from .body_identity import available, enabled, policy
    from .body_observations import contract

    if scene_ids is not None:
        scene_ids = list(dict.fromkeys(scene_ids))
    if scene_ids == [] or performer_ids is not None and not performer_ids:
        return {}

    db = database.connection
    params = dict(scope=scope, namespace=namespace(config),
                  performers=None if performer_ids is None else encoded(list(dict.fromkeys(performer_ids))))
    include_body = enabled(config) and available(db)
    if include_body:
        params.update(policy=policy(config), contract=contract(config))

    scans = {}

    def collect(rows):
        for row in rows:
            scans.setdefault((row['id'], row['performer']), set()).add((row['scene'], row['scan']))

    chunks = (None,) if scene_ids is None else (scene_ids[i:i+256] for i in range(0, len(scene_ids), 256))
    for chunk in chunks:
        params['scenes'] = None if chunk is None else encoded(chunk)
        with tracking(_target_rows(db, params), 'Read retained portrait identities', unit='assignment',
                      position=0) as assignments:
            collect(assignments)
        if include_body:
            collect(_target_rows(db, params, body=True))
    return {
        person: dict(person=person, performer=performer,
                     scans=[dict(scene=scene, scan=scan) for scene, scan in sorted(items)])
        for (person, performer), items in sorted(scans.items())
    }
