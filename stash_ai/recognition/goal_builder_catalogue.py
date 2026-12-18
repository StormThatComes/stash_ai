"""Page the local portrait catalogue and the physical samples used by split goals."""
from contextlib import closing
from io import BytesIO

from PIL import Image

from .body_reports import observation_contract
from .complete_cast import freeze as freeze_cast
from .goal_builder_plan import command_parser
from .identity_inspection import _image
from .identity_report import _select
from .inspection_overlays import _json, paste_body_mask
from .inspection_policy import selection
from .inspection_runtime import cached, open_readonly, check_cancelled
from .merge_goals import resolve as resolve_goals
from .merge_observation_exclusions import resolve as resolve_labels
from .models import namespace
from .performer_splits import freeze as freeze_splits

PAGE = 12
SAMPLE_ORDER = 'length(scene),scene,cue,kind,id'


def context(config, scope):
    return dict(database=str(config.database), yaml=str(config.source_path or ''), scope=scope,
                namespace=namespace(config))


class Catalogue:
    def __init__(self, config, scope=None):
        self.config = config
        self.ns = namespace(config)
        with closing(open_readonly(config.database)) as db:
            if scope:
                if not db.execute('SELECT 1 FROM scans WHERE scope=? AND namespace=? LIMIT 1', (scope, self.ns)).fetchone():
                    raise ValueError('No retained scans for this scope and model namespace.')
            else:
                scopes = list(db.execute('SELECT DISTINCT scope FROM scans WHERE namespace=? LIMIT 2', (self.ns,)))
                if len(scopes) != 1:
                    raise ValueError('Select a database with one retained Stash scope or specify --scope.')
                scope = scopes[0][0]
        self.context = context(config, scope)
        self.scope = scope
        self.selector = self.ns, scope

    def _members(self, db, *, scene=None, person=None, physical=False, owners_only=False):
        parts, params = [], []
        kinds = [('face', 'observations', 'members')]
        if observation_contract(db, self.config) is not None:
            kinds.append(('body', 'body_observations', 'body_members'))
        for kind, table, members in kinds:
            current, args = selection(self.config, kind)
            where = ["s.scope=?", "s.namespace=?", "s.status='complete'", "s.cursor=s.total", current]
            params.extend((self.scope, self.ns, *args))
            if scene:
                where.append('s.scene=?')
                params.append(scene)
            if person:
                where.append('m.person=?')
                params.append(person)
            if kind == 'body':
                where.append("m.status='accepted'")
                if physical:
                    # A linked face accepted by this owner already represents this sample.
                    where.append('NOT EXISTS (SELECT 1 FROM observations f JOIN members fm ON fm.observation=f.id '
                                 'WHERE f.id=o.face AND f.scan=o.scan AND f.cue=o.cue AND fm.person=m.person)')
            columns = f"m.person,o.id,o.scan,s.scene,o.cue,o.seconds,'{kind}' AS kind,(o.crop IS NOT NULL) AS has_crop"
            if owners_only:
                # Deduplicate before joining people. A linked pair has the same owner.
                columns = 'DISTINCT s.scene,m.person'
            parts.append(f'SELECT {columns} FROM {table} o JOIN scans s ON s.id=o.scan '
                         f'JOIN {members} m ON m.observation=o.id WHERE ' + ' AND '.join(where))
        return ' UNION ALL '.join(parts), params

    def _performers(self, search):
        sql = ('SELECT p.id,p.performer FROM people p WHERE p.scope=? AND p.namespace=? '
               "AND p.performer<>'' AND NOT EXISTS (SELECT 1 FROM identity_merges WHERE source=p.id)")
        params = [self.scope, self.ns]
        if search:
            sql += ' AND p.performer LIKE ?'
            params.append('%' + search + '%')
        return sql, params

    @cached
    def _scene_owners(self, scene):
        """One metadata query per catalogue revision, shared by portrait and sample views."""
        with closing(open_readonly(self.config.database)) as db:
            members, args = self._members(db, scene=scene, owners_only=True)
            owners, owner_args = self._performers('')
            sql = ('SELECT DISTINCT sample.scene,owner.performer FROM (' + members + ') sample '
                   'CROSS JOIN (' + owners + ') owner ON owner.id=sample.person '
                   'ORDER BY length(sample.scene),sample.scene')
            groups = {}
            for sid, owner in db.execute(sql, (*args, *owner_args)):
                groups.setdefault(sid, []).append(owner)
            return groups

    def scene_performers(self, search='', scene='', performer=None):
        """Filters narrow the list of scenes, but the count always covers the whole scene."""
        groups = self._scene_owners(scene)
        if performer:
            with closing(open_readonly(self.config.database)) as db:
                _, person = _select(db, self.ns, None, performer, self.scope)
            return {sid: ids for sid, ids in groups.items() if person['performer'] in ids}
        if search:
            return {sid: ids for sid, ids in groups.items() if any(search in pid for pid in ids)}
        return groups

    def scenes(self, search='', scene='', performer=None):
        return list(self.scene_performers(search, scene, performer))

    def portraits(self, search='', scene='', offset=0):
        with closing(open_readonly(self.config.database)) as db:
            sql, params = self._performers(search)
            members, args = self._members(db, scene=scene, physical=True)
            if scene:
                # Read owners once for the selected scene.
                sql += ' AND p.id IN (SELECT person FROM (' + members + '))'
            else:
                # Probe the membership indexes per owner and stop at the first displayable sample.
                sql += ' AND EXISTS (SELECT 1 FROM (' + members + ') sample WHERE sample.person=p.id)'
            params.extend(args)
            rows = db.execute(sql + ' ORDER BY length(p.performer),p.performer,p.id LIMIT ? OFFSET ?',
                              (*params, PAGE+1, offset)).fetchall()
            cards = []
            for person, performer in rows[:PAGE]:
                check_cancelled()
                portrait = db.execute("SELECT image FROM portraits WHERE id=(SELECT id FROM portraits WHERE scope=? AND person=? AND image IS NOT NULL "
                                      "AND status IN ('published','selected','candidate') ORDER BY "
                                      "CASE status WHEN 'published' THEN 0 WHEN 'selected' THEN 1 ELSE 2 END,rowid DESC LIMIT 1)",
                                      (self.scope, person)).fetchone()
                image = None
                if portrait:
                    try:
                        with Image.open(BytesIO(portrait[0])) as source:
                            source.thumbnail((104, 100))
                            image = source.convert('RGB')
                    except (ValueError, OSError, Image.DecompressionBombError):
                        pass
                if image is None:
                    # Limit crop reads to one compatible sample when no portrait has been retained.
                    members, args = self._members(db, person=person, scene=scene)
                    row = db.execute('SELECT kind,id FROM ('+members+') WHERE has_crop LIMIT 1', args).fetchone()
                    if row:
                        image, _ = self._crop(db, *row)
                cards.append((performer, 'Performer '+performer, image))
            return cards, len(rows) > PAGE

    @staticmethod
    def _linked_body(db, face, contract):
        if contract is None:
            return None
        row = db.execute("SELECT b.id FROM body_observations b JOIN body_members bm ON bm.observation=b.id "
                         "JOIN observations f ON f.id=b.face AND f.scan=b.scan AND f.cue=b.cue "
                         "JOIN members fm ON fm.observation=f.id AND fm.person=bm.person "
                         "WHERE b.face=? AND b.contract=? AND bm.status='accepted' "
                         "ORDER BY (b.crop IS NOT NULL) DESC,b.id LIMIT 1", (face, contract)).fetchone()
        return row[0] if row else None

    def _crop(self, db, kind, oid, size=(104, 100), linked=None, *, masks=False):
        scope = dict(scope=self.scope, namespace=self.ns)
        body = oid if kind == 'body' else linked
        mask = None
        if masks and body and db.execute('PRAGMA user_version').fetchone()[0] >= 18:
            mask = db.execute('SELECT m.mask,b.geometry FROM body_quality_masks m '
                              'JOIN body_observations b ON b.id=m.observation JOIN scans s ON s.id=b.scan '
                              'WHERE b.id=? AND s.scope=? AND s.namespace=?', (body, self.scope, self.ns)).fetchone()
        sources = [(kind, oid)]
        if linked:
            sources.append(('body', linked))
            if mask:
                # Show the entire masked person without changing the physical sample's face ID.
                sources.reverse()
        fallback = None
        for source, address in sources:
            image, _ = _image(db, scope, source, address)
            if image is None:
                continue
            image.thumbnail(size, Image.Resampling.LANCZOS)
            if mask:
                bounds = _json(mask['geometry'], {}).get('bounds')
                viewport = bounds
                if source == 'face':
                    quality = db.execute('SELECT quality FROM observations WHERE id=?', (address,)).fetchone()[0]
                    viewport = _json(quality, {}).get('crop_bounds')
                if paste_body_mask(image, mask['mask'], bounds, viewport):
                    return image, True
                # If the mask is unusable, keep the usual face-first preference.
                fallback, mask = image, None
                continue
            return image, False
        return fallback, False

    def locate_sample(self, observation, *, grouped):
        """Resolve the actual owner, visible physical tile and page of a plan label."""
        with closing(open_readonly(self.config.database)) as db:
            members, args = self._members(db)
            owners, owner_args = self._performers('')
            rows = db.execute('SELECT sample.*,owner.performer FROM (' + members + ') sample '
                              'JOIN (' + owners + ') owner ON owner.id=sample.person WHERE sample.id=?',
                              (*args, *owner_args, observation)).fetchall()
            if len(rows) != 1:
                raise ValueError(f'No unique current performer for observation {observation}.')
            row = rows[0]
            if row['kind'] == 'body':
                face = db.execute('SELECT f.id FROM body_observations b JOIN observations f '
                                  'ON f.id=b.face AND f.scan=b.scan AND f.cue=b.cue '
                                  'JOIN members fm ON fm.observation=f.id WHERE b.id=? AND fm.person=?',
                                  (observation, row['person'])).fetchone()
                if face:
                    observation = face[0]
            members, args = self._members(db, person=row['person'], scene=row['scene'] if grouped else '',
                                          physical=True)
            position = db.execute(f'SELECT pos FROM (SELECT id,row_number() OVER (ORDER BY {SAMPLE_ORDER})-1 '
                                  'AS pos FROM (' + members + ')) WHERE id=?', (*args, observation)).fetchone()
            if position is None:
                raise ValueError('Observation changed while navigating. Refresh the gallery.')
            return row['performer'], row['scene'], observation, position[0] // PAGE * PAGE

    def samples(self, performer, scene='', offset=0, *, masks=False):
        with closing(open_readonly(self.config.database)) as db:
            _, person = _select(db, self.ns, None, performer, self.scope)
            members, args = self._members(db, person=person['id'], scene=scene, physical=True)
            rows = list(db.execute(f'SELECT * FROM ({members}) ORDER BY {SAMPLE_ORDER} LIMIT ? OFFSET ?',
                                   (*args, PAGE+1, offset)))
            cards = []
            contract = observation_contract(db, self.config)
            for row in rows[:PAGE]:
                check_cancelled()
                linked = self._linked_body(db, row['id'], contract) if row['kind'] == 'face' else None
                kind = 'face + body' if linked else row['kind']
                image, masked = self._crop(db, row['kind'], row['id'], linked=linked, masks=masks)
                if masks and image is not None:
                    status = 'mask' if masked else 'no mask'
                    caption = f"#{row['scene']} · {row['seconds']:.1f}s · cue {row['cue']}\n{kind} · {status}"
                else:
                    caption = f"Scene {row['scene']} · {row['seconds']:.1f}s\n{kind} · cue {row['cue']}"
                cards.append((row['id'], caption, image))
            return cards, len(rows) > PAGE

    def zoom(self, observation, *, masks=False):
        with closing(open_readonly(self.config.database)) as db:
            contract = observation_contract(db, self.config)
            for kind in ('face', 'body'):
                if kind == 'body' and contract is None:
                    continue
                linked = self._linked_body(db, observation, contract) if kind == 'face' else None
                image, _ = self._crop(db, kind, observation, (960, 720), linked, masks=masks)
                if image is not None:
                    return image
        raise ValueError('No retained crop for this observation.')

    def validate(self, plan, *, full=True):
        """Use the solver's alias, sample ownership and physical label rules before copying."""
        owners = {}
        with closing(open_readonly(self.config.database)) as db:
            if full and any(group.excluded_scenes for group in plan.groups):
                # Removing an entire scene can leave the set without a positive target.
                # Freeze goals as the CLI would, without starting a replay or solver trial.
                args = command_parser().parse_args(plan.arguments(self.context))
                resolve_goals(db, self.config, args.performer_set, scope=self.scope,
                              scene_exclusions=args.exclude_performer_scene,
                              observation_inclusions=args.include_performer_observation or (),
                              observation_exclusions=args.exclude_performer_observation or (),
                              split_performers=args.split_performer, complete_cast_scenes=args.complete_cast_scenes)
                return
            for index, group in enumerate(plan.groups):
                for performer in group.members:
                    _, person = _select(db, self.ns, None, performer, self.scope)
                    if owners.setdefault(person['id'], index) != index:
                        raise ValueError(f'Performer {performer} resolves to an identity in another merge group.')
            if not full:
                # A plan edit only needs identity lookups. Materialize replay inputs on explicit copy.
                for performer in plan.splits:
                    _, person = _select(db, self.ns, None, performer, self.scope)
                    if person['id'] in owners:
                        raise ValueError(f'Performer {performer} is targeted for both merging and splitting.')
                return
            if plan.complete_cast_scenes:
                freeze_cast(db, self.config, self.scope, plan.cast_ranges)
            if plan.splits:
                freeze_splits(db, self.config, self.scope, plan.splits.items(), owners)
            claimed, forbidden = {}, set()
            for kind in ('exclude', 'include'):
                pairs = [(g.members[0], oid) for g in plan.groups for oid in getattr(g, kind)]
                for label in resolve_labels(db, self.config, pairs, self.scope, owners, positive=kind=='include'):
                    group = label['set']
                    for oid in label['observation_ids']:
                        if kind == 'exclude':
                            forbidden.add((group, oid))
                        elif (group, oid) in forbidden or claimed.setdefault(oid, group) != group:
                            raise ValueError('Contradictory labels for a linked physical observation.')
