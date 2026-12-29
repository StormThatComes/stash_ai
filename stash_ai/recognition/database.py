"""One independently owned SQLite for all face evidence, history and recovery."""
from contextlib import AbstractContextManager
from functools import lru_cache
from stash_ai.runtime.cleanup import closing, cleanup
import json
import os
import re
import tempfile
import threading
from pathlib import Path
import sqlite3
import time
import uuid

APPLICATION_ID = 0x46524347  # FRCG; never accept a tagger or arbitrary database.
SCHEMA_VERSION = 20
SCHEMA = '''
CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE runs (id TEXT PRIMARY KEY, scope TEXT NOT NULL, selection TEXT NOT NULL,
 config TEXT NOT NULL, started REAL NOT NULL, finished REAL, status TEXT NOT NULL,
 summary TEXT NOT NULL DEFAULT '{}', error TEXT);
CREATE TABLE models (namespace TEXT PRIMARY KEY, provenance TEXT NOT NULL);
CREATE TABLE scans (id TEXT PRIMARY KEY, scope TEXT NOT NULL, scene TEXT NOT NULL,
 namespace TEXT NOT NULL, input_sha TEXT NOT NULL, policy_sha TEXT NOT NULL,
 manifest TEXT NOT NULL, coverage TEXT NOT NULL, total INTEGER NOT NULL,
 cursor INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL DEFAULT 'partial',
 UNIQUE(scope,scene,namespace,input_sha,policy_sha));
CREATE TABLE observations (id TEXT PRIMARY KEY, scan TEXT NOT NULL REFERENCES scans(id),
 cue INTEGER NOT NULL, seconds REAL NOT NULL, source TEXT NOT NULL, rect TEXT NOT NULL,
 geometry TEXT NOT NULL, quality TEXT NOT NULL, rejected TEXT,
 dimensions INTEGER NOT NULL, embedding BLOB, crop BLOB);
CREATE INDEX observations_scan ON observations(scan,cue,id);
CREATE INDEX scans_latest ON scans(scope,namespace,scene);
CREATE TABLE people (id TEXT PRIMARY KEY, scope TEXT NOT NULL, namespace TEXT NOT NULL,
 created REAL NOT NULL, performer TEXT, token TEXT NOT NULL UNIQUE);
CREATE TABLE members (observation TEXT PRIMARY KEY REFERENCES observations(id),
 person TEXT NOT NULL REFERENCES people(id));
CREATE INDEX members_person ON members(person);
CREATE INDEX people_scope ON people(scope,namespace,id);
CREATE TABLE candidates (id TEXT PRIMARY KEY, scan TEXT NOT NULL REFERENCES scans(id),
 policy TEXT NOT NULL, person TEXT, status TEXT NOT NULL, payload TEXT NOT NULL);
CREATE INDEX candidates_scan_policy ON candidates(scan,policy,person,status);
CREATE INDEX candidates_person ON candidates(person);
CREATE TABLE publications (id TEXT PRIMARY KEY, scope TEXT NOT NULL, scene TEXT NOT NULL,
 person TEXT NOT NULL, kind TEXT NOT NULL, target TEXT, payload TEXT NOT NULL,
 precondition TEXT NOT NULL, status TEXT NOT NULL, error TEXT);
CREATE INDEX publications_scope ON publications(scope,scene,status);
CREATE TABLE portraits (id TEXT PRIMARY KEY, scope TEXT NOT NULL, person TEXT NOT NULL,
 scene TEXT NOT NULL, metadata TEXT NOT NULL, image BLOB, digest TEXT, status TEXT NOT NULL);
CREATE TABLE progress (run TEXT NOT NULL REFERENCES runs(id), phase TEXT NOT NULL,
 data TEXT NOT NULL, PRIMARY KEY(run,phase));
'''
TABLES = ('metadata', 'runs', 'models', 'scans', 'observations', 'people', 'members',
          'candidates', 'publications', 'portraits', 'progress')
SCHEMA_V1, TABLES_V1 = SCHEMA, TABLES
MERGE_SCHEMA = '''
CREATE TABLE identity_merges (source TEXT PRIMARY KEY REFERENCES people(id),
 target TEXT NOT NULL REFERENCES people(id), created REAL NOT NULL,
 evidence TEXT NOT NULL, status TEXT NOT NULL, CHECK(source<>target),
 CHECK(status IN ('pending','confirmed','observed','local')));
CREATE INDEX identity_merges_target ON identity_merges(target);
'''
SCHEMA += MERGE_SCHEMA
TABLES += ('identity_merges',)
SCHEMA_V2, TABLES_V2 = SCHEMA, TABLES
SUPPORT_SCHEMA = '''
CREATE TABLE merge_support (
 source TEXT NOT NULL REFERENCES people(id),
 target TEXT NOT NULL REFERENCES people(id),
 observation TEXT NOT NULL REFERENCES observations(id),
 policy TEXT NOT NULL,
 PRIMARY KEY(source,target,observation,policy),
 CHECK(source<>target));
CREATE INDEX merge_support_policy_pair ON merge_support(policy,source,target);
'''
SCHEMA += SUPPORT_SCHEMA
TABLES += ('merge_support',)
SCHEMA_V3, TABLES_V3 = SCHEMA, TABLES
REBUILD_SCHEMA = '''
CREATE TABLE identity_origins (
 sample_key TEXT PRIMARY KEY,
 person TEXT NOT NULL REFERENCES people(id),
 observation TEXT NOT NULL REFERENCES observations(id));
CREATE INDEX identity_origins_person ON identity_origins(person);
'''
SCHEMA += REBUILD_SCHEMA
TABLES += ('identity_origins',)

SCHEMA_V4, TABLES_V4 = SCHEMA, TABLES
from .dependency_schema import SCHEMA as DEPENDENCY_SCHEMA
SCHEMA += DEPENDENCY_SCHEMA
TABLES += ('evidence_versions','evidence_fingerprints')
SCHEMA_V5, TABLES_V5 = SCHEMA, TABLES
from .person_signal import LEGACY_SCHEMA as PERSON_SCHEMA
SCHEMA += PERSON_SCHEMA
TABLES += ('person_evidence',)

SCHEMA_V6, TABLES_V6 = SCHEMA, TABLES
from .pixel_storage import SCHEMA as PIXEL_SCHEMA
from .dependency_schema import EXTRA_SCHEMA
SCHEMA += PIXEL_SCHEMA + EXTRA_SCHEMA
TABLES += ('evidence_thumbnails',)
SCHEMA_V7, TABLES_V7 = SCHEMA, TABLES
from .dependency_schema import RAW_SCHEMA
SCHEMA += RAW_SCHEMA
SCHEMA_V8, TABLES_V8 = SCHEMA, TABLES
from .body_observations import SCHEMA as BODY_SCHEMA
from .dependency_schema import BODY_TRIGGER_SCHEMA
BODY_SCHEMA += BODY_TRIGGER_SCHEMA
SCHEMA += BODY_SCHEMA
TABLES += ('body_observations','body_cues')
SCHEMA_V9, TABLES_V9 = SCHEMA, TABLES
from .body_identity_schema import SCHEMA as BODY_IDENTITY_SCHEMA
from .dependency_schema import BODY_MEMBER_SCHEMA
BODY_IDENTITY_SCHEMA += BODY_MEMBER_SCHEMA
SCHEMA += BODY_IDENTITY_SCHEMA
TABLES += ('body_members','body_origins')
SCHEMA_V10,TABLES_V10=SCHEMA,TABLES
from .retention_index import SCHEMA as RETENTION_SCHEMA,TABLES as RETENTION_TABLES
SCHEMA+=RETENTION_SCHEMA
TABLES+=RETENTION_TABLES
SCHEMA_V11,TABLES_V11=SCHEMA,TABLES
from .person_signal import SCHEMA as SHARED_PERSON_SCHEMA
from .shared_person_evidence import SCHEMA as SHARED_SCHEMA
from .dependency_schema import PIXEL_SCHEMA as PIXEL_CLOCK_SCHEMA
from .pixel_catalogue import SCHEMA as PIXEL_INDEX_SCHEMA,TABLES as PIXEL_INDEX_TABLES
SCHEMA=SCHEMA.replace(PERSON_SCHEMA,SHARED_PERSON_SCHEMA)+SHARED_SCHEMA+PIXEL_CLOCK_SCHEMA+PIXEL_INDEX_SCHEMA
TABLES+=PIXEL_INDEX_TABLES
SCHEMA_V12,TABLES_V12=SCHEMA,TABLES
from .local_dependencies import LEGACY_SCHEMA as LOCAL_SCHEMA
SCHEMA+=LOCAL_SCHEMA
SCHEMA_V13,TABLES_V13=SCHEMA,TABLES
from .cold_payloads import SCHEMA as COLD_SCHEMA
from .decision_contexts import SCHEMA as CONTEXT_SCHEMA
SCHEMA+=COLD_SCHEMA+CONTEXT_SCHEMA
TABLES+=('crop_payloads','decision_contexts')
SCHEMA_V14,TABLES_V14=SCHEMA,TABLES
from .scene_owner_index import SCHEMA as OWNER_SCHEMA,TABLES as OWNER_TABLES
from .local_dependencies import SCHEMA as INDEXED_LOCAL_SCHEMA,LEGACY_TRIGGERS
SCHEMA=SCHEMA.replace(LOCAL_SCHEMA,'')+OWNER_SCHEMA+INDEXED_LOCAL_SCHEMA
TABLES+=OWNER_TABLES
SCHEMA_V15,TABLES_V15=SCHEMA,TABLES
from .rear_scene_changes import SCHEMA as REAR_SCHEMA, TABLES as REAR_TABLES
SCHEMA+=REAR_SCHEMA
TABLES+=REAR_TABLES
SCHEMA_V16,TABLES_V16=SCHEMA,TABLES
from .alias_scene_index import SCHEMA as ALIAS_SCHEMA,TABLES as ALIAS_TABLES
SCHEMA+=ALIAS_SCHEMA
TABLES+=ALIAS_TABLES
SCHEMA_V17, TABLES_V17 = SCHEMA, TABLES
from .retained_body_masks import SCHEMA as BODY_MASK_SCHEMA
SCHEMA += BODY_MASK_SCHEMA
TABLES += ('body_quality_masks',)
SCHEMA_V18, TABLES_V18 = SCHEMA, TABLES
from .paired_vtt import SCHEMA as PAIRED_INPUT_SCHEMA
SCHEMA += PAIRED_INPUT_SCHEMA
TABLES += ('body_input_pairs',)


SCHEMA_V19, TABLES_V19 = SCHEMA, TABLES
from .body_input_dependencies import TRIGGERS as INPUT_TRIGGERS
SCHEMA += ';\n'.join(INPUT_TRIGGERS.values()) + ';\n'


_HISTORICAL_SCHEMAS = {
    1: (SCHEMA_V1, TABLES_V1),
    2: (SCHEMA_V2, TABLES_V2),
    3: (SCHEMA_V3, TABLES_V3),
    4: (SCHEMA_V4, TABLES_V4),
    5: (SCHEMA_V5, TABLES_V5),
    6: (SCHEMA_V6, TABLES_V6),
    7: (SCHEMA_V7, TABLES_V7),
    8: (SCHEMA_V8, TABLES_V8),
    9: (SCHEMA_V9, TABLES_V9),
    10: (SCHEMA_V10, TABLES_V10),
    11: (SCHEMA_V11, TABLES_V11),
    12: (SCHEMA_V12, TABLES_V12),
    13: (SCHEMA_V13, TABLES_V13),
    14: (SCHEMA_V14, TABLES_V14),
    15: (SCHEMA_V15, TABLES_V15),
    16: (SCHEMA_V16, TABLES_V16),
    17: (SCHEMA_V17, TABLES_V17),
    18: (SCHEMA_V18, TABLES_V18),
    19: (SCHEMA_V19, TABLES_V19),
}


def schema_for_version(version):
    if version == SCHEMA_VERSION:
        return SCHEMA, TABLES
    try:
        return _HISTORICAL_SCHEMAS[version]
    except KeyError:
        raise ValueError(f'Unsupported facial recognition schema version {version}.') from None


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _reject_executable_schema(connection):
    from .dependency_schema import validate_triggers
    validate_triggers(connection)


def _checks(connection, table):
    """Compare CHECK expressions as SQL tokens, including nested parentheses.

    Never execute schema SQL read from the database. Comments, spacing and
    identifier quoting may vary; string literals retain their exact meaning.
    """
    sql = connection.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()[0]
    tokens = []
    for token in re.findall(r"--[^\n]*|/\*[\s\S]*?\*/|'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|"
                            r"`(?:``|[^`])*`|\[[^\]]*\]|[A-Za-z_][A-Za-z_0-9]*|<>|!=|<=|>=|==|[^\s]", sql):
        if token.startswith(('--', '/*')):
            continue
        if token.startswith(('"', '`', '[')):
            quote = token[0]
            token = token[1:-1].replace(quote * 2, quote)
        tokens.append(token if token.startswith("'") else token.casefold())
    checks = []
    for index, token in enumerate(tokens[:-1]):
        if token != 'check' or tokens[index + 1] != '(':
            continue
        depth = 0
        for end in range(index + 1, len(tokens)):
            depth += (tokens[end] == '(') - (tokens[end] == ')')
            if depth == 0:
                checks.append(tuple(tokens[index + 2:end]))
                break
    return tuple(sorted(checks))


def _columns(connection, table):
    return tuple(tuple(row[1:]) for row in connection.execute(f'PRAGMA table_info({table})'))


def _foreign_keys(connection, table):
    return frozenset(tuple(row[2:]) for row in connection.execute(f'PRAGMA foreign_key_list({table})'))


def _unique_keys(connection, table):
    return frozenset(
        tuple((row[2], row[4]) for row in connection.execute(
            'SELECT * FROM pragma_index_xinfo(?) WHERE key=1 ORDER BY seqno', (index[1],)))
        for index in connection.execute(f'PRAGMA index_list({table})')
        if index[2] and not index[4]
    )


@lru_cache(maxsize=16)
def _reference_tables(schema, tables):
    """Only repository-owned DDL enters this cache. File contents are always read live."""
    with closing(sqlite3.connect(':memory:')) as reference:
        reference.executescript(schema)
        return tuple((table, _columns(reference, table), _foreign_keys(reference, table),
                      _unique_keys(reference, table), _checks(reference, table))
                     for table in tables)


def validate_tables(db, schema, tables, actual_tables):
    """Check schema shape without visiting unrelated evidence rows."""
    if actual_tables != set(tables):
        raise ValueError('Unsupported or incomplete facial recognition schema; restore a consistent backup.')
    for table, columns, foreign_keys, unique_keys, checks in _reference_tables(schema, tuple(tables)):
        if _columns(db, table) != columns:
            raise ValueError(f'Invalid facial recognition schema shape: {table}.')
        if _foreign_keys(db, table) != foreign_keys:
            raise ValueError(f'Invalid facial recognition foreign-key constraints: {table}.')
        if (unique_keys != _unique_keys(db, table)
                or any(item[2] and item[4] for item in db.execute(f'PRAGMA index_list({table})'))):
            raise ValueError(f'Invalid facial recognition unique constraints: {table}.')
        if _checks(db, table) != checks:
            raise ValueError(f'Invalid facial recognition CHECK constraints: {table}.')


def read_installation(connection):
    row = connection.execute("SELECT value FROM metadata WHERE key='installation'").fetchone()
    if row is None:
        raise ValueError('Recognition installation identity is missing.')
    try:
        return str(uuid.UUID(row[0]))
    except (ValueError, TypeError, AttributeError) as error:
        raise ValueError('Recognition installation identity is invalid.') from error


def _validate_source(check):
    _reject_executable_schema(check)
    application = check.execute('PRAGMA application_id').fetchone()[0]
    version = check.execute('PRAGMA user_version').fetchone()[0]
    tables = check.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    if (tables and application != APPLICATION_ID or
            not tables and (application != 0 or version != 0)):
        raise ValueError('Not a facial recognition database; tag/history/foreign SQLite is refused.')


def _needs_checkpoint_rollback(path):
    try:
        with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as check:
            _validate_source(check)
    except sqlite3.OperationalError as error:
        if getattr(error, 'sqlite_errorcode', None) != sqlite3.SQLITE_READONLY_ROLLBACK:
            raise
        # A read-only connection cannot query PRAGMA application_id before
        # rollback. Check only SQLite's fixed header without touching a journal
        # that could belong to an unrelated database.
        with path.open('rb') as stream:
            header = stream.read(72)
        if (header[:16] != b'SQLite format 3\0' or header[68:72] != APPLICATION_ID.to_bytes(4, 'big')
                or not 1 <= int.from_bytes(header[60:64], 'big') <= SCHEMA_VERSION):
            raise
        return True
    return False


class FaceDatabase(AbstractContextManager):
    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        self.connection = self.lock = None
        self._sqlite_connection = None
        self._owner_thread = threading.get_ident()
        recovery = False
        try:
            if self.path.exists():
                if self.path.stat().st_nlink > 1:
                    raise ValueError('Recognition SQLite must not be a hard-linked file.')
                recovery = _needs_checkpoint_rollback(self.path)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            from stash_ai.storage.writer_lock import acquire_writer_lock
            try:
                self.lock = acquire_writer_lock(self.path)
            except RuntimeError as error:
                raise RuntimeError('Another recognition writer owns this SQLite database.') from error
            if recovery:
                # The first read by an exclusive writer lets SQLite roll back
                # its own hot journal before we re-check the committed schema.
                with closing(sqlite3.connect(self.path.as_uri() + '?mode=rw', uri=True)) as check:
                    _validate_source(check)
            from .dependency_schema import AuditedConnection
            self.connection = sqlite3.connect(self.path, timeout=30, factory=AuditedConnection)
            self._sqlite_connection = self.connection
            self.connection.row_factory = sqlite3.Row
            self.connection.execute('PRAGMA foreign_keys=ON')
            self.connection.execute('PRAGMA cache_size=-32768')
            self._initialize()
            # Validate ownership identity before orphan recovery changes history.
            self.installation
            from .reference_roles import index
            index(self.connection)
            # Exclusive file ownership proves that every prior writer ended.
            # Runs created later by this owner are never classified as orphans.
            with self.connection:
                self.connection.execute("UPDATE runs SET status='interrupted',finished=COALESCE(finished,?) "
                                        "WHERE status='running'", (time.time(),))
        except BaseException:
            cleanup([('close failed recognition database', self.close)])
            raise

    def _initialize(self):
        db = self.connection
        _reject_executable_schema(db)
        version = db.execute('PRAGMA user_version').fetchone()[0]
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not tables:
            try:
                db.executescript('BEGIN IMMEDIATE;\n' + SCHEMA)
                db.execute('INSERT INTO metadata VALUES (?,?)', ('installation', str(uuid.uuid4())))
                db.execute(f'PRAGMA application_id={APPLICATION_ID}')
                db.execute(f'PRAGMA user_version={SCHEMA_VERSION}')
                db.commit()
            except BaseException:
                cleanup([('roll back recognition schema', db.rollback)])
                raise
        elif version in _HISTORICAL_SCHEMAS and db.execute('PRAGMA application_id').fetchone()[0] == APPLICATION_ID:
            self._validate(*schema_for_version(version), tables)
            self.installation
            try:
                db.executescript('BEGIN IMMEDIATE;\n' + (MERGE_SCHEMA if version == 1 else '')
                                 + (SUPPORT_SCHEMA if version <= 2 else '') + (REBUILD_SCHEMA if version<=3 else '')
                                 + (DEPENDENCY_SCHEMA if version<=4 else '') + (PERSON_SCHEMA if version<=5 else '')
                                 + (PIXEL_SCHEMA + EXTRA_SCHEMA if version<=6 else '')
                                 + (RAW_SCHEMA if version<=7 else '') + (BODY_SCHEMA if version<=8 else '') + (BODY_IDENTITY_SCHEMA if version<=9 else '') + (RETENTION_SCHEMA if version<=10 else ''))
                if version<=11:
                    from .shared_person_evidence import migrate
                    migrate(db,SHARED_PERSON_SCHEMA)
                    from .dependency_schema import PIXEL_TRIGGERS
                    db.execute("CREATE INDEX observations_thumbnail ON observations(CASE WHEN json_valid(quality) THEN json_extract(quality,'$.evidence_thumbnail_id') END)")
                    for sql in PIXEL_TRIGGERS.values():db.execute(sql)
                    for sql in PIXEL_INDEX_SCHEMA.split(';'):
                        if sql.strip():db.execute(sql)
                from .local_dependencies import LEGACY_TRIGGERS as local_triggers
                if version<=12:
                    for sql in local_triggers.values():db.execute(sql)
                for sql in ((COLD_SCHEMA+CONTEXT_SCHEMA) if version<=13 else '').split(';'):
                    if sql.strip():db.execute(sql)
                from .scene_owner_index import TABLE_SCHEMA,TRIGGERS as owner_triggers,populate
                from .local_dependencies import TRIGGERS as new_local
                if version<=14:
                    for sql in TABLE_SCHEMA.split(';'):
                        if sql.strip():db.execute(sql)
                    populate(db)
                    for name in new_local:db.execute('DROP TRIGGER IF EXISTS '+name)
                    for sql in (*owner_triggers.values(),*new_local.values()):db.execute(sql)
                from .rear_scene_changes import table_statements, TRIGGERS as rear_triggers
                if version<=15:
                    for sql in (*table_statements,*rear_triggers.values()):db.execute(sql)
                from . import alias_scene_index
                if version <= 16:
                    for sql in (*alias_scene_index.STATEMENTS,*alias_scene_index.TRIGGERS.values()):
                        db.execute(sql)
                    alias_scene_index.populate(db)
                if version <= 17:
                    db.execute(BODY_MASK_SCHEMA)
                if version <= 18:
                    db.execute(PAIRED_INPUT_SCHEMA)
                for name, sql in INPUT_TRIGGERS.items():
                    # Historical fixtures may already have the validated
                    # address trigger after dropping the optional input tables.
                    db.execute('DROP TRIGGER IF EXISTS ' + name)
                    db.execute(sql)
                # Old auxiliary writes and moves could leave stale digests.
                # Expire the derived inputs once, preserving measured evidence.
                db.execute("UPDATE evidence_versions SET version=version+1 "
                           "WHERE kind IN ('global','raw-body','scan')")
                db.execute(f'PRAGMA user_version={SCHEMA_VERSION}')
                db.commit()
            except BaseException:
                cleanup([('roll back recognition schema', db.rollback)])
                raise
        elif db.execute('PRAGMA application_id').fetchone()[0] != APPLICATION_ID or version != SCHEMA_VERSION:
            raise ValueError('Unsupported or incomplete facial recognition schema; restore a consistent backup.')
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        self._validate(SCHEMA, TABLES, tables)
        from .dependency_schema import validate_triggers
        validate_triggers(db,required=True)
        from .dependency_schema import upgrade_artifact_triggers
        upgrade_artifact_triggers(db)
        self.installation
        # Additive access paths: old valid state needs no evidence migration.
        with db:
            from .body_identity_schema import ORIGIN_INDEX
            db.execute(ORIGIN_INDEX)
            db.execute('CREATE INDEX IF NOT EXISTS scans_latest ON scans(scope,namespace,scene)')
            db.execute('CREATE INDEX IF NOT EXISTS candidates_scan_policy ON candidates(scan,policy,person,status)')
            db.execute('CREATE INDEX IF NOT EXISTS candidates_person ON candidates(person)')
            from .decision_contexts import MERGE_KEY
            db.execute(f'CREATE INDEX IF NOT EXISTS candidates_merge_context ON candidates({MERGE_KEY}) '
                       f'WHERE {MERGE_KEY} IS NOT NULL')
            # Scoped model-link isolation resolves performer IDs for each selected
            # scene; avoid rescanning the entire identity catalog every time.
            db.execute('CREATE INDEX IF NOT EXISTS person_shared_embedding ON person_evidence(embedding) WHERE length(embedding)<256')
            db.execute('CREATE INDEX IF NOT EXISTS person_shared_crop ON person_evidence(crop) WHERE length(crop)<256')
            from .rear_gallery import index_proofs
            index_proofs(db)
            db.execute('CREATE INDEX IF NOT EXISTS people_scope_performer ON people(scope,performer)')
            db.execute('CREATE INDEX IF NOT EXISTS people_published_namespace ON people(scope,namespace) '
                       'WHERE performer IS NOT NULL')
            db.execute("CREATE INDEX IF NOT EXISTS portraits_observation ON portraits(scope,person,"
                       "json_extract(metadata,'$.observation')) WHERE json_valid(metadata)")

    def _validate(self, schema, tables, actual_tables):
        db = self.connection
        validate_tables(db, schema, tables, actual_tables)
        if db.execute('PRAGMA foreign_key_check').fetchone():
            raise ValueError('Facial recognition state has invalid foreign-key references.')

    @property
    def installation(self):
        return read_installation(self.connection)

    def start_run(self, scope, selection, configuration):
        identifier = str(uuid.uuid4())
        with self.connection:
            self.connection.execute('INSERT INTO runs(id,scope,selection,config,started,status) VALUES (?,?,?,?,?,?)',
                                    (identifier, scope, encoded(selection), encoded(configuration), time.time(), 'running'))
        return identifier

    def progress(self, run, phase, values):
        from .disk_budget import check
        check(throttled=True)
        # Scan checkpoints live in their own tables. Telemetry can be coalesced;
        # it must never commit a caller's tentative matching/evidence writes.
        pending=getattr(self,'_progress_pending',{})
        self._progress_pending=pending
        key=(run,phase);payload=encoded(values)
        if self.connection.in_transaction:
            pending.pop(key,None)
            self.connection.execute('INSERT OR REPLACE INTO progress VALUES (?,?,?)',(run,phase,payload))
            return
        pending[key]=payload
        now=time.monotonic()
        written=getattr(self,'_progress_written',{})
        if key not in written or now-written[key]>=.5:
            self._flush_progress()

    def _flush_progress(self):
        pending=getattr(self,'_progress_pending',{})
        if pending:
            with self.connection:
                self.connection.executemany('INSERT OR REPLACE INTO progress VALUES (?,?,?)',
                    ((run,phase,payload) for (run,phase),payload in pending.items()))
            written=getattr(self,'_progress_written',{})
            written.update((key,time.monotonic()) for key in pending)
            self._progress_written=written
            pending.clear()

    def finish_run(self, run, status, summary, error=None):
        self._flush_progress()
        with self.connection:
            self.connection.execute('UPDATE runs SET finished=?,status=?,summary=?,error=? WHERE id=?',
                                    (time.time(), status, encoded(summary), error, run))

    def backup(self, destination):
        destination = Path(destination)
        if self.connection.in_transaction:
            raise ValueError('Commit or roll back the active recognition transaction before backup.')
        # A crash can leave a staging file, never an empty/partial public backup.
        # link() publishes the completed inode exclusively, including on Windows.
        descriptor, staged = tempfile.mkstemp(prefix='.recognition-backup-', suffix='.tmp', dir=destination.parent)
        staged = Path(staged)
        try:
            os.close(descriptor)
            with closing(sqlite3.connect(staged), name='close recognition backup') as target:
                self.connection.backup(target)
            with staged.open('r+b') as saved:
                os.fsync(saved.fileno())
            os.link(staged, destination)
        finally:
            cleanup([('remove staged recognition backup', lambda: staged.unlink(missing_ok=True))])

    def close(self):
        if (self.connection is not None or self.lock is not None) and threading.get_ident() != self._owner_thread:
            raise sqlite3.ProgrammingError('Recognition SQLite must be closed by its owning thread.')
        def close_connection():
            if self.connection is None:
                return
            try:
                self.connection.close()
            except BaseException:
                # A failed close may still own a live SQLite handle. Release the
                # writer only after the underlying connection is confirmed shut.
                try:
                    self._sqlite_connection.in_transaction
                except sqlite3.ProgrammingError:
                    self.connection = self._sqlite_connection = None
                raise
            self.connection = self._sqlite_connection = None
        def release_writer():
            if self.connection is None:
                self._release_lock()
        cleanup([('close recognition SQLite connection', close_connection),
                 ('release recognition writer lock', release_writer)])

    def _release_lock(self):
        lock, self.lock = self.lock, None
        if lock is not None:
            lock.close()

    def __exit__(self, exc_type, exc, traceback):
        cleanup([('close recognition database', self.close)], primary=exc)
