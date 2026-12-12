"""Verified, non-overwriting SQLite copies for both application databases."""
import argparse
from contextlib import closing
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import uuid


def validate(db, kind):
    application = db.execute('PRAGMA application_id').fetchone()[0]
    version = db.execute('PRAGMA user_version').fetchone()[0]
    if kind == 'recognition':
        from stash_ai.recognition.database import APPLICATION_ID, SCHEMA_VERSION, SCHEMA, TABLES, validate_tables
        from stash_ai.recognition.dependency_schema import validate_triggers
        if application != APPLICATION_ID or version != SCHEMA_VERSION:
            raise ValueError('Expected a current recognition database.')
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        validate_tables(db, SCHEMA, TABLES, tables)
        validate_triggers(db, required=True)
        installation = db.execute("SELECT value FROM metadata WHERE key='installation'").fetchone()
        if not installation:
            raise ValueError('Missing recognition installation identity.')
        uuid.UUID(str(installation[0]))
    elif kind == 'tagging':
        from stash_ai.storage.schema import APPLICATION_ID, LATEST_SCHEMA_VERSION, shape_issues
        if application != APPLICATION_ID or version != LATEST_SCHEMA_VERSION or shape_issues(db):
            raise ValueError('Expected a current tagging database.')
    else:
        raise ValueError('Unknown application database.')


def require_new(destination):
    for suffix in ('', '-wal', '-shm', '-journal'):
        if os.path.lexists(str(destination) + suffix):
            raise FileExistsError(f'Choose a new SQLite destination without sidecars: {destination}')


def copy_database(kind, source, destination):
    source = Path(source).expanduser().resolve(strict=True)
    destination = Path(destination).expanduser().absolute()
    if not source.is_file() or source.stat().st_nlink != 1:
        raise ValueError('Expected one regular SQLite source without hard links.')
    require_new(destination)
    # Pin a coherent read transaction including committed WAL pages. Never
    # open an existing destination as a writer or recover pending operations.
    with TemporaryDirectory(dir=destination.parent) as directory:
        stage = Path(directory) / 'snapshot.sqlite3'
        with closing(sqlite3.connect(source.as_uri() + '?mode=ro', uri=True)) as db:
            db.execute('PRAGMA query_only=ON')
            db.execute('BEGIN')
            validate(db, kind)
            with closing(sqlite3.connect(stage)) as output:
                db.backup(output, pages=512)
                if output.execute('PRAGMA journal_mode=DELETE').fetchone()[0] != 'delete':
                    raise RuntimeError('Could not create a standalone SQLite file.')
        with closing(sqlite3.connect(stage.as_uri() + '?mode=ro', uri=True)) as check:
            validate(check, kind)
            if list(check.execute('PRAGMA integrity_check')) != [('ok',)]:
                raise ValueError('SQLite integrity check failed.')
            if check.execute('PRAGMA foreign_key_check').fetchone():
                raise ValueError('SQLite foreign-key check failed.')
        if os.name == 'posix':
            stage.chmod(0o600)
        with stage.open('r+b') as stream:
            os.fsync(stream.fileno())
        require_new(destination)
        if os.name == 'nt':
            os.rename(stage, destination)  # Windows refuses existing targets.
        else:
            os.link(stage, destination)  # Atomic no-replace publication.
            stage.unlink()


def main(argv):
    parser = argparse.ArgumentParser(prog='stash_ai.py database', allow_abbrev=False,
        description='Create a validated standalone snapshot or restore it to a new path.')
    parser.add_argument('action', choices=('backup', 'restore'))
    parser.add_argument('kind', choices=('recognition', 'tagging'))
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args(argv)
    copy_database(args.kind, args.source, args.destination)
    print(f'{args.kind} {args.action} complete. Verified {args.destination}')
    return 0
