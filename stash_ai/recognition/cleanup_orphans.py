"""Explicit, fail-closed deletion of Stash recognition profiles absent from face SQLite."""
from collections import Counter
from contextlib import contextmanager
import os
import re
from pathlib import Path
from uuid import UUID

from stash_ai.runtime.cleanup import closing
from stash_ai.runtime.console import present, phase
from stash_ai.runtime.report import RunReport
from .database import FaceDatabase
from .diagnostics import message as safe_error
from .progress import tracking
from .publication import PendingRecognition, before_dispatch, operation_id, perform
from .run import instance_scope
from .stash import RecognitionStash, checked_id, owns

# Only exact lines issued by recognition count as app ownership. A note merely
# containing the substring is insufficient grounds to delete a performer.
_UUID = r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}'
TOKEN = re.compile(r'^stash-ai-recognition:' + _UUID + ':' + _UUID + r'$')


def tokens(performer):
    details = performer.get('details') or ''
    return frozenset(line for line in details.splitlines() if TOKEN.fullmatch(line))


def _delete_orphan(database, client, report, scope, performer, expected, config, duplicate):
    """Journal deletion intent first; observe uncertain outcomes without retrying."""
    person = 'orphan-performer:' + performer  # deterministic, never an SQLite identity
    identifier = operation_id(scope, '', person, 'delete')
    previous = database.connection.execute(
        'SELECT status,target FROM publications WHERE id=?', (identifier,)).fetchone()
    fresh = client.lookup_performer(performer)
    if fresh is None:
        if previous and previous['status'] in ('pending', 'unknown'):
            with database.connection:
                database.connection.execute(
                    "UPDATE publications SET status='observed',error=NULL WHERE id=?", (identifier,))
        return 'absent'
    checked_id(fresh, performer)
    if tokens(fresh) != expected or not all(owns(fresh, token) for token in expected):
        raise PendingRecognition('Orphan performer ownership changed; deletion withheld.')
    if previous and previous['status'] in ('pending', 'unknown'):
        raise PendingRecognition('Earlier orphan deletion outcome is unresolved; no blind retry.')

    payload = {'performer': performer, 'reason': 'absent_from_face_database'}
    precondition = {'ownership_tokens': sorted(expected)}
    if duplicate is not None:
        payload['reason'] = 'retired_installation_duplicate'
        precondition.update(duplicate.evidence())

    def delete():
        with before_dispatch():
            if duplicate is not None:
                from .cleanup_duplicates import recheck
                recheck(database, client, config, scope, duplicate)
            else:
                current = client.lookup_performer(performer)
                if current is None or tokens(checked_id(current, performer)) != expected:
                    raise PendingRecognition('Orphan ownership changed immediately before deletion.')
        if client.delete_person(performer) is not True:
            raise PendingRecognition('Stash performer deletion was not acknowledged.')
        if client.lookup_performer(performer) is not None:
            raise PendingRecognition('Stash performer deletion was not confirmed by a fresh read.')
    perform(database, client, report, scope=scope, scene='', person=person,
            kind='delete', target=performer,
            payload=payload, precondition=precondition, callback=delete)
    return 'deleted'


@contextmanager
def _inventory(path, no_history):
    if not no_history:
        with FaceDatabase(path) as database:
            yield database
        return
    from contextlib import closing as close_db
    from .fragmentation_report import _open_readonly
    with close_db(_open_readonly(path)) as connection:
        from .database import read_installation
        from types import SimpleNamespace
        yield SimpleNamespace(connection=connection, installation=read_installation(connection))


def _profiles(client, counts):
    # Finish the complete inventory before dispatch. Deletion shifts offset pages.
    with tracking(client.recognition_performers(), 'Inspect Stash recognition performers',
                  unit='performer') as tracked:
        for row in tracked:
            counts['scanned'] += 1
            original = tokens(checked_id(row))
            if not original:
                counts['ignored'] += 1
                continue
            yield row, original


def _orphans(database, scope, profiles, counts, report):
    # A different STASH_URL can name the same server. An exact identity token
    # remains authoritative across scopes, unlike a server-local numeric ID.
    known_tokens, bound_ids = set(), set()
    for row in database.connection.execute('SELECT scope,token,performer FROM people'):
        known_tokens.add(row['token'])
        if row['scope'] == scope and row['performer']:
            bound_ids.add(row['performer'])
    installation = database.installation
    candidates, foreign = [], set()
    for row, original in profiles:
        owners = {token.split(':')[1] for token in original}
        if owners != {installation}:
            counts['protected_foreign_or_mixed'] += 1
            for owner in owners - {installation}:
                counts['protected_installation_' + owner] += 1
                foreign.add(owner)
        elif row['id'] in bound_ids or original & known_tokens:
            counts['protected'] += 1
        else:
            counts['orphans'] += 1
            candidates.append((row['id'], original, None))
    for owner in sorted(foreign):
        report.optional('recognition_cleanup_hint', report.write,
                        f'Protected installation {owner}. If retired, preview duplicates using the same '
                        f'database with --duplicates-from {owner} --no-history')
    return candidates


def execute(args, config, *, services=None):
    """Remote deletion requires apply. Plain preview records a local run."""
    path = Path(config.database)
    if not path.is_file():
        raise FileNotFoundError(
            'Recognition cleanup requires an existing face database; refusing an empty/new database.')
    from tqdm import tqdm
    apply = bool(getattr(args, 'apply', False))
    url, key = os.getenv('STASH_URL', 'http://localhost:9999'), os.getenv('STASH_API_KEY', '')
    scope = instance_scope(url)
    client_factory = getattr(services, 'client', RecognitionStash)
    report = RunReport(args.progress_style == 'verbose', tqdm.write)
    counts = Counter()
    no_history = bool(getattr(args, 'no_history', False))
    if no_history and apply:
        raise ValueError('--no-history is only available for cleanup preview.')
    retired = getattr(args, 'duplicates_from', None)
    if retired is not None:
        retired = str(UUID(str(retired)))
    with _inventory(path, no_history) as database:
        if retired == database.installation:
            raise ValueError('--duplicates-from must identify a retired installation, not the current database.')
        client = client_factory(url=url, api_key=key, timeout=config.data['execution']['timeout_seconds'])
        with closing(client, report=report, name='close recognition cleanup HTTP'), present(report, args.progress_style):
            client.report = report
            invocation = {'command': 'cleanup', 'apply': apply}
            if retired:
                invocation['duplicates_from'] = retired
            run = None if no_history else database.start_run(scope, [], {
                **config.snapshot(), 'invocation': invocation})
            outcome, failure = 'success', None
            try:
                report.optional('recognition_cleanup_database', report.write,
                                f'Recognition database {path} (installation {database.installation})')
                # Resolve previous uncertain deletions by observation, never dispatch
                # a second DELETE while the profile is still present.
                unresolved = database.connection.execute(
                    "SELECT id,target FROM publications WHERE scope=? AND kind='delete' "
                    "AND status IN ('pending','unknown')", (scope,)).fetchall()
                blocked = {previous['target'] for previous in unresolved}
                if no_history:
                    counts['pending_deletions_not_reconciled'] = len(unresolved)
                for previous in (() if no_history else unresolved):
                    if client.lookup_performer(previous['target']) is None:
                        with database.connection:
                            database.connection.execute(
                                "UPDATE publications SET status='observed',error=NULL WHERE id=?",
                                (previous['id'],))
                        counts['deletions_observed'] += 1

                with phase(report, 'Recognition duplicate inventory' if retired else 'Recognition orphan inventory'):
                    profiles = _profiles(client, counts)
                    if retired:
                        from .cleanup_duplicates import plan
                        candidates = plan(database, client, config, scope, retired, profiles, counts, report)
                    else:
                        candidates = _orphans(database, scope, profiles, counts, report)
                    with tracking(candidates, 'Process recognition cleanup', unit='performer') as tracked:
                        for performer, original, duplicate in tracked:
                            if not apply and performer in blocked:
                                counts['blocked_deletions'] += 1
                                report.optional('recognition_cleanup_blocked', report.write,
                                    f'Performer {performer} is blocked by an unresolved deletion.')
                                continue
                            if not apply:
                                if duplicate:
                                    report.optional('recognition_duplicate', report.write,
                                        f'Exact duplicate: would delete {performer}, keep {duplicate.keeper.performer} '
                                        f'({len(duplicate.scenes)} scenes, identical portrait)')
                                else:
                                    report.optional('recognition_orphan', report.detail,
                                                    'Orphan recognition performer candidate: ' + performer)
                                continue
                            try:
                                result = _delete_orphan(database, client, report, scope, performer, original,
                                                        config, duplicate)
                                counts['deleted' if result == 'deleted' else 'already_absent'] += 1
                                if duplicate:
                                    report.optional('recognition_duplicate', report.write,
                                        f'Exact duplicate: {performer} {result}, kept {duplicate.keeper.performer}')
                            except KeyboardInterrupt:
                                raise
                            except Exception as error:
                                counts['failed'] += 1
                                report.optional('recognition_error', report.issue, 'recognition', 'cleanup',
                                                performer, error, safe_error(error, key))
                if counts['failed']:
                    outcome = 'partial'
                if not no_history:
                    database.progress(run, 'cleanup', dict(counts))
                report.console.finish_rendering()
                report.optional('recognition_cleanup_summary', report.write,
                    'Recognition cleanup ' + ('apply' if apply else 'dry-run (no local writes)' if no_history else 'dry-run (local history recorded)') + ': ' +
                    ' '.join(f'{name}={value}' for name, value in sorted(counts.items())))
                return 0 if outcome == 'success' else 1
            except BaseException as error:
                outcome = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
                failure = safe_error(error, key)[:1000]
                raise
            finally:
                if not no_history:
                    database.finish_run(run, outcome, {'counts': dict(counts)}, failure)
