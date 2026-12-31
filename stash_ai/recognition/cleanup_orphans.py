"""Preview and journal removal of local orphans and verified profiles of other installations."""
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


def _delete_profile(database, client, report, scope, performer, expected, config, proof):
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
        raise PendingRecognition('Recognition performer ownership changed; deletion withheld.')
    if previous and previous['status'] in ('pending', 'unknown'):
        raise PendingRecognition('Earlier recognition deletion outcome is unresolved. No blind retry.')

    payload = {'performer': performer, 'reason': 'absent_from_face_database'}
    precondition = {'ownership_tokens': sorted(expected)}
    if proof is not None:
        payload['reason'] = proof.reason
        precondition.update(proof.evidence())

    def delete():
        with before_dispatch():
            if proof is not None:
                from .cleanup_duplicates import recheck
                recheck(database, client, config, scope, proof)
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


def _plan(database, client, config, scope, counts, report, *, retired, orphans_only, keep_current):
    version = database.connection.execute('PRAGMA data_version').fetchone()[0]
    # A different STASH_URL can name the same server. An exact identity token
    # remains authoritative across scopes, unlike a server-local numeric ID.
    known_tokens, bound = {}, Counter()
    for row in database.connection.execute('SELECT scope,token,performer FROM people'):
        known_tokens[row['token']] = row['performer'] if row['scope'] == scope else None
        if row['scope'] == scope and row['performer']:
            bound[row['performer']] += 1
    installation = database.installation
    candidates, sources, occurrences = [], [], Counter()
    current_matches = set()
    if not orphans_only:
        counts['outside_current' if keep_current else 'duplicates'] = 0
    for row, original in _profiles(client, counts):
        occurrences.update(original)
        owners = {token.split(':')[1] for token in original}
        locally_known = row['id'] in bound or not original.isdisjoint(known_tokens)
        if owners == {installation}:
            if retired is not None:
                continue
            if keep_current:
                # The installation UUID alone protects historical and unbound profiles.
                counts['kept_current'] += 1
                if len(original) == 1 and bound[row['id']] == 1:
                    token = next(iter(original))
                    if known_tokens.get(token) == row['id']:
                        current_matches.add(token)
            elif locally_known:
                counts['protected'] += 1
            else:
                counts['orphans'] += 1
                candidates.append((row['id'], original, None))
            continue
        if retired is not None and retired not in owners:
            continue
        counts['retired_profiles' if retired else 'foreign_profiles'] += 1
        if orphans_only or len(original) != 1 or locally_known:
            counts['protected_foreign_or_mixed'] += 1
            if not orphans_only:
                counts['protected_mixed_or_bound'] += 1
            continue
        sources.append((row, next(iter(original))))
    if keep_current:
        counts['verified_current'] = sum(occurrences[token] == 1 for token in current_matches)
    if sources:
        from .cleanup_duplicates import plan
        candidates.extend(plan(database, client, config, scope, sources, occurrences, bound, counts, report,
                               keep_current=keep_current, version=version))
    return candidates


def _process(database, client, config, scope, candidates, blocked, apply, counts, report, key):
    with tracking(candidates, 'Process recognition cleanup', unit='performer') as tracked:
        for performer, original, proof in tracked:
            if not apply:
                if performer in blocked:
                    counts['blocked_deletions'] += 1
                    report.optional('recognition_cleanup_blocked', report.write,
                                    f'Performer {performer} is blocked by an unresolved deletion.')
                elif proof:
                    report.optional('recognition_cleanup_profile', report.write, proof.description())
                else:
                    report.optional('recognition_orphan', report.detail,
                                    'Orphan recognition performer candidate: ' + performer)
                continue
            try:
                result = _delete_profile(database, client, report, scope, performer, original, config, proof)
                counts['deleted' if result == 'deleted' else 'already_absent'] += 1
                if proof:
                    report.optional('recognition_cleanup_profile', report.write, proof.description(result))
            except Exception as error:
                counts['failed'] += 1
                report.optional('recognition_error', report.issue, 'recognition', 'cleanup',
                                performer, error, safe_error(error, key))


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
    orphans_only = bool(getattr(args, 'orphans_only', False))
    keep_current = bool(getattr(args, 'keep_current', False))
    allow_empty = bool(getattr(args, 'allow_empty_current', False))
    if sum((retired is not None, orphans_only, keep_current)) > 1:
        raise ValueError('Choose only one recognition cleanup selection.')
    if allow_empty and not (keep_current and apply):
        raise ValueError('--allow-empty-current requires --keep-current --apply.')
    if retired is not None:
        retired = str(UUID(str(retired)))
    # FaceDatabase can initialize a blank SQLite file. Never mint a new
    # installation on the fly and classify an entire server as foreign.
    expected_installation = None
    if keep_current and not no_history:
        with _inventory(path, True) as existing:
            expected_installation = existing.installation
    with _inventory(path, no_history) as database:
        if expected_installation and expected_installation != database.installation:
            raise ValueError('Recognition database changed before cleanup.')
        if retired == database.installation:
            raise ValueError('--duplicates-from must identify a retired installation, not the current database.')
        client = client_factory(url=url, api_key=key, timeout=config.data['execution']['timeout_seconds'])
        with closing(client, report=report, name='close recognition cleanup HTTP'), present(report, args.progress_style):
            client.report = report
            invocation = {'command': 'cleanup', 'apply': apply}
            if retired:
                invocation['duplicates_from'] = retired
            if orphans_only:
                invocation['orphans_only'] = True
            if keep_current:
                invocation.update(keep_current=True, allow_empty_current=allow_empty)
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

                with phase(report, 'Recognition cleanup inventory'):
                    candidates = _plan(database, client, config, scope, counts, report, retired=retired,
                                       orphans_only=orphans_only, keep_current=keep_current)
                    if keep_current and candidates and not counts['verified_current'] and not allow_empty:
                        warning = ('No current database binding was verified on this Stash. Check --faces-db '
                                   'and STASH_URL. To clear old results before publishing any replacements, '
                                   'use --keep-current --apply --allow-empty-current.')
                        if apply:
                            raise ValueError(warning)
                        report.optional('recognition_cleanup_warning', report.write, warning)
                    _process(database, client, config, scope, candidates, blocked, apply, counts, report, key)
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
