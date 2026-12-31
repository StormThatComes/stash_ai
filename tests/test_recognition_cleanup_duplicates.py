"""Reproduce an identical portrait and cast published from two independent databases."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from shutil import copyfile
from types import SimpleNamespace
import uuid

import pytest

from stash_ai.recognition.cli import main, parser
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.stash import PROFILE_ATTRIBUTES, RecognitionStash
from tests.test_recognition_model_cleanup import inventory
from tests.test_recognition_vtt_portraits import setup, run


@pytest.fixture(scope='module')
def two_databases(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        base = tmp_path_factory.mktemp('split-installations')
        old, client, services, _ = setup(base, patch)
        assert run(old, services, '1', '2') == 0
        active = replace(old, database=base / 'active.sqlite3')
        assert run(active, services, '1', '2') == 0
        source, keeper = client.links['2']
        assert client.links['1'] == ['77', source, keeper]
        a, b = [client.profiles[p]['details'].split(':') for p in (source, keeper)]
        assert a[1] != b[1] and a[2] != b[2]
        assert client.images[source] == client.images[keeper] != b''
        return active.database, (client.profiles, client.links, client.images)


@pytest.fixture
def pair(tmp_path, monkeypatch, two_databases):
    config, client, services, _ = setup(tmp_path, monkeypatch)
    db, state = two_databases
    copyfile(db, config.database)
    client.profiles, client.links, client.images = deepcopy(state)
    inventory(client)
    source, keeper = client.links['2']
    retired, installation = (client.profiles[p]['details'].split(':')[1] for p in (source, keeper))
    extra = {key: None for key in PROFILE_ATTRIBUTES}
    extra.update(alias_list=[], tags=[], urls=[], stash_ids=[], custom_fields={},
                 ignore_auto_tag=False, favorite=False, image_count=0, gallery_count=0)

    def profile(p):
        scenes = [dict(id=s) for s, people in client.links.items() if p in people]
        if p == source:
            scenes.reverse()
        return dict(client.profiles[p], updated_at='now', scene_count=len(scenes), scenes=scenes)

    def gql(query, variables):
        assert 'gallery_count' in query and 'stash_ids { stash_id }' in query
        if 'query StashAIRecognitionCleanupProfile' in query:
            assert query.count('scene_count scenes { id }') == 1
            assert set(variables) == {'source'}
            return dict(source=dict(profile(variables['source']), **extra))
        assert 'query StashAIRecognitionCleanupPair' in query
        assert query.count('scene_count scenes { id }') == 2
        assert variables['keeper'] == keeper
        return dict(source=dict(profile(variables['source']), **extra), keeper=profile(keeper))

    client.gql = gql
    client.cleanup_profile = lambda a: RecognitionStash.cleanup_profile(client, a)
    client.cleanup_pair = lambda a, b: RecognitionStash.cleanup_pair(client, a, b)

    def command(*options, selected=retired):
        args = ['cleanup', '--face-config', str(config.source_path), '--progress-style', 'off', *options]
        if selected is not None:
            args.extend(['--duplicates-from', selected])
        return main(args, services=services)
    return SimpleNamespace(db=config.database, client=client, command=command, extra=extra,
                           source=source, keeper=keeper, retired=retired, installation=installation)


def copy_source(pair, performer, owner):
    client = pair.client
    old = client.profiles[pair.source]
    client.profiles[performer] = dict(old, id=performer, details=old['details'].replace(pair.retired, owner),
        image_path=old['image_path'].replace('/' + pair.source + '/', '/' + performer + '/'))
    client.images[performer] = client.images[pair.source]
    for people in client.links.values():
        if pair.source in people:
            people.append(performer)


def test_default_checks_all_installations_and_orphans_in_one_inventory(pair, capsys):
    p, c = pair, pair.client
    copy_source(p, '501', p.installation)
    copy_source(p, '502', str(uuid.uuid4()))
    copy_source(p, '503', str(uuid.uuid4()))
    c.images['503'] += b'other'
    copy_source(p, '504', str(uuid.uuid4()))
    c.links['2'].remove('504')
    reads = []
    original = c.recognition_performers
    def inventory_once():
        reads.append(True)
        return original()
    c.recognition_performers = inventory_once
    before = p.db.read_bytes()
    assert p.command('--no-history', selected=None) == 0
    preview = capsys.readouterr().out
    assert 'duplicates=2' in preview and 'orphans=1' in preview
    assert f'would delete 502, keep {p.keeper}' in preview
    assert not c.writes and p.db.read_bytes() == before and len(reads) == 1
    assert p.command('--apply', selected=None) == p.command('--apply', selected=None) == 0
    assert len(reads) == 3 and sorted(c.writes) == [('delete', x) for x in (p.source, '501', '502')]
    assert set(c.profiles) == {'77', p.keeper, '503', '504'}
    assert c.links == {'1': ['77', p.keeper, '503', '504'], '2': [p.keeper, '503']}


def test_orphans_only_does_not_read_foreign_portraits(pair):
    copy_source(pair, '501', pair.installation)
    assert pair.command('--orphans-only', '--apply', selected=None) == 0
    assert pair.client.writes == [('delete', '501')] and not pair.client.media_calls


def test_preview_then_delete_only_exact_retired_copy(pair, capsys):
    p, c = pair, pair.client
    assert p.command('--orphans-only', '--apply', selected=None) == 0 and not c.writes
    capsys.readouterr()
    # A local orphan and another installation are outside this explicit mode.
    for performer, owner in [('700', p.installation), ('701', str(uuid.uuid4()))]:
        c.profiles[performer] = dict(c.profiles[p.source], id=performer,
            details=c.profiles[p.source]['details'].replace(p.retired, owner))
    c.profiles[p.keeper]['name'] = 'Keep a manual name'
    before = p.db.read_bytes()
    assert p.command('--no-history') == 0 and not c.writes
    assert f'would delete {p.source}, keep {p.keeper}' in capsys.readouterr().out
    assert p.db.read_bytes() == before
    assert p.command('--apply') == p.command('--apply') == 0
    assert c.writes == [('delete', p.source)]
    assert set(c.profiles) == {'77', p.keeper, '700', '701'}
    assert c.links == {'1': ['77', p.keeper], '2': [p.keeper]}
    assert c.profiles[p.keeper]['name'] == 'Keep a manual name'
    with FaceDatabase(p.db) as state:
        row, = state.connection.execute("SELECT * FROM publications WHERE kind='delete'")
        assert row['status'] == 'confirmed' and row['target'] == p.source
        assert json.loads(row['payload'])['reason'] == 'retired_installation_duplicate'
        proof = json.loads(row['precondition'])
        assert proof['keeper'] == p.keeper and proof['scenes'] == ['1', '2']
        assert proof['portrait_sha256'] == hashlib.sha256(c.images[p.keeper]).hexdigest()
        assert state.connection.execute('SELECT performer FROM people').fetchone()[0] == p.keeper


@pytest.mark.parametrize('change', [
    'other_source_bytes', 'other_keeper_bytes', 'missing', 'placeholder', 'same_url',
    'different_scene_same_count', 'empty_scenes', 'mixed', 'notes', 'renamed', 'ambiguous_source',
    'ambiguous_keeper', 'foreign_keeper', 'manual_link', 'unknown_image', 'bound_source',
    'favorite', 'tags', 'gallery_count', 'image_count', 'custom_fields', 'rating100', 'alias_list',
])
def test_unproven_or_edited_duplicates_are_protected(pair, change):
    p, c = pair, pair.client
    old, live = c.profiles[p.source], c.profiles[p.keeper]
    if change == 'other_source_bytes':
        c.images[p.source] += b'changed'
    elif change == 'other_keeper_bytes':
        c.images[p.keeper] += b'changed'
    elif change == 'missing':
        old['image_path'] = ''
    elif change == 'placeholder':
        old['image_path'] += '&default=true'
    elif change == 'same_url':
        old['image_path'] = live['image_path']
    elif change == 'different_scene_same_count':
        c.links['1'].remove(p.source)
        c.links['3'] = [p.source]
    elif change == 'empty_scenes':
        c.links.clear()
    elif change in ('mixed', 'notes'):
        old['details'] += '\n' + (live['details'] if change == 'mixed' else 'My notes')
    elif change == 'renamed':
        old['name'] = 'Edited'
    elif change in ('ambiguous_source', 'ambiguous_keeper'):
        c.profiles['998'] = dict(old if change == 'ambiguous_source' else live, id='998')
    elif change == 'foreign_keeper':
        live['details'] = live['details'].replace(p.installation, str(uuid.uuid4()))
    elif change in ('manual_link', 'unknown_image', 'bound_source'):
        with FaceDatabase(p.db) as state, state.connection as db:
            if change == 'manual_link':
                db.execute("UPDATE publications SET payload=json_set(payload,'$.managed',json('false')) WHERE kind='link'")
            elif change == 'unknown_image':
                db.execute("UPDATE publications SET status='unknown' WHERE kind='image'")
            else:
                token = f'stash-ai-recognition:{p.installation}:{uuid.uuid4()}'
                db.execute("INSERT INTO people SELECT ?,scope,namespace,0,?,? FROM people LIMIT 1",
                           (token.split(':')[-1], p.source, token))
    else:
        p.extra[change] = {'favorite': True, 'tags': [{'id': '4'}], 'gallery_count': 1, 'image_count': 1,
                           'custom_fields': {'a': 'b'}, 'rating100': 90, 'alias_list': ['edited']}[change]
    assert p.command('--apply') == p.command('--apply', selected=None) == 0
    assert not c.writes and p.source in c.profiles and p.keeper in c.profiles


@pytest.mark.parametrize('change', ['both_scenes', 'portrait', 'ownership', 'late_metadata', 'late_image'])
def test_revalidate_both_records_after_journaling(pair, change):
    p, c = pair, pair.client
    original = c.cleanup_pair
    reads = 0

    def change_pair(a, b):
        nonlocal reads
        reads += 1
        if reads == 2:
            if change == 'both_scenes':
                c.links.pop('1')
            elif change == 'portrait':
                c.images[b] += b'changed'
            elif change == 'ownership':
                c.profiles[b]['details'] = ''
        if reads == 3:
            if change == 'late_metadata':
                p.extra['tags'] = [{'id': '8'}]
            if change == 'late_image':
                c.profiles[a]['image_path'] += '&t=23'
        return original(a, b)
    c.cleanup_pair = change_pair
    assert p.command('--apply') == 1
    assert not c.writes
    with FaceDatabase(p.db) as state:
        assert state.connection.execute("SELECT status FROM publications WHERE kind='delete'").fetchone()[0] == 'failed'


def test_lost_delete_ack_is_not_retried(pair, capsys):
    def uncertain(source):
        pair.client.writes.append(('attempt', source))
        raise TimeoutError('no acknowledgement')
    pair.client.delete_person = uncertain
    assert pair.command('--apply') == pair.command('--apply', selected=None) == 1
    assert pair.command('--keep-current', '--apply', selected=None) == 1
    assert pair.client.writes == [('attempt', pair.source)]
    capsys.readouterr()
    assert pair.command('--no-history') == 0
    preview = capsys.readouterr().out
    assert 'blocked by an unresolved deletion' in preview and 'would delete' not in preview
    del pair.client.profiles[pair.source]
    assert pair.command('--apply') == 0
    with FaceDatabase(pair.db) as state:
        assert state.connection.execute("SELECT status FROM publications WHERE kind='delete'").fetchone()[0] == 'observed'


def test_invalid_or_current_installation_cannot_select_a_delete(pair):
    with pytest.raises(SystemExit):
        parser().parse_args(['cleanup', '--duplicates-from', 'all', '--apply'])
    with pytest.raises(SystemExit):
        parser().parse_args(['cleanup', '--duplicates-from', pair.retired, '--apply', '--no-history'])
    with pytest.raises(ValueError, match='retired installation'):
        pair.command('--apply', selected=pair.installation)
    assert not pair.client.writes


def test_same_database_token_protected_across_stash_url_aliases(pair, monkeypatch):
    monkeypatch.setenv('STASH_URL', 'http://another-host/')
    assert pair.command('--apply', selected=None) == 0
    assert not pair.client.writes


@pytest.mark.parametrize('bad', ['truncated', 'repeated', 'wrong_id'])
def test_unreliable_stash_inventory_aborts_before_any_deletion(pair, bad):
    original = pair.client.cleanup_pair

    def incomplete(a, b):
        old, keeper = original(a, b)
        if bad == 'truncated':
            old['scenes'].pop()
        elif bad == 'repeated':
            keeper['scenes'][1] = keeper['scenes'][0]
        else:
            old['id'] = b
        return old, keeper
    pair.client.cleanup_pair = incomplete
    with pytest.raises((ValueError, RuntimeError), match='Incomplete|repeated|ID'):
        pair.command('--apply')
    assert not pair.client.writes


def test_a_null_url_list_is_allowed_but_missing_metadata_is_not(pair):
    pair.extra['urls'] = None
    del pair.extra['favorite']
    assert pair.command('--apply') == 0 and not pair.client.writes
    pair.extra['favorite'] = False
    assert pair.command('--apply') == 0
    assert pair.client.writes == [('delete', pair.source)]


def test_matching_non_unique_local_image_is_ambiguous(pair):
    from stash_ai.recognition.publication import record_operation
    with FaceDatabase(pair.db) as state, state.connection as db:
        other = str(uuid.uuid4())
        token = f'stash-ai-recognition:{state.installation}:{other}'
        db.execute('INSERT INTO people SELECT ?,scope,namespace,0,?,? FROM people LIMIT 1', (other, '555', token))
        row = db.execute("SELECT scope,payload FROM publications WHERE kind='image'").fetchone()
        record_operation(db, scope=row['scope'], person=other, scene='', target='555', kind='image',
                         status='confirmed', precondition={'token': token}, payload=json.loads(row['payload']))
    pair.client.profiles['555'] = dict(pair.client.profiles[pair.keeper], id='555', details=token)
    assert pair.command('--apply') == 0 and not pair.client.writes


def test_keep_current_preserves_all_current_tokens_and_removes_unmatched_results(pair, capsys):
    p, c = pair, pair.client
    copy_source(p, '501', p.installation)  # historical and no longer linked to any scene
    copy_source(p, '502', str(uuid.uuid4()))  # no counterpart, portrait or scenes
    copy_source(p, '503', p.installation)  # same installation, no local row
    c.profiles['503']['details'] = f'stash-ai-recognition:{p.installation}:{uuid.uuid4()}'
    c.profiles['502']['image_path'] = ''
    c.images[p.source] += b'different portrait'
    for people in c.links.values():
        people.remove('501')
        people.remove('502')
    c.links['1'].remove(p.source)
    with FaceDatabase(p.db) as state, state.connection as db:
        history = c.profiles['501']['details']
        db.execute('INSERT INTO people SELECT ?,scope,namespace,0,?,? FROM people LIMIT 1',
                   (history.split(':')[2], '501', history))
        expected = [tuple(row) for row in db.execute('SELECT * FROM people ORDER BY id')]
    retained = {i: dict(c.profiles[i]) for i in ('77', '501', '503', p.keeper)}
    before = p.db.read_bytes()
    assert p.command('--keep-current', '--no-history', selected=None) == 0
    preview = capsys.readouterr().out
    assert 'outside_current=2' in preview and 'kept_current=3' in preview and 'verified_current=2' in preview
    assert 'would delete 502 (0 scenes' in preview and f'would delete {p.source} (1 scene,' in preview
    assert not c.writes and p.db.read_bytes() == before
    for _ in range(2):
        assert p.command('--keep-current', '--apply', selected=None) == 0
    assert c.profiles == retained and c.writes == [('delete', p.source), ('delete', '502')]
    assert c.links == {'1': ['77', p.keeper, '503'], '2': [p.keeper, '503']}
    assert not c.media_calls
    with FaceDatabase(p.db) as state:
        db = state.connection
        assert [tuple(row) for row in db.execute('SELECT * FROM people ORDER BY id')] == expected
        rows = db.execute("SELECT * FROM publications WHERE kind='delete'").fetchall()
        assert len(rows) == 2
        for row in rows:
            assert row['status'] == 'confirmed'
            assert json.loads(row['payload'])['reason'] == 'outside_current_installation'
            proof = json.loads(row['precondition'])
            assert proof['scenes'] == (['2'] if row['target'] == p.source else [])
            assert 'keeper' not in proof
        config = db.execute('SELECT config FROM runs ORDER BY started DESC LIMIT 1').fetchone()[0]
        assert json.loads(config)['invocation']['keep_current'] is True


@pytest.mark.parametrize('change', ['mixed', 'renamed', 'notes', 'tags', 'favorite', 'gallery_count',
                                    'ambiguous', 'bound', 'malformed', 'unmarked'])
def test_keep_current_protects_manual_edited_ambiguous_and_locally_bound_profiles(pair, change):
    p, c = pair, pair.client
    old = c.profiles[p.source]
    if change == 'mixed':
        old['details'] += '\n' + c.profiles[p.keeper]['details']
    elif change == 'renamed':
        old['name'] = 'Curated name'
    elif change == 'notes':
        old['details'] += '\nPersonal notes'
    elif change == 'ambiguous':
        c.profiles['999'] = dict(old, id='999')
    elif change == 'bound':
        with FaceDatabase(p.db) as state, state.connection as db:
            person = str(uuid.uuid4())
            db.execute('INSERT INTO people SELECT ?,scope,namespace,0,?,? FROM people LIMIT 1',
                       (person, p.source, f'stash-ai-recognition:{p.installation}:{person}'))
    elif change in ('malformed', 'unmarked'):
        old['details'] = 'stash-ai-recognition:broken' if change == 'malformed' else ''
    else:
        p.extra[change] = {'tags': [{'id': '5'}], 'favorite': True, 'gallery_count': 1}[change]
    assert p.command('--keep-current', '--apply', selected=None) == 0
    assert not c.writes and p.source in c.profiles


@pytest.mark.parametrize('change', ['timestamp', 'image_path', 'tags', 'scene', 'duplicate_token', 'owner', 'db'])
def test_keep_current_rechecks_before_delete(pair, change):
    p, c = pair, pair.client
    original = c.find_token

    def race(token):
        if change == 'scene':
            c.links['2'].remove(p.source)
        elif change == 'duplicate_token':
            c.profiles['777'] = dict(c.profiles[p.source], id='777')
        elif change == 'owner':
            c.profiles[p.source]['details'] = token.replace(p.retired, p.installation)
        elif change == 'db':
            import sqlite3
            from contextlib import closing
            with closing(sqlite3.connect(p.db)) as db, db:
                db.execute("INSERT INTO metadata VALUES ('cleanup-test','changed')")
        else:
            field = 'updated_at' if change == 'timestamp' else change
            p.extra[field] = [{'id': '2'}] if change == 'tags' else 'changed'
        return original(token)
    c.find_token = race
    assert p.command('--keep-current', '--apply', selected=None) == 1
    assert not c.writes and p.source in c.profiles
    with FaceDatabase(p.db) as state:
        assert state.connection.execute("SELECT status FROM publications WHERE kind='delete'").fetchone()[0] == 'failed'


def test_keep_current_checks_empty_reset_and_uninitialized_file(pair, tmp_path, capsys):
    p, c = pair, pair.client
    new = tmp_path / 'new.sqlite3'
    args = ['--keep-current', '--faces-db', str(new)]
    new.touch()
    with pytest.raises(ValueError, match='Unsupported'):
        p.command(*args, '--apply', '--allow-empty-current', selected=None)
    assert new.stat().st_size == 0 and not c.writes
    with FaceDatabase(new):
        pass
    assert p.command(*args, '--no-history', selected=None) == 0
    preview = capsys.readouterr().out
    assert 'outside_current=2' in preview and '--allow-empty-current' in preview
    with pytest.raises(ValueError, match='No current database binding'):
        p.command(*args, '--apply', selected=None)
    assert not c.writes
    assert p.command(*args, '--apply', '--allow-empty-current', selected=None) == 0
    assert c.writes == [('delete', p.source), ('delete', p.keeper)]
    assert set(c.profiles) == {'77'}


def test_keep_current_refuses_wrong_server_and_incompatible_switches(pair, monkeypatch):
    for args in (['--keep-current', '--orphans-only'], ['--keep-current', '--duplicates-from', pair.retired],
                 ['--orphans-only', '--duplicates-from', pair.retired], ['--keep-current', '--apply', '--no-history']):
        with pytest.raises(SystemExit):
            parser().parse_args(['cleanup', *args])
    for args in (['--allow-empty-current', '--apply'], ['--allow-empty-current', '--keep-current']):
        with pytest.raises(ValueError, match='requires --keep-current'):
            pair.command(*args, selected=None)
    monkeypatch.setenv('STASH_URL', 'http://another-host/')
    with pytest.raises(ValueError, match='No current database binding'):
        pair.command('--keep-current', '--apply', selected=None)
    assert not pair.client.writes


def test_keep_current_completes_inventory_before_deleting_any_profiles(pair):
    p, c = pair, pair.client
    copy_source(p, '502', str(uuid.uuid4()))
    original = c.cleanup_profile

    def incomplete(performer):
        assert not c.writes
        profile = original(performer)
        if performer == '502':
            profile['scenes'].pop()
        return profile
    c.cleanup_profile = incomplete
    with pytest.raises(ValueError, match='Incomplete'):
        p.command('--keep-current', '--apply', selected=None)
    assert not c.writes
