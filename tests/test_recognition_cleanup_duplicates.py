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
        assert 'query StashAIRecognitionCleanupPair' in query
        assert query.count('scene_count scenes { id }') == 2
        assert 'gallery_count' in query and 'stash_ids { stash_id }' in query
        assert variables == dict(source=source, keeper=keeper)
        return dict(source=dict(profile(source), **extra), keeper=profile(keeper))

    client.gql = gql
    client.cleanup_pair = lambda a, b: RecognitionStash.cleanup_pair(client, a, b)

    def command(*options, selected=retired):
        args = ['cleanup', '--face-config', str(config.source_path), '--progress-style', 'off', *options]
        if selected is not None:
            args.extend(['--duplicates-from', selected])
        return main(args, services=services)
    return SimpleNamespace(db=config.database, client=client, command=command, extra=extra,
                           source=source, keeper=keeper, retired=retired, installation=installation)


def test_preview_then_delete_only_exact_retired_copy(pair, capsys):
    p, c = pair, pair.client
    assert p.command('--apply', selected=None) == 0 and not c.writes
    assert '--duplicates-from ' + p.retired in capsys.readouterr().out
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
    assert p.command('--apply') == 0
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
    assert pair.command('--apply') == pair.command('--apply') == 1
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
