import pytest
import json
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.publication import publish_person
from stash_ai.recognition.scene_sync import remove_stale_links
from stash_ai.recognition.run import instance_scope
from tests.test_recognition_run import setup as run_setup, run
from tests.test_recognition_rebuild import changed
from tests.test_recognition_run import run


def test_failed_add_does_not_adopt_a_later_manual_scene_link(tmp_path, monkeypatch):
    from stash_ai.runtime.report import RunReport
    config, client, services, _ = run_setup(tmp_path, monkeypatch)
    add=client.add_scene_person
    class NotDispatched(OSError):write_outcome='failed'
    def failed(*a):raise NotDispatched('ADD never dispatched')
    client.add_scene_person=failed
    assert run(config, services, '1') == 1
    performer=next(identifier for identifier in client.profiles if identifier!='77')
    client.links['1'].append(performer)  # A human adds the link after the failure.
    client.add_scene_person=add
    scope = instance_scope(client.url)
    with FaceDatabase(config.database) as state:
        person = state.connection.execute('SELECT * FROM people').fetchone()
        assert state.connection.execute("SELECT status FROM publications WHERE kind='link'").fetchone()[0]=='failed'
        publish_person(state, client, RunReport(False), scope, '1', person['id'], reconcile_merges=False)
        record = state.connection.execute("SELECT * FROM publications WHERE kind='link'").fetchone()
        assert json.loads(record['payload'])['managed'] is False
        assert remove_stale_links(state, client, RunReport(False), scope, '1', set(), person['namespace']) == 0
        assert person['performer'] in client.links['1']


def test_undispatched_legacy_alias_reports_withheld_metadata(tmp_path, monkeypatch):
    from tests.test_recognition_rebuild import library, two_people
    config,client,services,_=library(tmp_path,monkeypatch,two_people())
    strict=changed(config,recognition={'match_threshold':.95})
    assert run(strict,services,'1','2') == 0
    with FaceDatabase(config.database) as db:
        root,source=db.connection.execute('SELECT * FROM people ORDER BY created,id').fetchall()
        # State left by the old local merge transaction before remote dispatch.
        db.connection.execute('INSERT INTO identity_merges VALUES (?,?,?,?,?)',
            (source['id'],root['id'],1.,'{}','pending'))
        db.connection.execute('UPDATE members SET person=? WHERE person=?',(root['id'],source['id']))
        db.connection.commit()
        assert not db.connection.execute("SELECT 1 FROM publications WHERE kind='merge'").fetchone()
    calls=[]
    services.metadata=lambda *a,**kw:calls.append(a[6]) or {}
    assert run(config,services,'1','2') == 1
    assert not calls


def test_stored_token_cannot_adopt_a_manual_profile_without_installation_binding(tmp_path,monkeypatch):
    from stash_ai.recognition.publication import ensure_person
    from stash_ai.runtime.report import RunReport
    config,client,services,_=run_setup(tmp_path,monkeypatch)
    assert run(config,services,'1') == 0
    client.profiles['77']['details']='ordinary manual note'
    with FaceDatabase(config.database) as state:
        person=state.connection.execute('SELECT id FROM people').fetchone()[0]
        state.connection.execute('UPDATE people SET token=?,performer=NULL WHERE id=?',('ordinary manual note',person))
        state.connection.commit()
        with pytest.raises(ValueError, match='ownership token'):
            ensure_person(state,client,RunReport(False),instance_scope(client.url),'1',person)
        assert client.profiles['77']['details']=='ordinary manual note'


def test_noncanonical_ids_are_rejected_before_merge_dispatch():
    from stash_ai.recognition.stash import RecognitionStash,checked_id
    client=RecognitionStash.__new__(RecognitionStash)
    calls=[]
    def gql(query,variables):calls.append(variables);return {'performerMerge':{'id':'1'}}
    client.gql=gql
    with pytest.raises(RuntimeError):checked_id({'id':'01'})
    with pytest.raises(RuntimeError):client.merge_person('01','1','details')
    assert not calls


@pytest.mark.parametrize(('cut', 'retry'), [
    ('after_intent', 'run'), ('before_commit', 'sync'), ('after_commit', 'run'), ('after_commit', 'sync'),
])
def test_interrupted_remove_keeps_manual_relationship_on_restart(tmp_path, monkeypatch, cut, retry):
    import sqlite3
    from contextlib import closing
    from stash_ai.recognition import scene_sync
    from stash_ai.recognition.sync_publications import execute as sync
    from tests.test_recognition_publication_sync import args

    config, client, services, _ = run_setup(tmp_path, monkeypatch)
    assert run(config, services, '1') == 0
    performer = client.links['1'][-1]
    stricter = changed(config, detection={'min_face_pixels': 200})

    def journal():
        with closing(sqlite3.connect(config.database)) as db:
            rows = db.execute("SELECT kind,status,json_extract(payload,'$.active') FROM publications "
                              "WHERE scene='1' AND kind IN ('link','unlink')")
            return {kind: (status, active) for kind, status, active in rows}

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        if cut == 'after_intent':
            def stop_before_dispatch(scene, person):
                assert journal()['unlink'][0] == 'pending'
                interrupt()
            patch.setattr(client, 'remove_scene_person', stop_before_dispatch)
        elif cut == 'before_commit':
            patch.setattr(scene_sync, '_inactive', interrupt)
        else:
            perform = scene_sync.perform
            def stop_after_commit(*args, **kwargs):
                perform(*args, **kwargs)
                interrupt()
            patch.setattr(scene_sync, 'perform', stop_after_commit)
        with pytest.raises(KeyboardInterrupt):
            run(stricter, services, '1')

    saved = journal()
    assert saved['unlink'][0] == {'after_intent': 'unknown', 'before_commit': 'pending',
                                 'after_commit': 'confirmed'}[cut]
    assert saved['link'][1] == int(cut != 'after_commit')
    if cut != 'after_intent':
        assert performer not in client.links['1']
        client.links['1'].append(performer)
    result = run(stricter, services, '1') if retry == 'run' else sync(args(apply=True), stricter, services=services)
    assert result == (0 if cut == 'after_commit' else 1)
    assert performer in client.links['1']
    assert client.writes.count(('unlink', '1', performer)) == int(cut != 'after_intent')


@pytest.mark.parametrize(('adapter', 'unlink_status', 'wanted'), [
    ('scalar', 'confirmed', True), ('batch', 'observed', True), ('batch', 'confirmed', False),
])
def test_legacy_removal_preserves_link_until_a_new_managed_add(tmp_path, adapter, unlink_status, wanted):
    from stash_ai.recognition.models import namespace
    from stash_ai.recognition.publication_batch import ensure_people, publish_people
    from stash_ai.recognition.publication_probe import Probe
    from tests.test_recognition_merge_report import seeded
    from tests.test_recognition_publication_batch import Batched, bind
    config, people = seeded(tmp_path)
    person = people[0]
    ns = namespace(config)
    client = Batched()
    if adapter == 'scalar':
        client.add_scene_people = None
    with FaceDatabase(config.database) as state:
        db = state.connection
        bind(state, client, people)
        targets = ensure_people(state, client, None, 'scope', '1', [person])
        performer = targets[person]
        def publish():
            publish_people(state, client, None, 'scope', '1', targets)
        def retire():
            return remove_stale_links(state, client, None, 'scope', '1', set(), ns)
        def recorded():
            return json.loads(db.execute("SELECT payload FROM publications WHERE kind='link'").fetchone()[0])
        publish()
        assert retire() == 1
        # Old writers could leave these records in either rowid order. Even an
        # OBSERVED link written later cannot establish that a new ADD was sent.
        with db:
            db.execute("UPDATE publications SET status=? WHERE kind='unlink'", (unlink_status,))
            db.execute("INSERT OR REPLACE INTO publications SELECT id,scope,scene,person,kind,target,"
                       "json_object('performer',target),precondition,'observed',NULL "
                       "FROM publications WHERE kind='link'")
        client.links['1'].append(performer)
        probe = Probe(state, client, 'scope', ns)
        probe.prepare([dict(scene='1', scan='scan')], {'scan': [dict(person=person, status='accepted')]})
        assert probe.unchanged('1', [person]) is None
        if wanted:
            publish()
        assert retire() == 0 and performer in client.links['1']
        assert recorded()['ownership_reason'] == 'unverified_add_after_unlink'
        assert recorded()['managed'] is False
        publish()
        assert recorded()['managed'] is False
        # Subsequent application cycles regain ownership only after absence.
        client.links['1'].remove(performer)
        for _ in range(2):
            publish()
            publish()  # Refreshing an observation preserves the actual ADD's receipt.
            assert recorded()['managed'] is True
            assert retire() == 1 and performer not in client.links['1']


@pytest.mark.parametrize('adapter', ['scalar', 'batch'])
@pytest.mark.parametrize('cut', ['before_dispatch', 'lost_ack', 'before_commit'])
def test_unacknowledged_add_cannot_reclaim_removed_link(tmp_path, monkeypatch, adapter, cut):
    from stash_ai.recognition import publication, publication_batch
    from stash_ai.recognition.models import namespace
    from stash_ai.recognition.publication_batch import ensure_people, publish_people
    from stash_ai.runtime import mutations
    from tests.test_recognition_merge_report import seeded
    from tests.test_recognition_publication_batch import Batched, bind

    config, people = seeded(tmp_path)
    client = Batched()
    if adapter == 'scalar':
        client.add_scene_people = None
    ns = namespace(config)
    with FaceDatabase(config.database) as state:
        bind(state, client, people)
        person = people[0]
        targets = ensure_people(state, client, None, 'scope', '1', [person])
        performer = targets[person]
        def publish():
            publish_people(state, client, None, 'scope', '1', targets)
        def retire():
            return remove_stale_links(state, client, None, 'scope', '1', set(), ns)
        publish()
        assert retire() == 1
        before = list(client.writes), list(client.batch_writes)
        with monkeypatch.context() as patch:
            if cut == 'before_commit':
                module = publication if adapter == 'scalar' else publication_batch
                confirm = module.confirm_add
                def stop_confirm(*args):
                    confirm(*args)
                    raise KeyboardInterrupt
                patch.setattr(module, 'confirm_add', stop_confirm)
            elif cut == 'lost_ack':
                method = 'add_scene_person' if adapter == 'scalar' else 'add_scene_people'
                add = getattr(client, method)
                def interrupt(*args):
                    add(*args)
                    raise TimeoutError('server applied ADD but acknowledgement was lost')
                patch.setattr(client, method, interrupt)
            elif adapter == 'scalar':
                save = publication.save_operation
                def stop_after_intent(*args, **kwargs):
                    save(*args, **kwargs)
                    raise KeyboardInterrupt
                patch.setattr(publication, 'save_operation', stop_after_intent)
            else:
                def stop_before_dispatch(*args, **kwargs):
                    raise KeyboardInterrupt
                patch.setattr(mutations, 'write', stop_before_dispatch)
            with pytest.raises(TimeoutError if cut == 'lost_ack' else KeyboardInterrupt):
                publish()
        if cut == 'before_dispatch':
            assert (client.writes, client.batch_writes) == before
            client.links['1'].append(performer)
        elif cut == 'before_commit':
            db = state.connection
            assert db.execute("SELECT status FROM publications WHERE kind='link'").fetchone()[0] == 'pending'
            assert db.execute("SELECT json_extract(payload,'$.confirmed_subsequent_add') FROM publications "
                              "WHERE kind='unlink'").fetchone()[0] is None
        if adapter == 'batch':
            publish()  # A subsequent membership observation is insufficient, too.
        assert retire() == 0 and performer in client.links['1']
        record = state.connection.execute("SELECT payload FROM publications WHERE kind='link'").fetchone()
        assert json.loads(record['payload'])['ownership_reason'] == 'unverified_add_after_unlink'
