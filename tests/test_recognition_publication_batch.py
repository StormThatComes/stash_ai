import json
import pytest
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.publication_batch import ensure_people,publish_people
from stash_ai.recognition.publication import PendingRecognition
from stash_ai.recognition.stash import RecognitionStash
from stash_ai.runtime.report import RunReport
from tests.helpers.recognition import Stash
from tests.test_recognition_merge_report import seeded


class Batched(Stash):
    def __init__(self):super().__init__();self.batch_reads=[];self.batch_writes=[];self.lost=False
    def performers(self,ids):
        self.batch_reads.append(list(ids));return {i:dict(self.profiles[i]) for i in ids}
    def add_scene_people(self,scene,people):
        self.batch_writes.append(list(people))
        self.links[scene]=list(dict.fromkeys(self.links[scene]+people))
        if self.lost:raise TimeoutError('lost batch acknowledgement')
        return self.scene(scene)


def bind(state,client,people):
    for index,person in enumerate(people):
        identifier=str(100+index)
        token=f'stash-ai-recognition:{state.installation}:{person}'
        state.connection.execute('UPDATE people SET token=? WHERE id=?',(token,person))
        client.profiles[identifier]=dict(id=identifier,details=token)
        state.connection.execute('UPDATE people SET performer=? WHERE id=?',(identifier,person))
    state.connection.commit()


def test_batch_publication_reads_and_adds_once_preserving_manual_links(tmp_path):
    config,people=seeded(tmp_path);client=Batched();report=RunReport(False)
    with FaceDatabase(config.database) as state:
        bind(state,client,people)
        targets=ensure_people(state,client,report,'scope','1',people)
        assert len(client.batch_reads)==1
        publish_people(state,client,report,'scope','1',targets)
        assert client.batch_writes==[list(targets.values())]
        assert set(client.links['1'])=={'77',*targets.values()}
        assert len(client.batch_reads)==2
        publish_people(state,client,report,'scope','1',targets)
        assert len(client.batch_writes)==1
        assert {r[0] for r in state.connection.execute('SELECT status FROM publications')}=={'observed'}


def test_unknown_batch_reconciles_observed_but_never_retries_missing(tmp_path):
    config,people=seeded(tmp_path);client=Batched();report=RunReport(False)
    with FaceDatabase(config.database) as state:
        bind(state,client,people);targets=ensure_people(state,client,report,'scope','1',people)
        client.lost=True
        with pytest.raises(TimeoutError):publish_people(state,client,report,'scope','1',targets)
        assert {r[0] for r in state.connection.execute('SELECT status FROM publications')}=={'unknown'}
        linked=list(client.links['1']);client.links['1']=['77']
        with pytest.raises(PendingRecognition,match='no blind retry'):
            publish_people(state,client,report,'scope','1',targets)
        assert len(client.batch_writes)==1
        client.links['1']=linked
        publish_people(state,client,report,'scope','1',targets)
        assert len(client.batch_writes)==1


def test_changed_profile_ownership_blocks_entire_batch(tmp_path):
    config,people=seeded(tmp_path);client=Batched();report=RunReport(False)
    with FaceDatabase(config.database) as state:
        bind(state,client,people);targets=ensure_people(state,client,report,'scope','1',people)
        client.profiles[next(iter(targets.values()))]['details']='manual owner'
        with pytest.raises(PendingRecognition,match='ownership changed'):
            publish_people(state,client,report,'scope','1',targets)
        assert not client.batch_writes


def test_bulk_add_contract_confirms_every_requested_performer():
    client=RecognitionStash.__new__(RecognitionStash);calls=[]
    def gql(query,variables):
        calls.append(variables)
        return {'bulkSceneUpdate':[{'id':'1','performers':[{'id':'77'},{'id':'100'},{'id':'101'}]}]}
    client.gql=gql
    client.add_scene_people('1',['100','101'])
    assert calls==[{'input':{'ids':['1'],'performer_ids':{'ids':['100','101'],'mode':'ADD'}}}]


def test_batch_does_not_adopt_an_existing_manual_relationship(tmp_path):
    config,people=seeded(tmp_path);client=Batched();report=RunReport(False)
    with FaceDatabase(config.database) as state:
        bind(state,client,people);targets=ensure_people(state,client,report,'scope','1',people)
        first=people[0];client.links['1'].append(targets[first])
        publish_people(state,client,report,'scope','1',targets)
        payload=state.connection.execute('SELECT payload FROM publications WHERE person=?',(first,)).fetchone()[0]
        assert json.loads(payload)['managed'] is False
        assert client.batch_writes==[[targets[p] for p in people if p!=first]]


@pytest.mark.parametrize('size', [31, 32, 33])
def test_managed_add_batches_use_the_current_scene_as_precondition(tmp_path, size):
    config, people = seeded(tmp_path, vectors=[[1., 0, 0, 0]] * size, count=1)
    client = Batched()
    with FaceDatabase(config.database) as state:
        bind(state, client, people)
        targets = ensure_people(state, client, None, 'scope', '1', people)
        ids = list(targets.values())
        if size > 32:
            add = client.add_scene_people
            def lose_last_ack(scene, identifiers):
                response = add(scene, identifiers)
                if len(client.batch_writes) == 2:
                    raise TimeoutError('lost last batch acknowledgement')
                return response
            client.add_scene_people = lose_last_ack
            with pytest.raises(TimeoutError):
                publish_people(state, client, None, 'scope', '1', targets)
            assert dict(state.connection.execute("SELECT status,COUNT(*) FROM publications GROUP BY status")) == {
                'confirmed': 32, 'unknown': 1}
        publish_people(state, client, None, 'scope', '1', targets)
        assert client.batch_writes == [ids[i:i+32] for i in range(0, size, 32)]
        # Batched.add_scene_people also calls scene() to build its acknowledgement.
        if size <= 32:
            assert client.reads.count(('scene', '1')) == 3
            assert len(client.batch_reads) == 2
        row = state.connection.execute("SELECT status,payload,precondition FROM publications WHERE person=?",
                                       (people[-1],)).fetchone()
        assert row['status'] == ('observed' if size > 32 else 'confirmed')
        assert json.loads(row['payload'])['managed'] is True
        present = {'77'}
        if size > 32:
            present.update(ids[:32])
        assert set(json.loads(row['precondition'])['performers']) == present


@pytest.mark.parametrize('lose_first_ack', [False, True])
def test_manual_readd_before_later_batch_survives_publication_and_sync(tmp_path, monkeypatch, lose_first_ack):
    from types import SimpleNamespace
    from stash_ai.recognition.models import namespace
    from stash_ai.recognition.publication_queue import enqueue
    from stash_ai.recognition.run import instance_scope
    from stash_ai.recognition.sync_publications import execute as sync
    from tests.test_recognition_publication_sync import args
    config, people = seeded(tmp_path, vectors=[[1., 0, 0, 0]] * 33, count=1)
    client = Batched()
    monkeypatch.setenv('STASH_URL', client.url)
    scope = instance_scope(client.url)
    with FaceDatabase(config.database) as state:
        db = state.connection
        with db:
            db.execute('UPDATE people SET scope=?', (scope,))
            db.execute('UPDATE scans SET scope=?', (scope,))
            selected = db.execute("SELECT id FROM scans WHERE scene='1'").fetchone()[0]
            db.execute('UPDATE observations SET scan=?', (selected,))
            db.execute('UPDATE candidates SET scan=?', (selected,))
        bind(state, client, people)
        targets = ensure_people(state, client, None, scope, '1', people)
        last = people[-1]
        manual = targets[last]
        # Earlier the application owned this link, but now the scene shows it absent.
        publish_people(state, client, None, scope, '1', {last: manual})
        client.links['1'].remove(manual)
        client.batch_writes.clear()
        add = client.add_scene_people

        def add_and_edit(scene, identifiers):
            result = add(scene, identifiers)
            if len(client.batch_writes) == 1:
                client.links[scene].append(manual)
                if lose_first_ack:
                    raise TimeoutError('lost first batch acknowledgement')
            return result

        client.add_scene_people = add_and_edit
        if lose_first_ack:
            with pytest.raises(TimeoutError):
                publish_people(state, client, None, scope, '1', targets)
        publish_people(state, client, None, scope, '1', targets)
        assert client.batch_writes == [list(targets.values())[:32]]
        row = state.connection.execute("SELECT status,payload FROM publications WHERE person=?", (last,)).fetchone()
        assert row['status'] == 'observed' and json.loads(row['payload'])['managed'] is False
        with db:
            db.execute('DELETE FROM members WHERE person=?', (last,))
            db.execute("UPDATE candidates SET person=NULL,status='withheld' WHERE person=?", (last,))
            enqueue(db, scope, namespace(config), '1', config, 'assignment_changed')
    assert sync(args(apply=True, scenes=['1']), config, services=SimpleNamespace(client=lambda **kwargs: client)) == 0
    assert manual in client.links['1'] and ('unlink', '1', manual) not in client.writes
