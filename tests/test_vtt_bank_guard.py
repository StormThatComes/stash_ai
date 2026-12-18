from types import SimpleNamespace
import sqlite3

import numpy as np
import pytest

from stash_ai.recognition import paired_vtt
from stash_ai.recognition.body_identity import _load_scene
from stash_ai.recognition.body_retry import retryable
from stash_ai.recognition.database import APPLICATION_ID, FaceDatabase, SCHEMA_V18, encoded
from stash_ai.recognition.vtt_bank_guard import review
from tests.test_recognition_body_identity import configuration, scene


def bank_claim(score):
    return dict(status='accepted', person='a', role='auxiliary', reason='frozen_face_body_bank',
                score=score, retry_when='confirmed_core_changes')


@pytest.mark.parametrize('score,overlap,partner,held', [
    (.074, .5, False, True), (.074, 0., True, True), (.075, .99, True, False), (.074, .49, False, False)])
def test_contact_abstention_is_per_body(score, overlap, partner, held):
    q = dict(id='q', quality=encoded(dict(quality=dict(box_overlap=overlap))))
    d = bank_claim(score)
    if partner:
        d['track_blocker'] = dict(reason='unresolved_partner')
    peer = dict(status='accepted', role='anchor', person='b', reason='measured_face_association')
    decisions = dict(q=d, peer=peer.copy())
    review([q, dict(q, id='peer')], decisions, None)
    assert decisions['peer'] == peer
    assert (d['status']=='withheld') == held
    if held:
        assert d['person'] is None and d['reason']=='weak_contact_bank'
        assert d['previous_attempts'][0]['score']==score
        assert 'retry_when' not in d and not retryable(q, d, {})


def test_paired_decision_requires_durable_input_and_two_rivals(tmp_path):
    cfg = configuration(tmp_path)
    cfg.data['sapiensid']['collection']['foreground_probe'] = 'audit'
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        item, (a, b, q) = scene(db, cfg, vectors=[[1,0],[0,1],[1,0]])
        db.execute("""UPDATE body_observations SET quality=json_set(quality,'$.quality.embedding_foreground','full')""")
        vectors = dict(db.execute('SELECT id,embedding FROM body_observations'))
        paired_vtt.save(db, q, vectors[q], vectors[b])
        db.commit()
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        rows = {r['id']:r for r in _load_scene(db, item['scan'], cfg)[1]}
        bank = SimpleNamespace(settings={}, modes={'a':[[rows[a]]], 'b':[[rows[b]]]})
        def decide(row):
            d = bank_claim(.47)
            review([row], {q:d}, bank)
            return d
        assert decide(rows[q])['reason']=='conflicting_body_inputs'
        other = bank.modes.pop('b')
        assert decide(rows[q])['status']=='accepted'
        bank.modes['b'] = other
        del rows[q]['_paired_input']
        assert decide(rows[q])['status']=='accepted'
        paired_vtt.save(db, q, vectors[b], vectors[a])
        assert all('_paired_input' not in r for r in _load_scene(db,item['scan'],cfg)[1])
        db.execute('DELETE FROM body_observations WHERE id=?',(q,))
        assert not db.execute('SELECT * FROM body_input_pairs').fetchall()


def test_v18_upgrade_preserves_installation(tmp_path):
    path = tmp_path / 'old.sqlite'
    import uuid
    installation = str(uuid.uuid4())
    with sqlite3.connect(path) as db:
        db.executescript(SCHEMA_V18)
        db.execute(f'PRAGMA application_id={APPLICATION_ID}')
        db.execute('PRAGMA user_version=18')
        db.execute("INSERT INTO metadata VALUES ('installation',?)",(installation,))
    with FaceDatabase(path) as state:
        assert state.installation == installation
        assert state.connection.execute('SELECT count(*) FROM body_input_pairs').fetchone()[0]==0


def test_audit_collects_only_sprite_media(tmp_path, monkeypatch):
    from tests.helpers.recognition import Backend, MediaClient
    from tests.test_recognition_body_collection import Persons
    from stash_ai.recognition.media import SpriteInput
    from stash_ai.recognition.scanning import scan_scene
    from stash_ai.recognition.person_collection import PersonCollector
    from stash_ai.recognition.body_identity import rebuild
    cfg = configuration(tmp_path)
    cfg.data['sapiensid']['collection']['foreground_probe'] = 'audit'
    client = MediaClient()
    client.scene['paths']['stream'] = '/forbidden/movie.mp4'
    collector = PersonCollector(cfg, {}, lambda *args: Persons())
    monkeypatch.setattr('subprocess.Popen', lambda *a, **k: pytest.fail('unexpected decoder process'))
    try:
        with FaceDatabase(cfg.database) as state, SpriteInput(client, client.scene, cfg) as source:
            scan, _ = scan_scene(state, 'scope', client.scene, cfg, 'ns', source, Backend,
                                 on_cue=collector.collect_frame)
            collector.enrich(state.connection, scan, source)
            for _ in range(2):
                rebuild(state, [dict(scan=scan, scene='1')], cfg, {scan:[]})
        assert client.calls and all('/vtt/' in u or '/sprite/' in u for u in client.calls)
    finally:
        collector.close()
