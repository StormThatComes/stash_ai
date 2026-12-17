from stash_ai.recognition.global_body_audit import changes
from stash_ai.recognition.hybrid_sources import resolve, _mismatch
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.person_signal import contract
from tests.test_recognition_observation_exclusions import linked_fixture


def test_replacement_diagnostics_require_identical_current_source(tmp_path):
    cfg, faces, _, owners = linked_fixture(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        old = faces[0]
        prior = db.execute('SELECT s.* FROM observations o JOIN scans s ON s.id=o.scan WHERE o.id=?',
                           (old,)).fetchone()
        def find():
            return resolve(db, old, owners[0], prior['scope'], prior['namespace'], contract(cfg), '1')[1]
        db.execute("""INSERT INTO scans SELECT 'fresh',scope,scene,namespace,input_sha,'new',manifest,
                   coverage,total,cursor,status FROM scans WHERE id=?""", (prior['id'],))
        assert _mismatch(db, old, owners[0]) == 'cue_missing'
        for key in ('one', 'two'):
            db.execute("""INSERT INTO observations SELECT ?,'fresh',cue,seconds,source,rect,geometry,
                       quality,rejected,dimensions,embedding,crop FROM observations WHERE id=?""", (key, old))
        assert find() == 'ambiguous_match'
        db.execute("UPDATE observations SET seconds=seconds+1 WHERE id='one'")
        assert find() == 'different_owner'
        details = {}
        row, reason = resolve(db, old, owners[0], prior['scope'], prior['namespace'],
                              contract(cfg), '1', diagnostic=details)
        assert row is None and reason == 'unassigned'
        assert details['current_owner'] is None and details['cue'] == 0
        assert details['observation'] != 'two'
        db.execute("UPDATE observations SET geometry='{}' WHERE id='two'")
        db.execute("UPDATE observations SET seconds=seconds+1 WHERE id='two'")
        assert find() == 'no_exact_match'
        assert _mismatch(db, old, owners[0]) == 'seconds_changed'
        db.execute("UPDATE scans SET input_sha='other' WHERE id='fresh'")
        assert _mismatch(db, old, owners[0]) == 'input_changed'


def test_changed_component_is_not_a_transitive_approval():
    previous = dict(status='recorded', components=[dict(people=['a','b','c','d'], order=0)])
    audit = dict(last_reconciliation=previous, current_compact_plan=dict(components=[
        dict(people=['a','b','c'], outcome='merge', blockers=[], same_group_applied=False)]))
    groups = dict(a=1, b=1, c=1)
    body = {('a','b'): dict(blockers=[]), ('a','c'): dict(blockers=[])}
    guards = {('a','b'): dict(blockers=['missing_original_core_evidence'])}
    def review():
        return changes(audit, groups, body, guards)['reviews'][0]
    assert review()['blockers'] == ['unmeasured_body_pair']
    body['b','c'] = dict(blockers=[])
    assert review()['status'] == 'review_sources'
    assert review()['supported_pairs'] == 3 and review()['change'] == 'membership_changed'
    guards['a','b']['blockers'] = ['face_contradiction']
    assert review()['blockers'] == ['face_contradiction']
    groups['c'] = 2
    assert 'mixed_or_unknown_group' in review()['blockers']
    previous['truncated'] = True
    assert not changes(audit, groups, body, guards)['reviews']
