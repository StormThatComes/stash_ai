import json

from stash_ai.recognition.body_identity import rebuild
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.global_body_audit import compare, project
from tests.test_recognition_body_global import configured, scene


def test_applied_and_staged_components_are_distinct_from_read_only_plan(tmp_path):
    cfg = configured(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        a, _ = scene(db, cfg, '1')
        b, _ = scene(db, cfg, '2')
        db.commit()
        def run(items):
            rebuild(state,items,cfg,{s['scan']:[] for s in items})
        def audit(items):
            changes = db.total_changes
            result = compare(db,cfg,'scope','ns',{s['scene']:dict(id=s['scan']) for s in items})
            assert changes == db.total_changes
            return result
        run([a])
        run([b])
        partial = audit([b])
        saved = partial['last_reconciliation']
        assert saved['components'][0]['blockers']==['identity_outside_selected_scenes']
        assert partial['current_compact_plan']['components'][0]['same_group_applied'] is False
        assert audit([a,b])['last_reconciliation']['status']=='different_scan_selection'
        run([a,b])
        result = audit([a,b])
        entry = result['last_reconciliation']['components'][0]
        assert entry['status']=='applied' and entry['applied_to'] in entry['people']
        assert a['scan'] not in json.dumps(result)
        assert not db.in_transaction


def test_audit_caps_only_complete_components():
    decision = dict(people=['one','two'], outcome='blocked', cores={'one':['raw-observation']})
    data = project([decision]*513,{})
    assert data['truncated'] and len(data['components'])==512
    assert 'raw-observation' not in json.dumps(data)
