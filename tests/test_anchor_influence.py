import json
from zipfile import ZipFile

import pytest

from benchmarks.replay_body_exclusions import trial, key, obs, person, FaceDatabase, rebuild, _expand, _difference
from tests.test_recognition_body_identity import configuration, scene


def test_unlabelled_anchor_control_and_joint_replay(tmp_path):
    c = configuration(tmp_path)
    with FaceDatabase(c.database) as state:
        item,ids = scene(state.connection,c)
        state.connection.execute("UPDATE body_observations SET quality=json_set(quality,'$.quality.view_shot',0)")
        state.connection.commit()
        rebuild(state,[item],c,{item['scan']:[]})
        member = person(state.connection.execute('SELECT person FROM body_members LIMIT 1').fetchone()[0])
    before = c.database.read_bytes()
    path = tmp_path/'report.zip'
    with ZipFile(path,'w') as archive:
        archive.writestr('goals.json',json.dumps({'observation_exclusions':[]}))
        archive.writestr('scenes.json',json.dumps([{'scan':key('s',item['scan'])}]))
        archive.writestr('observations.jsonl',''.join(json.dumps(dict(id=obs(i),kind='body',
            member=member,decision=dict(role='anchor')))+'\n' for i in ids))
    anchors = list(map(obs,ids[:2]))
    result = trial(c,path,anchors=anchors,singles=True)
    assert result['control']['changed']==0
    assert result['omitted']==sorted(anchors)
    assert result['lost'] and set(result['individual'])==set(anchors)
    assert all(v['excluded']==1 for v in result['individual'].values())
    assert trial(c,path,anchors=anchors,by_shot=True)['excluded']==3
    with pytest.raises(ValueError,match='accepted body'):
        trial(c,path,anchors=['other'])
    with ZipFile(path) as archive:
        files = {name:archive.read(name) for name in archive.namelist()}
    with ZipFile(path,'w') as archive:
        for name,content in files.items():
            archive.writestr(name,content.replace(member.encode(),b'stale'))
    with pytest.raises(ValueError,match='Refresh the report'):
        trial(c,path,anchors=anchors)
    assert c.database.read_bytes()==before
    assert all(i not in json.dumps(result) for i in ids)


def test_no_crossing_shot_scan_or_owner():
    base = dict(shot=0,scan='s',owner='p',anchor=True)
    rows = dict(a=base,b=dict(base,scan='t'),c=dict(base,owner='q'),d=dict(base,shot=None))
    assert _expand(['a'], rows)=={'a'}
    with pytest.raises(ValueError,match='known owner'):
        _expand(['d'], rows)


def test_only_count_dropped_labels_as_unassigned():
    before = {i:dict(owner='p',cue=1,scene='s') for i in 'abc'}
    after = {i:dict(owner='q' if i=='a' else None) for i in 'abc'}
    out = _difference(before,after,{'a','b'},{'c'})
    assert out['excluded_unassigned']==out['positive_lost']==out['switched']==1


def test_distinct_detections_on_one_cue_and_missing_legacy_votes():
    from benchmarks.anchor_votes import review
    item = dict(owner='a', without_anchor=dict(witness='x', owner='b', changed=True))
    rows = [dict(id='x', cue=1, member='a', decision=dict(role='anchor',
                 owner_probe=dict(full=dict(owner='b'), masked=dict(owner='b')))),
            dict(id='y', cue=1, member='b', decision={}),
            dict(id='z', cue=2, member='b', decision=dict(owner_probe=dict(full=item, masked=item)))]
    result = review(rows, {'x'}, 'x')
    assert result['counts'] == dict(reverse_both=1, both_changed=1)
    assert [r['excluded'] for r in result['detections']] == [True, False, False]
    del item['without_anchor']
    assert review(rows, set(), 'x')['counts']['both_unmeasured'] == 1
