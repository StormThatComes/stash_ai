from zipfile import ZipFile
import json

import pytest

from benchmarks.verify_fragmentation import evaluate


def write(tmp_path, name, owners, *, drop=False, total=9, complete=True, omit=False):
    path = tmp_path / (name+'.zip')
    goals = dict(groups=[dict(index=0,members=[dict(identity=v) for v in 'ab']),
                        dict(index=1,members=[dict(identity='c')])],
                 observation_exclusions=[dict(group=0,physical_sample=['base6'])],
                 complete_cast=[dict(scene='1',maximum=3)])
    rows = [dict(id=name+str(i),scene='1',cue=i,seconds=i,kind='face',quality=dict(pixels=10),
                 member=owner,strict_authority=True) for i,owner in enumerate(owners)]
    pairs = [dict(people=['a','b'],relation='same_person_goal'),
             dict(people=['a','c'],relation='different_group_control')]
    with ZipFile(path,'w') as archive:
        archive.writestr('goals.json',json.dumps(goals))
        archive.writestr('pairs.jsonl','\n'.join(map(json.dumps,pairs[1:] if omit else pairs)))
        archive.writestr('scenes.json',json.dumps([dict(scene='1',total=total,complete=complete)]))
        archive.writestr('observations.jsonl','\n'.join(map(json.dumps,rows[:-1] if drop else rows)))
    return path


def test_rebinding_uses_source_witnesses_and_distinguishes_abstentions(tmp_path):
    base = write(tmp_path,'base','aabbcca')
    original = evaluate(base,base)
    assert not original['passed'] and original['excess']==1 and original['exclusions']['violation']==1
    ok = evaluate(base,write(tmp_path,'next',[*'xxxxyy',None]))
    assert ok['passed'] and ok['exclusions']==dict(abstained=1)
    assert ok['pairs']['same_person_goal']['pass']==ok['pairs']['different_group_control']['pass']==1
    assert evaluate(base,write(tmp_path,'other','xxxxyyy'))['exclusions']==dict(reassigned=1)


@pytest.mark.parametrize('owners,drop', [('xxxxxxx',False),('xxyyzzx',False),('xxxxyyx',False),
                                         ('xxxxyyy',True),([*'xx',None,None,*'yyy'],False)])
def test_collisions_disappearance_or_missing_control_are_not_success(tmp_path,owners,drop):
    result = evaluate(write(tmp_path,'base','aabbcca'),write(tmp_path,'next',owners,drop=drop))
    assert not result['passed']


def test_complete_matching_inventory_and_all_positive_pairs_required(tmp_path):
    base = write(tmp_path,'base','aabbcca')
    for kwargs in (dict(total=10),dict(complete=False)):
        with pytest.raises(ValueError):
            evaluate(base,write(tmp_path,'other','xxxxyyy',**kwargs))
    missing = write(tmp_path,'base','aabbcca',omit=True)
    assert not evaluate(missing,write(tmp_path,'next','xxxxyyy'))['passed']


def test_unlabelled_owner_cannot_silently_join_a_labelled_group(tmp_path):
    base = write(tmp_path,'base','aabbccad')
    result = evaluate(base,write(tmp_path,'next','xxxxyyyx'))
    assert not result['passed'] and result['unlabelled_sources_joined'] == 1
