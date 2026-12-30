import json
from zipfile import ZipFile

import pytest

from stash_ai.recognition.review_compare import compare
from tests.test_extended_review import Catalogue, Plan, command, example, export, main


def test_standard_to_extended_cli_comparison_and_rollback(tmp_path):
    cfg,plan=example(tmp_path)
    draft,previous,current=tmp_path/'draft.json',tmp_path/'PRIVATE.zip',tmp_path/'new.zip'
    plan.save(draft,Catalogue(cfg).context)
    export(cfg,Catalogue(cfg).context,plan,previous)
    assert main(command(cfg,current)+['--export-mode','Extended','--draft',str(draft),'--compare-with',str(previous)])==0
    with ZipFile(current) as z:
        row=json.loads(z.read('comparison.json'))
        assert row['alignment']=={'same_scan':12}
        assert row['baseline_controls']['different_group_control']=={'pass':6}
        assert not any(row['delta'].values())
        assert 'PRIVATE' not in json.dumps(row)
    bad=tmp_path/'bad.zip'
    with pytest.raises(ValueError):
        export(cfg,Catalogue(cfg).context,plan,bad,previous=draft)
    assert not bad.exists() and not list(tmp_path.glob('.fragmentation-*'))


def test_label_reunion_veto_and_abstention_are_distinct(tmp_path):
    cfg,_=example(tmp_path)
    plan=Plan()
    plan.add_members(['900','901'])
    plan.add_members(['902','903'])
    prior=tmp_path/'previous.zip'
    export(cfg,Catalogue(cfg).context,plan,prior,mode='extended')
    with ZipFile(prior) as z:
        parts={f:z.read(f) for f in ('summary.json','scenes.json','goals.json')}
        rows=list(map(json.loads,z.open('observations.jsonl')))
    def trial():
        path=tmp_path/'trial.zip'
        with ZipFile(path,'w') as z:
            for k,v in parts.items():
                z.writestr(k,v)
            z.writestr('observations.jsonl',''.join(json.dumps(r)+'\n' for r in rows))
        return compare(prior,path)
    members=[m['identity'] for g in json.loads(parts['goals.json'])['groups'] for m in g['members']]
    for r in rows:
        r['member']=members[members.index(r['member'])//2*2]
    fixed=trial()
    assert fixed['baseline_controls']['same_person_goal']=={'pass':2}
    assert fixed['baseline_controls']['different_group_control']=={'pass':4}
    for r in rows:
        r['member']=members[0]
    collision=trial()
    assert collision['mixed_owners']==1 and collision['baseline_controls']['different_group_control']=={'fail':4}
    for r in rows:
        r['member']=None
    assert trial()['baseline_controls']['same_person_goal']=={'unverified':2}
    for r in rows:
        r['quality']['kim']={'status':'changed'}
    changed=trial()
    assert changed['assignments']=={'unverified':12}
