import json
from zipfile import ZipFile

from benchmarks.fixed_controls import evaluate, freeze, cache_profile


def test_frozen_labels_survive_changed_ids_but_do_not_resolve_missing_or_duplicate_rows(tmp_path):
    def archive(name, rows, splits=()):
        path = tmp_path/name
        with ZipFile(path, 'w') as z:
            z.writestr('goals.json',json.dumps(dict(splits=[dict(different_people=g) for g in splits])))
            z.writestr('observations.jsonl',''.join(json.dumps(r)+'\n' for r in rows))
        return path
    def face(i, cue, owner):
        return dict(id=i,scene='1',cue=cue,seconds=cue*2,kind='face',member=owner,
                    quality=dict(pixels=45,kim=dict(blur=.1)))
    controls = freeze(archive('start',[face('x',1,'P'),face('y',2,'P')],[['x','y']]))
    def check(rows, expected, flags=()):
        r = evaluate(controls,archive('new',rows))
        assert r['counts']=={expected:1} and r['controls'][0]['flags']==list(flags)
    x,y = face('xx',1,'Q'),face('yy',2,'R')
    check([x,y],'separated')
    check([x,dict(y,member='Q')],'collision')
    check([x,dict(y,member=None)],'unscored',['unassigned'])
    check([x],'unscored',['missing'])
    check([x,y,dict(y,id='extra')],'unscored',['ambiguous'])
    check([x,dict(y,quality=dict(pixels=45))],'unscored',['changed_measurement'])


def test_partial_cache_counters_are_distinct_from_missing():
    assert cache_profile({})=={}
    assert cache_profile(dict(inference_raw_pmpose_misses=4))['raw_pmpose']['hit_fraction']==0
