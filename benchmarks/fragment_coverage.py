"""Compare coverage and accepted routes on common observations in two reports."""
from collections import Counter, defaultdict
from zipfile import ZipFile
import argparse
import json

from benchmarks.fixed_controls import samples, location


def read(path):
    cues, rows = set(), defaultdict(list)
    with ZipFile(path) as archive:
        scenes = {x['scene']:(x['total'],x['complete']) for x in json.loads(archive.read('scenes.json'))}
        for row in samples(archive):
            if row.get('member'):
                cues.add((row['scene'],row['cue']))
            if row['kind']=='body' and (key:=location(row)):
                rows[key].append(((row.get('quality') or {}).get('kim'),bool(row.get('member')),
                                  (row.get('decision') or {}).get('reason')))
    return scenes,cues,rows


def compare(before,after):
    scenes,a,old = read(before)
    other,b,new = read(after)
    if scenes!=other or not all(complete for _,complete in scenes.values()):
        raise ValueError('Compare the same complete scenes.')
    result = {}
    for scene in scenes:
        result[scene] = dict(lost=[],gained=[],transitions=Counter(),unmatched=0)
    for cue_set,label in ((a-b,'lost'),(b-a,'gained')):
        for scene,cue in sorted(cue_set):
            result[scene][label].append(cue)
    for k in old.keys()|new.keys():
        item = result[k[0]]
        if len(old[k])!=1 or len(new[k])!=1 or old[k][0][0]!=new[k][0][0]:
            item['unmatched'] += 1
        else:
            _,left,prior = old[k][0]
            _,right,current = new[k][0]
            if left!=right:
                item['transitions'][f'{prior} -> {current}'] += 1
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before')
    parser.add_argument('after')
    args=parser.parse_args()
    print(json.dumps(compare(args.before,args.after),sort_keys=True,indent=2))
