"""Cross two independently collected pose profiles and ID schemes in scratch SQLite.

Usage: python -m benchmarks.recognition_body_order A.yml A.labels B.yml B.labels
Each config must address its own retained database, collected on identical boxes.
Labels are JSON maps of body observation ID to explicit truth, never predictions.
"""
import argparse
from contextlib import closing
import json
from pathlib import Path
import uuid

from stash_ai.recognition import offline_evaluation as offline
from stash_ai.recognition.body_observations import contract
from stash_ai.recognition.config import digest, load
from stash_ai.recognition.database import FaceDatabase
from types import SimpleNamespace


def inventory(source, config, scenes, labels):
    scope, scans = offline._selection(source, config, scenes, None)
    boxes = {}
    for scan in scans:
        for oid, cue, geometry in source.execute('SELECT id,cue,geometry FROM body_observations '
                'WHERE scan=? AND contract=?',(scan['id'], contract(config))):
            key = (scan['scene'], cue, tuple(json.loads(geometry)['bounds']))
            if key in boxes:
                raise ValueError('Ambiguous duplicate detector box. Use a separate tie fixture.')
            boxes[key] = oid
    if not boxes or not set(labels) <= set(boxes.values()):
        raise ValueError('Labels must address the selected body observations.')
    return scope, scans, boxes


def trial(source, config, labels, index, donor, stable):
    scope, scans, boxes = index
    with closing(offline._ram(config)) as db:
        from stash_ai.recognition.database import APPLICATION_ID, SCHEMA_VERSION
        db.execute(f'PRAGMA application_id={APPLICATION_ID}')
        db.execute(f'PRAGMA user_version={SCHEMA_VERSION}')
        installation = FaceDatabase.installation.fget(SimpleNamespace(connection=source))
        db.execute("INSERT INTO metadata VALUES ('installation',?)", (installation,))
        for scan in scans:
            offline._copy_scene(source, db, scan)
        mapping = {old:donor[k] for k,old in boxes.items()}
        temporary = {old:str(uuid.uuid4()) for old in mapping}
        for change in (temporary, {temporary[k]:v for k,v in mapping.items()}):
            db.executemany('UPDATE body_observations SET id=? WHERE id=?', ((v,k) for k,v in change.items()))
        db.commit()
        truth = {mapping[k]:v for k,v in labels.items()}
        result = offline.evaluate(config, truth, scope=scope, source_snapshot=db,
                                  stable_body_order=stable, batch_sizes=(0,))
        groups = {}
        for box, key in donor.items():
            if key in truth:
                who = result['trials']['baseline/joint']['decisions'][key]['accepted_identity']
                if who is not None:
                    groups.setdefault(who, []).append(box)
        partition = sorted(sorted(group) for group in groups.values())
        return dict(metrics=result['metrics']['runs']['baseline/joint'], partition_sha256=digest(partition))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config_a','labels_a','config_b','labels_b'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--scene', action='append')
    parser.add_argument('--permutations',type=int,default=0,choices=range(25))
    args = parser.parse_args()
    profiles = [load(p) for p in (args.config_a, args.config_b)]
    labels = [json.loads(p.read_text(encoding='utf-8-sig')) for p in (args.labels_a,args.labels_b)]
    with closing(offline._open_readonly(profiles[0].database)) as a, closing(offline._open_readonly(profiles[1].database)) as b:
        cases = list(zip((a,b),profiles,labels))
        inputs = [inventory(db,c,args.scene,l) for db,c,l in cases]
        shapes = [{k:l.get(oid) for k,oid in x[2].items()} for x,l in zip(inputs,labels)]
        if shapes[0] != shapes[1]:
            raise ValueError('Profiles must have identical frames, boxes and truth coverage.')
        donors = [x[2] for x in inputs]
        for seed in range(args.permutations):
            donors.append({k:str(uuid.uuid5(uuid.NAMESPACE_URL, repr((seed,k)))) for k in shapes[0]})
        for i,case in enumerate(cases):
            for j,donor in enumerate(donors):
                for stable in (False,True):
                    print(json.dumps(dict(profile=i, ids=j, stable=stable, contract=contract(case[1]),
                        **trial(*case, inputs[i], donor, stable))), flush=True)


if __name__ == '__main__':
    main()
