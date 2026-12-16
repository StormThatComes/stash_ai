"""Read-only body planning sweep on a fixed set of retained report scans."""
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from statistics import median
from time import perf_counter
from zipfile import ZipFile
import argparse
import json

from stash_ai.recognition.body_reads import scene_batch
from stash_ai.recognition.body_scene_jobs import planned
from stash_ai.recognition.compute import compute_scope, current
from stash_ai.recognition.config import load, plain
from stash_ai.recognition.fragmentation_records import key
from stash_ai.recognition.inspection_runtime import open_readonly
from stash_ai.runtime.memory import process_rss


def sweep(config, archive):
    with ZipFile(archive) as z:
        ids = {x['scan'] for x in json.loads(z.read('scenes.json'))}
    baseline = None
    with closing(open_readonly(config.database)) as db:
        selected=[dict(scan=i,scene=s) for i,s in db.execute(
            "SELECT id,scene FROM scans WHERE status='complete' ORDER BY id") if key('s',i) in ids]
        if len(selected)!=len(ids) or not selected:
            raise ValueError('The retained scans must match the report.')
        for workers in (8,16):
            data=plain(config.data)
            data['execution'].update(rebuild_workers=workers,rebuild_native_threads=1,rebuild_cohort_backend='threads')
            cfg=replace(config,data=data)
            for batch in (1,64,128):
                token=scene_batch.set(batch)
                try:
                    elapsed, rss=[],[]
                    with compute_scope(cfg):
                        actual=current().workers
                        for _ in range(3):
                            start=perf_counter()
                            h=sha256()
                            for _,_,d in planned(db,selected,cfg,ids_only=True):
                                h.update(json.dumps(d,sort_keys=True,allow_nan=False).encode())
                                rss.append(process_rss())
                            elapsed.append(perf_counter()-start)
                            baseline=baseline or h.digest()
                            if h.digest()!=baseline:
                                raise ValueError('Body decisions changed during sweep.')
                    yield dict(requested=workers,workers=actual,batch=batch,median_seconds=median(elapsed),
                               sampled_rss=max(rss),identical=True)
                finally:
                    scene_batch.reset(token)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    parser.add_argument('--config',required=True)
    parser.add_argument('--database',required=True)
    args=parser.parse_args()
    print(json.dumps(list(sweep(load(args.config,database=args.database),args.archive)),indent=2))
