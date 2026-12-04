"""Measure recognition rebuild scaling on isolated copies of recorded evidence."""
import argparse
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
from time import perf_counter

from benchmarks.compare_recognition_scans import read_only
from stash_ai.recognition.config import load, plain
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.rebuild import rebuild_selected
from stash_ai.recognition.work_locations import work_root


def selection(db, scope, namespace):
    filters = ["status='complete'"]
    args = []
    for key, value in (('scope', scope), ('namespace', namespace)):
        if value is not None:
            filters.append(key + '=?')
            args.append(value)
    predicate = ' AND '.join(filters)
    groups = db.execute('SELECT DISTINCT scope,namespace FROM scans WHERE '+predicate, args).fetchall()
    if len(groups) != 1:
        raise ValueError(f'Expected one populated scope and namespace, found {len(groups)}. Select --scope and --namespace.')
    rows = db.execute("SELECT scene,id FROM (SELECT scene,id,row_number() OVER "
                      "(PARTITION BY scene ORDER BY rowid DESC) AS position FROM scans WHERE "+predicate+
                      ") WHERE position=1 ORDER BY CAST(scene AS INTEGER),scene", args)
    return [dict(scene=scene, scan=scan) for scene, scan in rows]


def run(config, sizes, *, repeats=1, scope=None, namespace=None):
    if not sizes or min(sizes) < 1 or repeats < 1:
        raise ValueError('Scene counts and repeats must be positive.')
    with tempfile.TemporaryDirectory(dir=work_root(config)) as root:
        seed = Path(root) / 'snapshot.sqlite'
        with closing(read_only(config.database)) as src, closing(sqlite3.connect(seed)) as snap:
            src.backup(snap)
            scans = selection(snap, scope, namespace)
        if max(sizes) > len(scans):
            raise ValueError(f'Requested {max(sizes)} scenes but only {len(scans)} are available.')
        for size in sizes:
            for repeat in range(1, repeats+1):
                with tempfile.TemporaryDirectory(dir=root) as trial:
                    path = Path(trial) / 'recognition.sqlite'
                    shutil.copyfile(seed, path)
                    data = plain(config.data)
                    data['execution'].update(profile_rebuild=True, rebuild_scratch_directory=str(Path(trial)/'work'))
                    cfg = replace(config, data=data, database=path)
                    with FaceDatabase(path) as state:
                        started = perf_counter()
                        rebuild_selected(state, scans[:size], cfg)
                        elapsed = perf_counter() - started
                        counts = state.last_rebuild_profile['counts']
                        result = dict(requested_scenes=size, effective_scenes=len(state.last_rebuild_selection),
                                      repeat=repeat, seconds=elapsed, face_mode=state.face_rebuild_mode,
                                      body_mode=state.body_rebuild_mode, counters={
                                          key: n for key, n in counts.items() if 'comparison' in key or 'pair' in key})
                yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--database', type=Path, help='Override the recognition database in the config.')
    parser.add_argument('--scene-counts', type=int, nargs='+', required=True)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--scope')
    parser.add_argument('--namespace')
    args = parser.parse_args()
    config = load(args.config, database=args.database)
    for result in run(config, args.scene_counts, repeats=args.repeats, scope=args.scope, namespace=args.namespace):
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
