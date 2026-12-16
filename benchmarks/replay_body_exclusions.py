"""Run body planning with Builder-negative anchor exclusions in a disposable SQLite copy."""
import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sqlite3
from zipfile import ZipFile

from stash_ai.recognition.config import load, plain
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.fragmentation_records import key, obs, person
from stash_ai.recognition.body_identity import rebuild
from stash_ai.recognition.body_observations import contract


def trial(config, archive, *, only=None):
    with ZipFile(archive) as report:
        wanted = {k for e in json.loads(report.read('goals.json'))['observation_exclusions']
                  for k in (e.get('physical_sample') or e.get('requested', []))}
        scans = {s['scan'] for s in json.loads(report.read('scenes.json'))}
    if only is not None:
        if only not in wanted:
            raise ValueError('Select a body observation from the report exclusions.')
        wanted = {only}
    with TemporaryDirectory() as work:
        path = Path(work)/'copy.db'
        original = sqlite3.connect(Path(config.database).resolve().as_uri()+'?mode=ro', uri=True)
        copy = sqlite3.connect(path)
        try:
            original.backup(copy)
        finally:
            copy.close()
            original.close()
        with FaceDatabase(path) as state:
            db = state.connection
            selected = [dict(scan=i,scene=s) for i,s in db.execute("SELECT id,scene FROM scans WHERE status='complete'")
                        if key('s',i) in scans]
            if len(selected)!=len(scans):
                raise ValueError('Some scans are no longer available.')
            def assignments():
                return {i:(scene['scene'],cue,p) for scene in selected for i,cue,p in db.execute(
                    "SELECT b.id,b.cue,CASE WHEN m.status='accepted' THEN m.person END "
                    "FROM body_observations b LEFT JOIN body_members m ON m.observation=b.id "
                    "WHERE b.scan=? AND b.contract=?", (scene['scan'],contract(config)))}
            before = assignments()
            omit = sorted(i for i in before if obs(i) in wanted)
            if not omit:
                raise ValueError('No matching body exclusions in current contracts.')
            overrides = plain(config.data)
            overrides['sapiensid']['identities']['_inspection_omit_body_anchors'] = omit
            rebuild(state,selected,replace(config,database=path,data=overrides),{s['scan']:[] for s in selected})
            return dict(excluded=len(omit),changes=[dict(scene=s,cue=cue,observation=obs(i),
                        previous=person(before[i][2]),current=person(p)) for i,(s,cue,p) in assignments().items()
                        if p!=before[i][2]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report')
    parser.add_argument('--config',required=True)
    parser.add_argument('--database',required=True)
    parser.add_argument('--only',help='Replay one excluded body observation ID from the report')
    args = parser.parse_args()
    print(json.dumps(trial(load(args.config,database=args.database),args.report,only=args.only)))
