"""Compare face/body associations and decisions from two fresh scans of the same cues."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from stash_ai.recognition.reference_roles import observation_sql


def read_only(path):
    return sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)


def decisions(db, scene):
    scans = db.execute("SELECT id FROM scans WHERE scene=? AND status='complete' ORDER BY rowid DESC", (scene,))
    scan = next(scans, None)
    if scan is None:
        raise ValueError(f'No completed scan of scene {scene}.')
    scan = scan[0]
    rows = {}
    for oid, cue, rejected in db.execute('SELECT id,cue,rejected FROM observations WHERE scan=?', (scan,)):
        rows['face', cue, oid, 'detection'] = rejected
    for oid, cue, policy, status, reason in db.execute(
        f"SELECT o.id,o.cue,c.policy,c.status,json_extract(c.payload,'$.reason') FROM candidates c "
        f"JOIN observations o ON o.id={observation_sql('c')} AND o.scan=c.scan WHERE c.scan=? "
        "ORDER BY c.rowid", (scan,)
    ):
        rows['face', cue, oid, policy] = (status, reason)
    for oid, cue, rejected, face, status, reason in db.execute(
        "SELECT b.id,b.cue,b.rejected,b.face,m.status,json_extract(m.proof,'$.reason') "
        "FROM body_observations b LEFT JOIN body_members m ON m.observation=b.id WHERE b.scan=?", (scan,)
    ):
        rows['body', cue, oid, 'detection'] = (rejected, face, status, reason)
    return scan, rows


def compare(before, after, scenes):
    for scene in scenes:
        old_scan, old = decisions(before, scene)
        new_scan, new = decisions(after, scene)
        if old_scan != new_scan:
            raise ValueError(f'Scene {scene} differs in source, namespace, scope or scan policy.')
        changes = []
        for key in sorted(old.keys() | new.keys()):
            if key not in old or key not in new or old[key] != new[key]:
                changes.append(dict(kind=key[0], cue=key[1], observation=key[2], policy=key[3],
                                    was_present=key in old, is_present=key in new,
                                    before=old.get(key), after=new.get(key)))
        yield dict(scene=scene, compared=len(old.keys() | new.keys()), differences=changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before', type=Path)
    parser.add_argument('after', type=Path)
    parser.add_argument('--scene-id', action='append', required=True)
    args = parser.parse_args()
    changed = False
    with closing(read_only(args.before)) as before, closing(read_only(args.after)) as after:
        for report in compare(before, after, args.scene_id):
            print(json.dumps(report))
            changed |= bool(report['differences'])
    return int(changed)


if __name__ == '__main__':
    raise SystemExit(main())
