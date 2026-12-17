"""Isolate single, joint and same-shot body anchor effects on disposable SQLite snapshots."""
import argparse
from contextlib import closing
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


def _snapshot(source, target):
    with closing(sqlite3.connect(source.resolve().as_uri()+'?mode=ro', uri=True)) as original:
        with closing(sqlite3.connect(target)) as copy:
            original.backup(copy)


def _members(db, selected, expected):
    return {obs(i): dict(id=i, scene=s['scene'], scan=s['scan'], cue=cue, shot=shot,
                         owner=person(p), anchor=role=='anchor' and p is not None)
            for s in selected for i, cue, shot, p, role in db.execute(
                "SELECT b.id,b.cue,json_extract(b.quality,'$.quality.view_shot'),"
                "CASE WHEN m.status='accepted' THEN m.person END,m.role FROM body_observations b "
                "LEFT JOIN body_members m ON m.observation=b.id WHERE b.scan=? AND b.contract=?",
                (s['scan'], expected))}


def _difference(control, variant, excluded, positive):
    if control.keys() != variant.keys():
        raise ValueError('Observation set changed during replay.')
    changes = []
    for oid in sorted(control):
        old, new = control[oid], variant[oid]
        if old['owner'] == new['owner']:
            continue
        changes.append(dict(scene=old['scene'], cue=old['cue'], observation=oid,
                            previous=old['owner'], current=new['owner'],
                            excluded=oid in excluded, positive=oid in positive))
    return dict(changes=changes, changed=len(changes),
                lost=sum(c['current'] is None for c in changes),
                gained=sum(c['previous'] is None for c in changes),
                switched=sum(bool(c['previous'] and c['current']) for c in changes),
                excluded_unassigned=sum(c['excluded'] and c['current'] is None for c in changes),
                positive_lost=sum(c['positive'] and c['current'] is None for c in changes))


def _expand(anchors, baseline):
    shots = set()
    for oid in anchors:
        row = baseline[oid]
        if row['shot'] is None or not row['owner']:
            raise ValueError('Same-shot replay requires a known owner and shot.')
        shots.add((row['scan'],row['owner'],row['shot']))
    return {oid for oid, row in baseline.items() if row['anchor']
            and (row['scan'],row['owner'],row['shot']) in shots}


def trial(config, archive, *, only=None, anchors=(), by_shot=False, singles=False, collision=None):
    from benchmarks import collision_replay
    anchors = set(anchors)
    if collision and (by_shot or singles or anchors or only):
        raise ValueError('Collision analysis requires a single isolated omission.')
    evidence = []
    if only and anchors:
        raise ValueError('Choose an exclusion or explicit anchors.')
    with ZipFile(archive) as report:
        goals = json.loads(report.read('goals.json'))
        def labels(field):
            return {k for e in goals.get(field, ()) for k in (e.get('physical_sample') or e.get('requested', []))}
        excluded, positive = labels('observation_exclusions'), labels('positive_observations')
        scans = {s['scan'] for s in json.loads(report.read('scenes.json'))}
        if collision:
            expected = collision_replay.select(report, collision)
        if anchors:
            found = {}
            for line in report.open('observations.jsonl'):
                row = json.loads(line)
                if (row['id'] in anchors and row['kind']=='body' and row.get('contract_matches_current',True)
                        and (row.get('decision') or {}).get('role')=='anchor' and row.get('member')):
                    found[row['id']] = row['member']
            if found.keys() != anchors:
                raise ValueError('Select accepted body anchors from this report.')
    if only is not None and only not in excluded:
        raise ValueError('Select a body observation from the report exclusions.')
    with TemporaryDirectory() as work:
        base = Path(work)/'source.db'
        _snapshot(Path(config.database),base)
        with FaceDatabase(base) as state:
            db = state.connection
            selected = [dict(scan=i,scene=s) for i,s in db.execute(
                "SELECT id,scene FROM scans WHERE status='complete' ORDER BY scene,id") if key('s',i) in scans]
            if not scans or len(selected)!=len(scans):
                raise ValueError('Some scans are no longer available.')
            original = _members(db,selected,contract(config))
        if collision and not expected.keys() <= original.keys():
            raise ValueError('Collision bodies unavailable in the current selection.')
        wanted = {collision} if collision else anchors or ({only} if only else excluded & original.keys())
        if not wanted or not wanted <= original.keys():
            raise ValueError('No matching body exclusions in current contracts.')

        def run(omit):
            # Every arm starts at the same committed database, including the no-op control.
            with TemporaryDirectory(dir=work) as arm:
                path = Path(arm)/'copy.db'
                _snapshot(base, path)
                overrides = plain(config.data)
                settings = overrides['sapiensid']['identities']
                settings.pop('_inspection_omit_body_anchors',None)
                if omit and not collision:
                    settings['_inspection_omit_body_anchors'] = sorted(original[i]['id'] for i in omit)
                with FaceDatabase(path) as state:
                    active = replace(config,database=path,data=overrides)
                    if collision and omit:
                        collision_replay.omit_auxiliary(state.connection, original[collision]['id'])
                    rebuild(state,selected,active,{s['scan']:[] for s in selected})
                    rows = _members(state.connection,selected,contract(config))
                    if collision and not omit:
                        evidence.extend(collision_replay.validate(state.connection, rows, expected, collision, active))
                    return rows

        control = run(set())
        if anchors and any(not original[i]['anchor'] or not control[i]['anchor']
                           or control[i]['owner']!=original[i]['owner'] or original[i]['owner']!=found[i]
                           for i in anchors):
            raise ValueError('Selected anchor changed in the control. Refresh the report.')

        def evaluate(group):
            omit = _expand(group, control) if by_shot else group
            if not omit:
                raise ValueError('No anchors in the requested shots.')
            after = run(omit)
            if collision:
                review = collision_replay.outcome(expected, collision, after)
                return dict(assignments=evidence, collision=review, omitted=[collision],
                            **_difference(control,after,excluded,positive))
            return dict(excluded=len(omit), omitted=sorted(omit),
                        **_difference(control,after,excluded,positive))

        result = evaluate(wanted)
        result['control'] = _difference(original,control,excluded,positive)
        if singles:
            result['individual'] = {i:evaluate({i}) for i in sorted(wanted)}
        return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report')
    parser.add_argument('--config',required=True)
    parser.add_argument('--database',required=True)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument('--collision', help='Omit one disputed auxiliary body ID in a copy')
    choice.add_argument('--only',help='Replay one excluded body observation ID from the report')
    choice.add_argument('--anchor', action='append',default=[],help='Accepted report body ID. Repeat to omit jointly.')
    parser.add_argument('--by-shot',action='store_true',help='Omit all anchors of the same owner, scan and shot')
    parser.add_argument('--singles',action='store_true',help='Also run each omission independently')
    args = parser.parse_args()
    print(json.dumps(trial(load(args.config,database=args.database),args.report,only=args.only,
                           anchors=args.anchor,collision=args.collision,by_shot=args.by_shot,singles=args.singles)))
