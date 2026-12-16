"""Leave one witness out of a scene on a disposable snapshot, never on a live database."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from stash_ai.recognition.body_identity import _load_scene, _plan, independent, quality, Scores
from stash_ai.recognition.config import load
from stash_ai.recognition.database import FaceDatabase, encoded
from stash_ai.recognition.fragmentation_records import key, obs


def assess(query, witness, bank, scores, settings):
    keep = [r for r in bank if r['id']!=witness['id']]
    if len(keep)<3:
        return dict(eligible=False,reason='small_bank')
    refs = independent(keep,settings)
    shots = {quality(r).get('view_shot') for r in refs}-{None}
    threshold, floor = settings['match_threshold'], settings['cohesion_threshold']
    own_mean,own_min = scores.compare_query(witness,keep)
    mean,minimum = scores.compare_query(query,keep)
    reverse = scores.compare_query(query,list(reversed(keep)))
    stable = (mean>=threshold,minimum>=floor)==(reverse[0]>=threshold,reverse[1]>=floor)
    # A complete-link bank will often pass this test. Never infer contamination
    # from the number of failed queries or from a successful leave-one-out trial.
    contradicted = (own_mean<threshold or own_min<floor or
                    quality(witness).get('foreground_probe',{}).get('status') in ('rival','inconsistent'))
    eligible = (contradicted and stable and mean>=threshold and minimum>=floor and len(shots)>=3
                and len(refs)>=settings['attach_min_support']
                and len(independent([*refs,query],settings))>len(refs))
    return dict(own_mean=own_mean,own_minimum=own_min,remaining_mean=mean,remaining_minimum=minimum,
                contradicted=bool(contradicted),independent_shots=len(shots),stable=stable,eligible=bool(eligible))


def scene(db, config, scan):
    settings = config.data['sapiensid']['identities']
    banks = {}
    def capture(groups,seeds,frozen):
        if frozen:
            for modes in frozen.modes.values():
                for mode in modes:
                    h = hashlib.sha256()
                    for r in mode:
                        h.update(r['id'].encode()+b'\0')
                    banks[h.hexdigest()] = mode

    def replay(omit=None):
        record,rows,*rest = _load_scene(db,scan,config)
        for row in rows:
            if row['id']==omit:
                meta = json.loads(row['quality'])
                meta['quality'].update(query_only=True,query_only_reason='minimum_trial')
                row['quality'] = encoded(meta)
        return _plan(db,config,record,rows,*rest,capture_hints=capture if not omit else lambda *_:None)

    record,rows,baseline = replay()
    by_id = {r['id']:r for r in rows}
    groups = defaultdict(list)
    for oid,d in baseline.items():
        if d['status']=='accepted':
            continue
        attempt = next((p for p in (d,*reversed(d.get('previous_attempts',())))
                        if p.get('bank_evidence')),None)
        if attempt and attempt.get('failed_checks')==['minimum']:
            groups[attempt['bank_evidence']['weakest_id']].append((oid,attempt))
    scores = Scores(config)
    result = []
    def collisions(plan):
        counts = Counter((by_id[k]['cue'],d.get('person')) for k,d in plan.items() if d['status']=='accepted')
        return {k for k,n in counts.items() if n>1}
    for worst,queries in sorted(groups.items()):
        _,_,trial = replay(worst)
        new_conflicts = len(collisions(trial)-collisions(baseline))
        changed = sum(d['status']=='accepted' and (trial[k]['status']!='accepted' or
                      trial[k].get('person')!=d.get('person')) for k,d in baseline.items())
        recovered,eligible,checks = set(),set(),[]
        for oid,attempt in queries:
            cue = by_id[oid]['cue']
            bank = banks.get(attempt['bank_evidence']['bank_key'])
            check = (assess(by_id[oid],by_id[worst],bank,scores,settings) if bank else
                     dict(eligible=False,reason='unresolved_mode'))
            d = trial[oid]
            if d['status']=='accepted' and d['role']=='auxiliary' and d['person']==attempt['query_owner']:
                recovered.add(cue)
                if check['eligible'] and not new_conflicts and not changed:
                    eligible.add(cue)
            checks.append(dict(observation=obs(oid),cue=cue,**check))
        result.append(dict(witness=obs(worst),attempts=len(queries),recovered_cues=sorted(recovered),
                           eligible_cues=sorted(eligible),new_conflicts=new_conflicts,
                           lost_or_redirected=changed,checks=checks))
    return dict(scene=record['scene'],trials=result)


def run(config,report):
    with ZipFile(report) as archive:
        wanted = {r['scan'] for r in json.loads(archive.read('scenes.json'))}
    with TemporaryDirectory() as work:
        path = Path(work)/'trial.db'
        uri = Path(config.database).resolve().as_uri()+'?mode=ro'
        with closing(sqlite3.connect(uri,uri=True)) as db,closing(sqlite3.connect(path)) as copy:
            db.backup(copy)
        with FaceDatabase(path) as state:
            scans = [s for s, in state.connection.execute("SELECT id FROM scans WHERE status='complete' ORDER BY id")
                     if key('s',s) in wanted]
            if not scans or len(scans)!=len(wanted):
                raise ValueError('Missing retained scans for this report.')
            return [scene(state.connection,config,s) for s in scans]


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report')
    parser.add_argument('--config',required=True)
    parser.add_argument('--database',required=True)
    args = parser.parse_args()
    print(json.dumps(run(load(args.config,database=args.database),args.report)))
