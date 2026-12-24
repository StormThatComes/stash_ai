"""Replay a single VTT scene with deferred audit inputs or one missing reference.

Uses the stored bytes in a read-only transaction. No model or media access.
The scene plan includes anchor quarantine and downstream ownership checks.
"""
import argparse
from contextlib import closing
import json
import sqlite3

from stash_ai.recognition import body_identity
from stash_ai.recognition.config import load
from stash_ai.recognition.fragmentation_records import obs


def _scores(decisions):
    return {oid: tuple(d.get(k) for k in ('status', 'role', 'person', 'reason', 'score', 'minimum', 'runner'))
            for oid, d in decisions.items()}


def _proofs(decisions):
    return {(oid, k): d[k] for oid, d in decisions.items()
            for k in ('outside_shot', 'paired_banks') if d.get(k)}


def compare(compute, *, reference=None, batch=16):
    if batch < 1:
        raise ValueError('Batch size must be positive.')
    original = compute(set())
    baseline = _scores(original)
    if reference:
        withheld = {oid for oid, d in original.items()
                    if obs(oid) == reference and d.get('paired_use') in ('reference', 'both')}
        if len(withheld) != 1:
            raise ValueError('Select one measured alternate reference in this scene.')
    else:
        withheld = {oid for oid, d in original.items() if d.get('paired_use') == 'audit'
                    and d.get('role') != 'anchor' and not d.get('separated_probe')}
    del original

    def changes(current):
        scores = _scores(current)
        if scores.keys() != baseline.keys():
            raise ValueError('Scene observations changed during replay.')
        return sum(scores[oid] != v for oid, v in baseline.items())

    deferred = compute(withheld)
    before = changes(deferred)
    proofs = _proofs(deferred)
    # Only one deficit, one known candidate and another possible owner.
    wanted = {missing[0] for p in proofs.values()
              if (p.get('deficiencies') or {}).get('missing_votes') == 1
              and p.get('owners', 0) >= 1 and len(missing := p.get('missing_references', [])) == 1}
    refill = sorted(withheld & wanted)[:batch]
    del deferred
    restored = compute(withheld.difference(refill)) if refill else None
    after = _proofs(restored) if restored is not None else proofs
    completed = sum(not p.get('complete') and bool(after.get(k, {}).get('complete'))
                    and after[k].get('owners', 0) >= 2 for k, p in proofs.items())
    return dict(observations=len(baseline), deferred=len(withheld), changes_before=before,
                backfilled=len(refill), input_bytes=16384 * len(refill), restored_rankings=completed,
                changes_after=changes(restored) if restored is not None else before,
                scope='local_scene_plan')


def trial(config, scan, **options):
    uri = config.database.resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute('BEGIN')

        def compute(omitted):
            scene = body_identity._load_scene(db, scan, config)
            for row in scene[1]:
                if row['id'] in omitted or not row.get('_paired_input'):
                    row.pop('_paired_input', None)
                    row.pop('_owner_probe', None)
            return body_identity._plan(db, config, *scene)[2]

        return compare(compute, **options)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--database', required=True)
    parser.add_argument('--scan', required=True, help='Local scan ID for one completed scene')
    parser.add_argument('--reference', help='Pseudonymous report observation ID for a reference dropout trial')
    parser.add_argument('--batch', type=int, default=16)
    args = parser.parse_args()
    print(json.dumps(trial(load(args.config, database=args.database), args.scan,
                           reference=args.reference, batch=args.batch)))
