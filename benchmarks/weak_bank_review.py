"""Audit unresolved weak claims and keep other human exclusions as separate controls."""
import argparse
from collections import Counter
import json
from zipfile import ZipFile

from benchmarks.fixed_controls import samples
from stash_ai.recognition.unopposed_claims import WEAK_COSINE


def review(path):
    flagged, controls = [], []
    with ZipFile(path) as archive:
        goals = json.loads(archive.read('goals.json'))
        def labels(field):
            return {i for entry in goals.get(field, ()) for i in entry.get('physical_sample', ())}
        excluded = labels('observation_exclusions')
        positive = labels('positive_observations')
        for row in samples(archive):
            d = row.get('decision') or {}
            if (row['kind'] != 'body' or d.get('reason') != 'frozen_face_body_bank'
                    or d.get('role') != 'auxiliary' or d.get('status') != 'accepted'):
                continue
            m = d.get('measurements') or {}
            bank = m.get('bank_evidence') or {}
            rival = m.get('rival_evidence') or {}
            track = (d.get('track_blocker') or {}).get('reason')
            weak = m.get('score') is not None and m['score'] < WEAK_COSINE
            focus = weak and m.get('rival') and track == 'unresolved_partner'
            if not focus and row['id'] not in excluded:
                continue
            verdict = ('excluded' if row['id'] in excluded else
                       'included' if row['id'] in positive else 'unreviewed')
            (flagged if focus else controls).append(dict(
                scene=row['scene'], cue=row['cue'], observation=row['id'], verdict=verdict,
                track_blocker=track, weak=weak, owner=m.get('query_owner'), rival=m.get('rival'),
                score=m.get('score'), minimum=m.get('minimum'), support=m.get('independent_support'),
                runner=m.get('runner'), rival_score=rival.get('score'), rival_minimum=rival.get('minimum'),
                rival_support=rival.get('independent_support'), rival_mode_admissible=rival.get('admissible'),
                rival_owner_admissible=rival.get('owner_admissible'), required_margin=m.get('required_margin'),
                strongest_score=bank.get('strongest_score'), influence=bank.get('influence')))
    return dict(counts=dict(Counter(r['verdict'] for r in flagged)), flagged=flagged, controls=controls)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report')
    print(json.dumps(review(parser.parse_args().report), indent=2))
