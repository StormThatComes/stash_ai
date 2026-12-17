"""Summarize retry funnels and isolate missing KIM as the sole collection failure."""
import argparse
from collections import Counter
import json
from zipfile import ZipFile

from benchmarks.fixed_controls import samples
from stash_ai.recognition.kim_retry_outcomes import stages


def review(path):
    with ZipFile(path) as archive:
        faces = {r['id'] for r in samples(archive) if r['kind']=='face' and r.get('member')}
        funnel, reasons, linked = Counter(), Counter(), Counter()
        audit, linked_funnel, coverage = Counter(), Counter(), Counter()
        for row in samples(archive):
            if row['kind']!='body':
                continue
            funnel.update(stages(row))
            quality = row['quality']
            rf = quality.get('rf_quality') or {}
            retry = quality.get('rf_local_retry') or {}
            if row.get('face') in faces:
                linked_funnel.update(stages(row))
            if (quality.get('foreground_probe') or {}).get('mode') == 'audit':
                probe = (row.get('decision') or {}).get('owner_probe') or {}
                audit[probe.get('status') or 'no_vote_recorded'] += 1
            if (row.get('rejection')=='person_kim_blur_unavailable' and
                    quality.get('collection_failures')==['person_kim_blur_unavailable']):
                reason = (quality.get('rf_quality') or {}).get('reason') or 'unknown'
                reasons[reason]+=1
                if row.get('face') in faces:
                    linked[reason]+=1
                    coverage[rf.get('kim_retry_skip') or retry.get('result') or 'history_unknown'] += 1
        return dict(stages=funnel, linked_stages=linked_funnel, linked_retry_coverage=coverage,
                    owner_audit=audit,kim_only=sum(reasons.values()),by_reason=reasons,
                    with_accepted_face=sum(linked.values()),linked_by_reason=linked)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report')
    print(json.dumps(review(parser.parse_args().report),sort_keys=True,indent=2))
