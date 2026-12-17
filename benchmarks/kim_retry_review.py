"""Summarize retry funnels and isolate missing KIM as the sole collection failure."""
import argparse
from collections import Counter
import json
from zipfile import ZipFile

from benchmarks.fixed_controls import samples
from stash_ai.recognition.kim_retry_outcomes import stages


def cohort(baseline, path, profile=None):
    """Match only one body per accepted face and location across the two exports."""
    from collections import defaultdict
    def load(archive):
        with ZipFile(archive) as report:
            faces = {r['id']:r['member'] for r in samples(report) if r['kind']=='face' and r.get('member')}
            linked = defaultdict(list)
            for row in samples(report):
                face = row.get('face')
                if row['kind']=='body' and face in faces:
                    linked[row['scene'],row['cue'],row.get('seconds'),face].append((row,faces[face]))
            return linked

    before, after = load(baseline), load(path)
    cases, totals, recovered = [], Counter(), set()
    for location, originals in before.items():
        for old, _ in originals:
            q = old['quality']
            if ((q.get('rf_quality') or {}).get('reason') != 'no_person_instances'
                    or q.get('collection_failures') != ['person_kim_blur_unavailable']
                    or old.get('rejection') != 'person_kim_blur_unavailable'):
                continue
            entry = dict(scene=old['scene'], cue=old['cue'], observation=old['id'])
            cases.append(entry)
            if len(originals) != 1 or len(after[location]) != 1:
                entry['outcome'] = 'ambiguous_or_missing'
            else:
                row, owner = after[location][0]
                flags = set(stages(row))
                valid = 'face_crop.valid_mask' in flags
                accepted = 'face_crop.accepted' in flags
                same = accepted and owner == row.get('member')
                entry.update(current=row['id'], face_owner=owner, member=row.get('member'),
                             valid_mask=valid, measured='face_crop.kim_measured' in flags,
                             outcome='same_owner' if same else 'different_owner' if accepted else 'not_recovered')
                if same:
                    recovered.add(owner)
                for flag in flags:
                    if flag.startswith('face_crop.'):
                        totals[flag] += 1
            totals[entry['outcome']] += 1
    data = dict(count=len(cases), counts=totals, recovered_owners=sorted(recovered), cases=cases)
    if profile:
        with open(profile, encoding='utf-8-sig') as source:
            saved = json.load(source)
        frames = saved.get('inference_profile', {}).get('counts', {}).get('rf_mask_first_cues')
        stage = saved.get('stages', {}).get('rf_kim_face_crop') or {}
        seconds = stage.get('total_s')
        data['run_cost'] = dict(frames=frames, calls=stage.get('calls'), seconds=seconds,
            ms_per_frame=1000*seconds/frames if frames and seconds is not None else None)
    return data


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
    parser.add_argument('--baseline', help='Freeze missing RF cases with accepted faces from this archive')
    parser.add_argument('--profile', help='Optional run diagnostics for the evaluated archive')
    args = parser.parse_args()
    result = review(args.report)
    result['missing_instances'] = cohort(args.baseline or args.report, args.report, args.profile)
    print(json.dumps(result,sort_keys=True,indent=2))
