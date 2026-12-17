"""Create a review queue and score human labels without assuming unlabelled rows are correct."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from zipfile import ZipFile

from benchmarks.fixed_controls import samples


def priority(check, occupied):
    a = check.get('attachment_review', {})
    s = check.get('signals', {})
    local = check.get('same_frame', {})
    peers = local.get('peers', []) + local.get('upper_peers', [])
    if occupied or check.get('competing_body'):
        return 'dispute'
    if local.get('reason')=='same_frame_evidence_unavailable':
        return 'unmeasured'
    if (a.get('head_points')!=3 or not 0<=(a.get('head_error') if a.get('head_error') is not None else 1)<=.15 or
            a.get('inside_count')!=5 or a.get('probe_count')!=5 or not peers or
            any(s.get(k) is not False for k in ('competing_face','competing_head','temporal_conflict'))):
        return 'control'
    for p in peers:
        if p['reason']=='separated_peer_box':
            continue
        if not ((p.get('head_error') or 0)>.25 and p.get('competing_head') is False and
                (p['reason']=='peer_mask_clear' or (p['reason']=='peer_mask_contact'
                 and p.get('landmark_contact') is False))):
            return 'control'
    if (a.get('anatomy_support')==a.get('corridor_support')==1 and a.get('max_gap')==0
            and s.get('pose_fraction',1)<.01 and s.get('face_fraction',1)<.10):
        return 'first'
    return 'review'


def review(path, labels=None, controls=2):
    if controls<0:
        raise ValueError('Controls per reason must be nonnegative.')
    labels = labels or {}
    groups, owners, taken = {}, {}, set()
    with ZipFile(path) as archive:
        for group in json.loads(archive.read('goals.json'))['groups']:
            for member in group['members']:
                groups[member['identity']] = group['index']
        for row in samples(archive):
            if owner := row.get('member'):
                if row['kind']=='face':
                    owners[row['id']] = owner
                else:
                    taken.add((row['scene'],row['cue'],groups.get(owner,owner)))
        from stash_ai.recognition.sparse_vtt_review import neighbour_status
        neighbours, diagnostics = Counter(), Counter()
        items = []
        bins = defaultdict(list)
        for row in samples(archive):
            decision = row.get('decision') or {}
            if decision.get('reason') not in ('unconfirmed_contact_face','contact_face_attachment'):
                continue
            if decision.get('reason') == 'unconfirmed_contact_face':
                diagnostics[decision.get('sparse_review', {}).get('reason', 'not_recorded')] += 1
                for n in decision.get('contact_confirmation', {}).get('temporal', {}).get('neighbours', []):
                    neighbours[n.get('availability') or neighbour_status(n)] += 1
            owner = owners.get(row.get('face'))
            check = decision.get('contact_confirmation', {})
            if decision['reason']=='contact_face_attachment':
                group='attached'
            else:
                group = priority(check, owner is None or
                                 (row['scene'],row['cue'],groups.get(owner,owner)) in taken)
            a = check.get('attachment_review', {})
            item = dict(scene=row['scene'],cue=row['cue'],observation=row['id'],priority=group,
                        reason=a.get('reason','unmeasured'),trial=a.get('calibration'),verdict=labels.get(row['id']))
            items.append(item)
            if group=='control':
                bins[item['reason']].append(item)
    if (labels.keys()-{r['observation'] for r in items} or
            any(v not in ('correct','wrong','uncertain') for v in labels.values())):
        raise ValueError('Expected report observation IDs and correct, wrong or uncertain link labels.')
    for bucket in bins.values():
        for item in sorted(bucket,key=lambda r:sha256(r['observation'].encode()).digest())[:controls]:
            item['sampled']=True
    return dict(neighbours=dict(neighbours), sparse_review=dict(diagnostics),
                priority_neighbour_only=sum((r.get('trial') or {}).get('blockers') == ['independent_neighbour']
                                   and r['priority'] == 'first' for r in items),
                counts=dict(Counter(r['priority'] for r in items)), reviewed=dict(Counter(labels.values())),
                observations=sorted(items,key=lambda r:(['first','review','dispute','unmeasured','control','attached'].index(
                    r['priority']),not r.get('sampled'),r['scene'],r['cue'])))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report')
    parser.add_argument('--labels',type=argparse.FileType('r',encoding='utf-8'))
    parser.add_argument('--controls',type=int,default=2)
    args = parser.parse_args()
    print(json.dumps(review(args.report,json.load(args.labels) if args.labels else {},args.controls),indent=2))
