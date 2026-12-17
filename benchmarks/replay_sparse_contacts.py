"""Recheck sparse contact candidates against final face and anchor assignments."""
import argparse
from collections import Counter, defaultdict
import json
from zipfile import ZipFile

from .fixed_controls import samples


def replay(rows, groups, excluded):
    index, occupied = {}, defaultdict(set)
    for row in rows:
        index[row['id']] = row
        owner = row.get('member')
        if owner and row['kind'] == 'body':
            occupied[row['scene'], row['cue']].add(groups.get(owner, owner))
    outcomes, cases = Counter(), []
    for row in index.values():
        d = row.get('decision') or {}
        review = d.get('sparse_review') or {}
        reason = review.get('reason')
        if (d.get('reason') != 'unconfirmed_contact_face' or review.get('route') != 'contact'
                or reason not in ('disputed', 'auxiliary_candidate', 'competing_anchor')):
            continue
        face = index.get(row.get('face'), {})
        owner = face.get('member')
        refs = review.get('witnesses', [])
        anchors = [index.get(ref, {}) for ref in refs]
        scores = review.get('scores', [])
        rival = review.get('rival')
        margin = min(scores)-rival if len(scores) == 2 and rival is not None else None
        check = d.get('contact_confirmation') or {}
        temporal = check.get('temporal') or {}
        flags = []
        if reason != 'auxiliary_candidate':
            flags.append(review.get('veto') or reason)
        if not owner or face.get('kind') != 'face' or (face.get('scene'), face.get('cue')) != (
                row['scene'], row['cue']):
            flags.append('unresolved_face')
        if row.get('member') or groups.get(owner, owner) in occupied[row['scene'], row['cue']]:
            flags.append('occupied')
        if any(i in excluded for i in [row['id'], row.get('face'), *refs]):
            flags.append('excluded')
        if check.get('competing_body') or temporal.get('reason') == 'temporal_identity_conflict' or any(
                n.get('credible_rival') for n in temporal.get('neighbours', ())):
            flags.append('competing_evidence')
        if reason == 'auxiliary_candidate':
            if (len(refs) != 2 or len(set(refs)) != 2 or
                    len({row['cue'], *(a.get('cue') for a in anchors)}) != 3 or
                    any(a.get('scene') != row['scene'] or a.get('member') != owner
                        or a.get('kind') != 'body' or (a.get('decision') or {}).get('role') != 'anchor'
                        for a in anchors)):
                flags.append('unconfirmed_references')
            if len(scores) != 2 or review.get('threshold') is None or min(scores) < review['threshold']:
                flags.append('missing_support')
            if review.get('continuity') != 'same_shot':
                flags.append(review.get('continuity') or 'missing_continuity')
            if rival is not None:
                if review.get('required_margin') is None:
                    flags.append('missing_margin_policy')
                elif margin is None or margin < review['required_margin']:
                    flags.append('competing_anchor')
            if any((v.get('decision') or {}).get('policy_matches_current') is False
                   for v in [row, face, *anchors]):
                flags.append('stale_decision')
        outcome = 'blocked' if flags else 'review_auxiliary'
        outcomes[reason + '/' + outcome] += 1
        cases.append(dict(scene=row['scene'], cue=row['cue'], observation=row['id'],
                          owner=owner, group=groups.get(owner), reason=reason, outcome=outcome,
                          witnesses=refs, scores=scores, rival=rival, margin=margin,
                          blockers=sorted(set(flags))))
    return dict(diagnostic_only=True, outcomes=outcomes, cases=cases)


def run(path):
    with ZipFile(path) as archive:
        goals = json.loads(archive.read('goals.json'))
        groups = {m['identity']: g['index'] for g in goals['groups'] for m in g['members']}
        excluded = {i for entry in goals['observation_exclusions'] for i in entry['physical_sample']}
        return replay(samples(archive), groups, excluded)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    print(json.dumps(run(parser.parse_args().archive), indent=2, sort_keys=True))
