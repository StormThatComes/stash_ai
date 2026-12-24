"""Audit body-born cores against final face assignments, after all merge passes."""
import argparse
from collections import Counter, defaultdict
import json
from zipfile import ZipFile

from .fixed_controls import samples


def review(path):
    """Use only the final export. Labels annotate conflicts, never select owners."""
    occupied = defaultdict(lambda: defaultdict(set))
    bodies = defaultdict(list)
    with ZipFile(path) as archive:
        goals = json.loads(archive.read('goals.json'))
        groups = {m['identity']: g['index'] for g in goals['groups'] for m in g['members']}
        denied = {(label['group'], oid) for label in goals.get('observation_exclusions', ())
                  for oid in label.get('physical_sample') or label['requested']}
        for row in samples(archive):
            owner = row.get('member')
            if not owner:
                continue
            scene, cue = row['scene'], row['cue']
            occupied[scene, cue][owner].add(row['kind'])
            if row['kind'] != 'body':
                continue
            d = row.get('decision') or {}
            proof = d.get('shot_stability') or {}
            reason = d.get('reason')
            if reason in ('body_scene_core', 'body_core_attachment', 'joint_body_claim') or proof:
                bodies[scene, owner].append(dict(cue=cue, observation=row['id'], reason=reason,
                    anchor=d.get('role') == 'anchor', shot=row.get('view_shot'),
                    local=proof.get('local'), stable=proof.get('stable')))
    results = []
    for (scene, owner), rows in sorted(bodies.items()):
        if not any(r['reason'] == 'body_scene_core' or r['stable'] is not None for r in rows):
            continue
        group = groups.get(owner)
        peers = defaultdict(lambda: defaultdict(set))
        for row in rows:
            cue = row['cue']
            for peer, kinds in occupied[scene, cue].items():
                if peer != owner:
                    peers[peer][cue].update(kinds)
        collisions = []
        recurring_faces, recurring_group = set(), set()
        for peer, cues in sorted(peers.items()):
            faces = sorted(c for c, kinds in cues.items() if 'face' in kinds)
            same = group is not None and groups.get(peer) == group
            if len(faces) >= 2:
                recurring_faces.update(faces)
            if same and len(cues) >= 2:
                recurring_group.update(cues)
            collisions.append(dict(peer=peer, same_goal=same, cues=sorted(cues),
                                   face_cues=faces, body_cues=sorted(c for c, k in cues.items() if 'body' in k)))
        anchors, attachments = [], []
        for r in sorted(rows, key=lambda x: (x['cue'], x['observation'])):
            excluded = (group, r['observation']) in denied
            reasons = []
            if r['cue'] in recurring_group:
                reasons.append('repeated_within_goal')
            if r['cue'] in recurring_faces and r['local'] is False:
                reasons.append('repeated_face_without_local_link')
            if excluded:
                reasons.append('excluded')
            entry = dict(r, excluded=excluded, review=reasons)
            (anchors if r['anchor'] else attachments).append(entry)
        summary = Counter(k for r in attachments for k in r['review'])
        results.append(dict(scene=scene, owner=owner, group=group, anchors=anchors,
            former_anchors=[r['observation'] for r in attachments if r['reason'] == 'body_scene_core'],
            attachments=len(attachments), collisions=collisions, reasons=dict(summary),
            stable_but_excluded=sum(r['excluded'] and r['stable'] is True for r in attachments),
            local_support=dict(Counter('unknown' if r['local'] is None else
                                       'linked' if r['local'] else 'absent' for r in attachments)),
            review=[r for r in attachments if r['review']],
            excluded_anchors=sum(r['excluded'] for r in anchors),
            excluded_former_anchors=sum(r['excluded'] and r['reason']=='body_scene_core' for r in attachments),
            review_anchors=bool(any(r['excluded'] for r in anchors) or recurring_group or summary['excluded'] or
                                summary['repeated_face_without_local_link'])))
    return sorted(results, key=lambda r: (not r['review_anchors'], -len(r['review']), r['scene'], r['owner']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    print(json.dumps(review(parser.parse_args().archive), indent=2))
