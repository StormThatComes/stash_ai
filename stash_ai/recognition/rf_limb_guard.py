"""Audit whole limb segments after both masks are finalized, before encoding."""
import numpy as np

from . import rf_instances as rf
from .limb_ownership import PARENT
from .mask_cleanup import inside
from .person_geometry import unpack_mask
from .refinement_budget import budget


def _evidence(record):
    # The final pose can have had all out-of-mask points filtered already.
    xy = np.asarray(record['first_pass_pixels'])
    failed = 0
    for bits in record.get('point_exclusions', {}).values():
        failed |= bits
    trusted = np.array([not failed & (1 << k) for k in range(len(xy))])
    return xy, trusted


def _masks(records):
    for record in records:
        x, y, b, d = record['bounds']
        yield unpack_mask(record['overlap_mask'], b-x, d-y), np.array([x, y])


def conflicts(records):
    masks = list(_masks(records))
    hits = []
    for i, record in enumerate(records):
        xy, trusted = _evidence(record)
        own, origin = masks[i]
        other, offset = masks[1-i]
        if not any(trusted[k] for k in (5, 6, 11, 12)):
            continue
        votes = {}
        for j, parent in PARENT.items():
            a, b = xy[parent], xy[j]
            if (np.minimum(a, b) < 0).any() or np.linalg.norm(a-b) < 5:
                continue
            samples = np.linspace(a, b, 9)
            rival = inside(other, samples-offset) & ~inside(own, samples-origin)
            votes[j] = int(rival.sum())
            if trusted[j] and trusted[parent] and votes[j] >= 7:
                hits.append(dict(owner=i, joint=j, foreign=votes[j], evidence='segment'))
        # A flip disagreement is not a measurement. It can only request
        # verification when BOTH segments point into the same peer and the
        # opposite limb is independently measured. Never reassign these joints.
        for end, opposite in ((9, 10), (10, 9), (15, 16), (16, 15)):
            mid = PARENT[end]
            if (not trusted[mid] and not trusted[end] and trusted[opposite] and trusted[PARENT[opposite]]
                    and votes.get(mid, 0) >= 7 and votes.get(end, 0) >= 5):
                hits.append(dict(owner=i, joint=mid, foreign=votes[mid], evidence='uncertain_chain'))
    return hits


def _replace(workflow, image, bounds, records, report):
    from . import rf_seg_rotation as rotation
    from .rf_pair_recovery import trial, supported
    from .prompt_recovery import faces_for
    state = getattr(image, '_rf_state', None)
    if (len(bounds) != 2 or state is None or state.roi or state.seg_angle
            or any(t.get('seg_rotation') for t in state.trace)):
        return
    ref = rotation.reference(state.pool, workflow.settings)
    if ref is None:
        return
    cores = [np.asarray(r['first_pass_pixels'])[list(r.get('support_indices', r.get('rf_measured_core', ())))] for r in records]
    if min(map(len, cores)) < 2:
        return

    def eligible(pair):
        # Insist on a cleaner boundary than the general contact retry.
        if rf.shared(*pair.proposals) > .05:
            return False
        matches, _ = rf.match(bounds, pair.proposals, workflow.settings, faces_for(image))
        if len(matches) != 2:
            return False
        return all(inside(matches[i].mask, core).all() and not inside(matches[1-i].mask, core).any()
                   for i, core in enumerate(cores))

    pair = rotation.search(workflow, image, ref, report, eligible=eligible, reserve=2)
    allowance = budget(image, workflow.settings)
    if pair is None or not allowance.admit('rf_limb_pose', 2):
        return
    matches, _ = rf.match(bounds, pair.proposals, workflow.settings, faces_for(image))
    row = trial(workflow, image, bounds, allowance, pair)
    if not supported(row, [matches[0], matches[1]], workflow.settings):
        return
    revised = row[3]
    if not all(r.get('overlap_mask') and 'first_pass_pixels' in r for r in revised) or conflicts(revised):
        return
    # The new pose must not hide a conflict by losing the original limb.
    masks = list(_masks(revised))
    for hit in report['conflicts']:
        i, j = hit['owner'], hit['joint']
        xy = np.asarray(records[i]['first_pass_pixels'])
        samples = np.linspace(xy[PARENT[j]], xy[j], 9)
        mask, origin = masks[i]
        if inside(mask, samples-origin).sum() < 7:
            return
    return row


def verify(workflow, image, bounds, row):
    if len(row) < 4 or len(row[3]) != 2:
        return row
    records = row[3]
    if not all(r.get('mask_valid') and r.get('overlap_mask') and r.get('separated')
               and 'first_pass_pixels' in r and 'rf_pose' in r for r in records):
        return row
    hits = conflicts(records)
    if not hits:
        return row
    report = dict(conflicts=hits, result='unresolved')
    if workflow.settings.get('rf_seg_rotation_retry'):
        revised = _replace(workflow, image, bounds, records, report)
        if revised is not None:
            row = revised
            report['result'] = 'recovered'
    allowance = budget(image, workflow.settings)
    for record in row[3]:
        record['rf_limb_check'] = report
        record['retry_budget'] = dict(remaining=allowance.remaining,
                                      used=dict(allowance.used), skipped=dict(allowance.skipped))
        if report['result'] == 'unresolved':
            record['separated'] = False
            record.pop('encoder_mask', None)
    return row
