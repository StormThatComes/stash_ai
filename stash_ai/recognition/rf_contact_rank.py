"""Rank a pair in both assignments, including support and spill along measured bones."""
import numpy as np

from .mask_cleanup import inside
from .prompt_recovery import eligible
from .rf_pose_risk import BONES


def _support(own, other, xy, valid):
    core = [k for k in (0, 5, 6, 11, 12) if valid[k]]
    measured = xy[valid]
    if not len(measured):
        return 0., 0, 0
    links = [np.linspace(xy[a], xy[b], 7) for a, b in BONES if valid[a] and valid[b]]
    samples = np.vstack(links) if links else measured
    theirs = inside(other, samples)
    ours = inside(own, samples)
    exclusive = int((inside(own, xy[core]) & ~inside(other, xy[core])).sum())
    return float((ours & ~theirs).mean() - (theirs & ~ours).mean()), exclusive, int(inside(own, measured).sum())


def rank(pair, row, replaced, settings, report, parts=None):
    from .rf_contact_parts import penalty
    cost = sum(penalty(p.mask, parts) for p in pair.proposals)
    a, b = pair.proposals
    valid = eligible(*row[:3], [r['bounds'] for r in row[3]], settings)[0]
    records = row[3]
    hints = records[replaced[0]].get('rf_pose', {}).get('rtmo_rivals', ())
    best = None
    for first, second in ((a, b), (b, a)):
        support, cores, joints = [], 0, 0
        for i, own, peer in zip(replaced, (first, second), (second, first)):
            quality, count, hits = _support(own.mask, peer.mask, row[0][i], valid[i])
            cores += count
            joints += hits
            support.append(quality)
        rival = 0.
        if hints:
            pts = np.asarray(hints[0]['points'])
            rival = float(inside(second.mask, pts).mean() - inside(first.mask, pts).mean())
        # Preserve central anchors before trading off ambiguous peripheral evidence.
        value = (cores, min(support), sum(support) + rival - .25 * cost, joints, pair.rank)
        if best is None or value > best:
            best, order = value, (first, second)
    pair.proposals = order
    report.setdefault('ranked', []).append(dict(angle=pair.angle, score=round(pair.rank, 4),
        part_penalty=cost, core_hits=best[0], weakest_chain=round(best[1], 4), support=round(best[2], 4),
        joints=best[3], queries=[int(p.query) for p in order]))
    return best


def preserves(previous, revised, replaced, settings, report=None):
    """A split must preserve the measured union and each established person's core."""
    from .rf_limb_guard import _masks
    if not all(r.get('overlap_mask') for r in revised[3]):
        return False
    masks = list(_masks(revised[3]))
    valid = eligible(*previous[:3], [r['bounds'] for r in previous[3]], settings)[0]
    for slot, i in enumerate(replaced):
        record = previous[3][i]
        if not record.get('overlap_mask') or not record.get('mask_valid'):
            continue
        old, offset = next(_masks([record]))
        xy = previous[0][i]
        before = valid[i] & inside(old, xy-offset)
        x, y = [inside(m, xy-shift) for m, shift in masks]
        if np.any(before & ~(x | y)):
            return False
        if len(replaced) == 2 and record.get('separated'):
            keys = [0,1,2,5,6,11,12]
            missing = before & ~(x, y)[slot]
            lost = [k for k in keys if missing[k]]
            if report is not None:
                report.setdefault('owner_regions', []).append(dict(
                    owner=i, before=int(before[keys].sum()), lost=lost))
            if lost:
                return False
        core = before[[0,5,6,11,12]]
        if core.any() and (core & (x, y)[slot][[0,5,6,11,12]]).sum() < min(2, core.sum()):
            return False
    return True


def improves(previous, revised, replaced, settings, report):
    """Compare both outcomes on the same measurements for an already separated pair."""
    from .rf_limb_guard import _masks
    if len(replaced) != 2:
        return True
    prior = [previous[3][i] for i in replaced]
    if not all(r.get('mask_valid') and r.get('overlap_mask') for r in prior):
        return True
    valid = eligible(*previous[:3], [r['bounds'] for r in previous[3]], settings)[0]
    old = list(_masks(prior))
    new = list(_masks(revised[3]))
    before = after = 0

    def coverage(masks, slot, points):
        own, origin = masks[slot]
        peer, offset = masks[1-slot]
        return inside(own, points-origin) & ~inside(peer, points-offset)

    for slot, i in enumerate(replaced):
        xy = previous[0][i]
        joints = xy[valid[i]]
        if (coverage(old, slot, joints) & ~coverage(new, slot, joints)).any():
            report['dropped_owner_joint'] = i
            return False
        local_before,local_after = before,after
        for a, b in BONES:
            if valid[i, a] and valid[i, b]:
                points = np.linspace(xy[a], xy[b], 7)
                before += int(coverage(old, slot, points).sum())
                after += int(coverage(new, slot, points).sum())
        retained, proposed = before-local_before, after-local_after
        report.setdefault('owner_support', []).append(dict(owner=i, before=retained, after=proposed))
        if proposed < retained:
            report['dropped_owner_support'] = i
            return False
    report.update(previous_support=before, proposed_support=after)
    return after > before
