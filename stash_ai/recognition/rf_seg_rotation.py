"""Look for a consistent pair in a different orientation of the source frame."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from PIL import Image

from . import rf_instances as rf
from .profiling import pipeline_count
from .refinement_budget import budget

ANGLES = (90, 180, 270)


@dataclass
class Pair:
    angle: int
    proposals: tuple
    iou: float
    rank: float
    roi: list | None = None


def oriented(workflow, image, angle):
    """Keep query IDs local to one inference. Restore both binary and soft planes."""
    from .rf_workflow import extract
    if angle not in ANGLES:
        raise ValueError('Invalid RF segmentation angle.')
    with image.transpose(getattr(Image.Transpose, f'ROTATE_{angle}')) as view:
        pool = extract(workflow, view, None)

    def restore(plane):
        if plane is None:
            return None
        return np.ascontiguousarray(np.rot90(plane, -(angle // 90)))

    return [rf.Proposal(p.query, restore(p.mask), p.score, restore(p.probability)) for p in pool]


def reference(pool, settings):
    if not pool:
        return None
    minimum = max(1, settings['min_island_pixels'], .2 * max(p.mask.sum() for p in pool))
    support = np.zeros_like(pool[0].mask)
    for proposal in pool:
        if proposal.mask.sum() >= minimum:
            support |= proposal.mask
    if support.any():
        return support, minimum


def pairs(pool, ref, angle):
    """Require both a real split and preservation of the original foreground."""
    support, minimum = ref
    substantial = [p for p in pool if p.mask.sum() >= minimum]
    for a, b in combinations(substantial, 2):
        if rf.shared(a, b) > .15:
            continue
        union = a.mask | b.mask
        iou = float((support & union).sum() / (support | union).sum())
        if iou >= .75:
            yield Pair(angle, (a, b), iou, iou * min(a.score, b.score))


def search(workflow, image, ref, report, *, eligible=None, reserve=0):
    allowance = budget(image, workflow.settings)
    best = None
    report['views'] = []
    for angle in ANGLES:
        if allowance.remaining <= reserve or not allowance.admit('rf_seg_rotation'):
            report['limited'] = True
            break
        pool = oriented(workflow, image, angle)
        options = pairs(pool, ref, angle)
        candidate = max((p for p in options if eligible is None or eligible(p)),
                        key=lambda p: p.rank, default=None)
        from . import detection_phases as phases
        if phases.active(image) is not None:
            phases.rf_pool(image, angle, pool,
                           {p.query for p in candidate.proposals} if candidate else set(),
                           description=f'pair rank={candidate.rank:.3f}' if candidate else 'no eligible pair')
        report['views'].append(dict(angle=angle, count=len(pool),
                                    rank=candidate.rank if candidate else None))
        if candidate and (best is None or candidate.rank > best.rank):
            best = candidate
    if best:
        report.update(angle=best.angle, support_iou=best.iou,
                      queries=[int(p.query) for p in best.proposals])
    return best


def retry_contact(state, evidence):
    """Prefer a complete ordinary match, including any successful local retry."""
    from .prompt_recovery import faces_for
    if len(state.matches) >= 2 or state.local_rois or state.roi:
        return
    ref = reference(state.pool, state.settings)
    if ref is None:
        return
    report = {}
    for trace in state.trace:
        trace['seg_rotation'] = report

    def assign(pair):
        matches, margins = rf.match(state.bounds, pair.proposals, state.settings,
                                    faces_for(state.image), evidence)
        return rf.separate(matches), margins

    pair = search(state.workflow, state.image, ref, report,
                  eligible=lambda p: len(assign(p)[0]) == 2)
    if pair:
        state.pool = list(pair.proposals)
        state.matches, state.margins = assign(pair)
        state.seg_angle = pair.angle
        pipeline_count('rf_seg_rotation_matched')
