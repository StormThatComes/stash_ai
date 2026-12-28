"""Use measured pose evidence to revisit RF proposals after the conditioned pass."""
import numpy as np

from . import rf_instances as rf
from .mask_cleanup import inside
from .prompt_recovery import faces_for


def splits(pool, box, settings, xy, core, heads):
    """Certify alternatives only with a full core and a substantial independent peer."""
    if (not any(k < 5 for k in core) or not any(k in core for k in (5, 6))
            or not any(k in core for k in (11, 12))):
        return []
    l, t, r, b = box
    minimum = max(1, settings['min_island_pixels'], .1 * (r-l) * (b-t))
    strong = [p for p in pool if p.score >= settings['min_mask_score']
              and p.mask[t:b, l:r].sum() >= max(minimum, settings['rf_min_coverage'] * p.area())]
    own = xy[list(core)]
    others = [p for p in strong if not inside(p.mask, own).any()]
    result = []
    for candidate in strong:
        if not inside(candidate.mask, own).all():
            continue
        if heads and sum(bool(candidate.mask[y, x]) for x, y, _ in heads) != 1:
            continue
        peers = [p for p in others if rf.shared(p, candidate) <= .15]
        if peers and all(candidate.mask[y, x] or any(p.mask[y, x] for p in peers) for x, y, _ in heads):
            result.append(candidate)
    return result


def other_heads(image, own_head):
    """Do not count duplicate face detections or an unassociated single face."""
    if not len(own_head):
        return []
    x, y = np.median(own_head, axis=0)
    faces = [f.box for f in faces_for(image)]
    owners = [(l+w/2, t+h/2, min(w,h)) for l,t,w,h in faces if l <= x < l+w and t <= y < t+h]
    if len(owners) != 1:
        return []
    u, v, size = owners[0]
    return [(l+w/2, t+h/2) for l,t,w,h in faces
            if np.hypot(l+w/2-u, t+h/2-v) >= max(4, .7*max(size, min(w,h)))]


class Ranker:
    def __init__(self, state, index, own, head, peers):
        self.trace = state.trace[index]
        self.own = own
        self.peers = peers
        self.heads = other_heads(state.image, head)
        self.separate = state.trace[index].get('separate_queries', ())
        self.original = getattr(state.matches.get(index), 'query', None)

    def report(self, selected, count):
        query = selected.get('mask_instance')
        self.trace['ranking'] = dict(
            considered=count, original=self.original, selected=query,
            changed=bool(self.original != query) if None not in (query, self.original) else None,
            peer_signal=bool(self.peers), face_signal=bool(self.heads), split_signal=bool(self.separate),
            core_points=len(self.own), core_hits=selected.get('rf_core_hits'),
            spill=selected.get('rf_spill'))

    def __call__(self, query, mask, rank, edits):
        # Admission always wins. Preserve reliable core support before looking
        # at foreign occupants, then compare remaining joint coverage and score.
        if mask is None:
            return (False, 0, 0, *rank[1:-1], query == self.original, rank[-1])
        core = int(inside(mask, self.own).sum())
        spill = int(inside(mask, self.heads).any() or
                    any(inside(mask, points).sum() >= 2 for points in self.peers) or
                    (bool(self.separate) and query not in self.separate))
        edits.update(rf_spill=spill, rf_core_hits=core)
        return (rank[0], core, -spill, *rank[1:-1], query == self.original, rank[-1])


def prepare(state, points, cores):
    """Keep local crops isolated and leave geometric-only seeds with their original query."""
    state.rankers = {}
    if len(state.pool) < 2:
        for index in state.indices:
            state.trace[index]['rerank_skip'] = 'single_or_empty_pool'
        return
    local = getattr(state, 'local_rois', {})
    for i, index in enumerate(state.indices):
        if index in local or index not in state.active or len(cores[i]) < 2:
            state.trace[index]['rerank_skip'] = ('local_query' if index in local else
                'inactive' if index not in state.active else 'insufficient_core')
            continue
        own = points[i, cores[i]]
        head = points[i, [k for k in cores[i] if k < 5]]
        peers = [points[j, ks] for j, ks in enumerate(cores) if j != i and len(ks) >= 2]
        state.rankers[index] = Ranker(state, index, own, head, peers)
        # A box assignment can be reversed after a pose rotation. Release only
        # a demonstrably misplaced reservation before either person is scored.
        target = state.matches.get(index)
        if (target is not None and state.trace[index].get('contact_split') != 'exclusive_pose'
                and not inside(target.mask, own).any()
                and any(inside(target.mask, peer).sum() >= 2 for peer in peers)):
            del state.matches[index]
            state.trace[index]['released_query'] = int(target.query)
