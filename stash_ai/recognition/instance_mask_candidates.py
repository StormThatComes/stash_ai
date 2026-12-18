"""Bounded instance selection after the shared mask cleanup and admission gates."""
import numpy as np

from .mask_cleanup import inside


def select_instances(source, assess, positive, negative, *, limit=3, rerank=None):
    """Inspect every proposal, retaining only the best few full-frame masks.

    `assess` supplies the same cleanup, geometry and pose-ownership checks used
    for prompted masks. Stable model query IDs survive ranking and pair choice
    so retained-mask replay does not need the other people's geometry.
    """
    review = getattr(source, 'review_instance', None)
    retained = []
    count = 0
    for instance, variant in source.iter_instances():
        count += 1
        rank, mask, box, reason, edits = assess(variant)
        if reason is None:
            # Even a zero coverage threshold cannot associate an unrelated
            # detector instance. Never join instances to satisfy pose prompts.
            if not inside(mask, positive).any():
                reason = 'missing_prompt_support'
            elif inside(mask, negative).any():
                reason = 'negative_prompt_in_mask'
        rank = (reason is None, *rank[1:])
        edits = dict(edits, mask_instance=int(instance))
        if rerank is not None:
            rank = rerank(instance, mask, rank, edits)
        if review is not None:
            review(instance, variant, reason)
        assessment = (rank, mask, box, reason, edits)
        retained.append((variant, assessment))
        retained.sort(key=lambda item: item[1][0], reverse=True)
        del retained[limit:]
    if not retained:
        variant = (np.zeros(source.size[::-1], dtype=bool), 0.)
        rank, mask, box, _, edits = assess(variant)
        retained.append((variant, (rank, mask, box, 'no_person_instances', edits)))
    if rerank is not None:
        rerank.report(retained[0][1][4], count)
    return [item[0] for item in retained], [item[1] for item in retained], count
