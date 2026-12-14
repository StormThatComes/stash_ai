"""One RF-DETR-Seg forward per admitted mask-first window."""
from .adaptive_gpu import Batches
from .profiling import pipeline_cuda_timing, pipeline_timing
from .rf_instances import Proposal


def prime(states):
    """Prepare full images only. ROI retries still depend on the assignment."""
    from contextlib import nullcontext
    from .rfdetr_masks import RFDETRMasks
    from .resident_models import Stage
    if len(states) < 2:
        return
    owner = states[0].workflow.refined
    source = getattr(owner, 'segmenter', None)
    # Custom frame adapters and recorded test proposals own their state.
    lazy = isinstance(source, Stage)
    if not lazy and (type(source) is not RFDETRMasks or not callable(source.model)):
        return
    limit = states[0].settings['rf_max_instances']

    def calculate(images):
        with source.borrow() if lazy else nullcontext(source) as adapter:
            if type(adapter) is not RFDETRMasks or not callable(adapter.model):
                from .rf_instances import proposals as read_instances
                pools = []
                for image in images:
                    with adapter.frame(image) as decoder:
                        pools.append(read_instances(decoder, image.size, None, limit))
                return pools
            if not hasattr(adapter, '_rf_batches'):
                adapter._rf_batches = Batches(owner.frame_batch_size, 'RF-DETR Seg')
            with pipeline_timing('rf_mask_extraction'):
                return adapter._rf_batches.run(images, lambda group: forward(adapter, group, limit), adapter.device)
    images = [state.image for state in states]
    provider = getattr(source, 'cached_proposals', None)
    proposals = provider(images, calculate, limit=limit) if provider else calculate(images)
    for state, pool in zip(states, proposals, strict=True):
        state.initial_pool = pool


def forward(source, images, limit):
    import torch
    from torchvision.transforms import functional as T
    from .inference_precision import autocast

    def prepare(image):
        with image.convert('RGB') as rgb:
            pixels = T.to_tensor(rgb).to(source.device)
        pixels = T.resize(pixels, [source.resolution, source.resolution], antialias=False)
        return T.normalize(pixels, [.485, .456, .406], [.229, .224, .225])

    with torch.inference_mode(), autocast(source.device, source.precision), pipeline_timing('rf_seg_total'):
        with pipeline_timing('rf_seg_prepare'):
            inputs = torch.stack([prepare(image) for image in images])
        with pipeline_timing('rf_seg_forward'), pipeline_cuda_timing('rf_seg_forward', source.device):
            output = source.model(inputs)
        with pipeline_timing('rf_seg_postprocess'):
            logits, masks = output['pred_logits'], output['pred_masks']
            if (logits.ndim != 3 or logits.shape[0] != len(images) or logits.shape[2] != 91
                    or masks.ndim != 4 or masks.shape[:2] != logits.shape[:2]
                    or min(masks.shape[-2:]) < 1
                    or not bool(torch.isfinite(logits).all() & torch.isfinite(masks).all())):
                raise ValueError('RF-DETR-Seg returned malformed masks or class scores.')
            # One small transfer per batch. Stable score ordering preserves query
            # indices on ties, including when a high-scoring mask is empty.
            scores = logits[:, :, 1].float().sigmoid().cpu().numpy()
            return [_proposals(planes, row, image.size, source, limit)
                    for planes, row, image in zip(masks, scores, images, strict=True)]


def _proposals(planes, scores, size, source, limit):
    import numpy as np
    import torch
    import torch.nn.functional as F

    order = np.flatnonzero(scores >= source.threshold)
    order = order[np.argsort(-scores[order], kind='stable')]
    pixels = size[0] * size[1]
    # The scalar adapter retains up to 16 MiB of soft planes, including
    # slots occupied by empty masks. Bound each floating-point tile too.
    plane_budget = 16 * 1024**2
    soft = plane_budget // pixels if source.settings['rf_soft_masks'] else 0
    step = max(1, min(limit, plane_budget // (pixels * 4)))
    proposals = []
    for pos in range(0, len(order), step):
        ids = order[pos:pos + step]
        index = torch.as_tensor(ids, dtype=torch.long, device=planes.device)
        tile = F.interpolate(planes.index_select(0, index)[:, None].float(),
                             size=size[::-1], mode='bilinear', align_corners=False)[:, 0]
        binary = (tile > 0).cpu().numpy()
        count = min(len(ids), max(0, soft - pos))
        probabilities = (tile[:count].sigmoid() * 255).round().byte().cpu().numpy() if count else ()
        for offset, query in enumerate(ids):
            if binary[offset].any():
                # Do not let one surviving plane keep a whole tile alive.
                probability = probabilities[offset].copy() if offset < count else None
                proposals.append(Proposal(int(query), binary[offset].copy(), float(scores[query]), probability))
                if len(proposals) == limit:
                    return proposals
    return proposals
