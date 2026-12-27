"""Person instance masks from RF-DETR-Seg Large, associated by pose prompts."""
from importlib.metadata import version
from .mask_backends import FrameSegmenter
from .rfdetr_logging import backbone_diagnostics

VERSION = '1.11.2'
NAME = 'rf-detr-seg-large.pt'
URL = 'https://repo.roboflow.com/rfdetr/rf-detr-seg-l-ft.pth'
SIZE = 145055866
SHA256 = 'ca7b7c630ba22496067cc4f034c4e70c8e47fd7adcea04c3a49aa8c1755cbe6b'


MODELS = {
    'rfdetr_seg_large': ('RFDETRSegLargeConfig', 504, NAME, URL, SIZE, SHA256),
    'rfdetr_seg_xlarge': ('RFDETRSegXLargeConfig', 624, 'rf-detr-seg-xlarge.pt',
        'https://repo.roboflow.com/rfdetr/rf-detr-seg-xl-ft.pth', 152713150,
        '77d67f2b8033fbb25e23f29c22c02a8f677b3939687e9a1a5fdde3765f33f423'),
    'rfdetr_seg_2xlarge': ('RFDETRSeg2XLargeConfig', 768, 'rf-detr-seg-xxlarge.pt',
        'https://repo.roboflow.com/rfdetr/rf-detr-seg-2xl-ft.pth', 154851262,
        'f6e06ac5ebafd3f9f6f01c55a7f53b8785a1697037063a6adeb737c4c6ce4838'),
}


def load(config, device):
    try:
        from rfdetr import config as architectures
        from rfdetr.models import build_model_from_config
        if version('rfdetr') != VERSION:
            raise ImportError('Unsupported rfdetr version')
    except ImportError as error:
        raise RuntimeError('RF-DETR-Seg requires rfdetr==' + VERSION + '; install the CPU/GPU requirements.') from error
    from .mask_backends import checkpoint
    from .sapiensid_inference import load_verified_weights
    backend = config.data['sapiensid']['pose']['refinement']['backend']
    constructor, _, name, url, size, digest = MODELS[backend]
    path = checkpoint(config, backend, digest, name, url, size, digest)
    # Published Large weights contain 300 queries (3900 with group_detr=13),
    # while rfdetr 1.11.2's constructor defaults to 200. Match the checkpoint.
    architecture = getattr(architectures, constructor)(pretrain_weights=str(path.resolve()), num_classes=90, num_queries=300, num_select=300, device='cpu')
    with backbone_diagnostics('RF-DETR-Seg', patch_size=architecture.patch_size):
        model = build_model_from_config(architecture)
    # Detection/segmentation checkpoints predate the optional keypoint buffer.
    if hasattr(model, '_kp_active_mask'):
        if tuple(model._kp_active_mask.shape) != (0, 0):
            raise ValueError('RF-DETR-Seg requires the COCO segmentation architecture.')
        model.register_buffer('_kp_active_mask', model._kp_active_mask, persistent=False)
    load_verified_weights(model, path, expected_size=size, expected_sha256=digest)
    return RFDETRMasks(model.float().to(device).eval(), device, config.data['execution']['sam_precision'],
                       config.data['sapiensid']['pose']['refinement']['min_mask_score'],
                       settings=config.data['sapiensid']['pose']['refinement'])


class RFDETRMasks(FrameSegmenter):
    encode_stage = 'rf_seg_total'

    def __init__(self, model, device, precision, threshold, *, settings=None):
        super().__init__(model, device, precision)
        from .pose_refinement_config import defaults
        self.settings = dict(defaults() if settings is None else settings, min_mask_score=threshold)
        self.threshold = threshold
        self.resolution = MODELS.get(self.settings.get('backend'), MODELS['rfdetr_seg_large'])[1]
        self.probabilities = {}
        self.masks = self.scores = self.instance_ids = None

    def clear(self):
        super().clear()
        self.probabilities.clear()
        self.masks = self.scores = self.instance_ids = None

    def cached_proposals(self, images, calculate, *, limit, roi=None):
        from .rf_proposal_cache import resolve
        if type(self) is not RFDETRMasks or not callable(self.model):
            return calculate(images)
        return resolve(self, images, calculate, limit=limit, roi=roi)

    def encode(self, image):
        handoff = getattr(image, '_rf_handoff', None)
        if handoff is not None and handoff.take(image, self):
            return
        replay = None if self.settings.get('rf_mask_first') else getattr(image, '_tuner_mask_replay', None)
        if replay is not None and replay.encoded is not None and replay.encoded[0] is self:
            _, self.instance_ids, self.scores, self.masks = replay.encoded
            return
        import numpy as np
        import torch
        import torch.nn.functional as F
        from torchvision.transforms import functional as T
        from .profiling import pipeline_timing, pipeline_cuda_timing
        with pipeline_timing('rf_seg_prepare'):
            with image.convert('RGB') as rgb:
                pixels = T.to_tensor(rgb).to(self.device)
            pixels = T.resize(pixels, [self.resolution, self.resolution], antialias=False)
            pixels = T.normalize(pixels, [.485, .456, .406], [.229, .224, .225])
        with pipeline_timing('rf_seg_forward'), pipeline_cuda_timing('rf_seg_forward',self.device):
            output = self.model(pixels[None])
        with pipeline_timing('rf_seg_postprocess'):
            logits, masks = output['pred_logits'], output['pred_masks']
            if (logits.ndim != 3 or logits.shape[0] != 1 or logits.shape[2] != 91
                    or masks.ndim != 4 or masks.shape[:2] != logits.shape[:2]
                    or not torch.isfinite(logits).all() or not torch.isfinite(masks).all()):
                raise ValueError('RF-DETR-Seg returned malformed masks or class scores.')
            scores = logits[0, :, 1].float().sigmoid()  # COCO sparse class ID 1: person
            indices = torch.nonzero(scores >= self.threshold).flatten()
            indices = indices[torch.argsort(scores[indices], descending=True, stable=True)]
            self.instance_ids = indices.cpu().tolist()
            self.scores = scores[indices].cpu().numpy()
            # Keep packed masks on the CPU, resize one plane at a time to avoid an
            # N-person full-resolution floating point allocation on the GPU.
            self.masks = []
            soft = self.settings.get('rf_mask_first') and self.settings.get('rf_soft_masks')
            for query, index in zip(self.instance_ids, indices):
                plane = F.interpolate(masks[0, index][None, None].float(), size=self.size[::-1],
                                     mode='bilinear', align_corners=False)[0, 0]
                self.masks.append(np.packbits((plane > 0).cpu().numpy(), axis=None))
                if soft and (len(self.probabilities)+1)*plane.numel() <= 16*1024**2:
                    self.probabilities[query] = (plane.sigmoid()*255).round().byte().cpu().numpy()

        if handoff is not None:
            handoff.put(image, self)
        if replay is not None and sum(bits.nbytes for bits in self.masks) <= 16 * 1024**2:
            replay.encoded = self, self.instance_ids, self.scores, self.masks

    def iter_instances(self):
        if self.masks is None:
            raise RuntimeError('RF-DETR-Seg requires an active image context.')
        ids = self.instance_ids if self.instance_ids is not None else range(len(self.masks))
        for index, instance in enumerate(ids):
            yield instance, self._instance(index)

    def _instance(self, index):
        import numpy as np
        mask = np.unpackbits(self.masks[index], count=self.size[0]*self.size[1]).reshape(self.size[::-1])
        return self.checked(mask[None], [self.scores[index]])[0]

    def predict_instance(self, instance):
        """Replay the selected query, independent of confidence/ranking order."""
        if self.masks is None:
            raise RuntimeError('RF-DETR-Seg requires an active image context.')
        ids = self.instance_ids if self.instance_ids is not None else range(len(self.masks))
        if type(instance) is not int or instance not in ids:
            return None
        return self._instance(ids.index(instance))

    def options(self, positive, negative, multi):
        """Standalone prompts; refinement uses iter_instances with full context."""
        import numpy as np
        from .mask_candidates import check_mask
        from .mask_cleanup import inside
        from .instance_mask_candidates import select_instances
        if self.size is None:
            raise RuntimeError('RF-DETR-Seg requires an active image context.')
        def assess(variant):
            raw, score = variant
            mask, box, reason = check_mask(raw, score, positive, negative,
                [0, 0, *self.size], self.settings, self.size)
            target = raw if mask is None else mask
            rank = (reason is None, -int(inside(target, negative).sum()),
                    int(inside(target, positive).sum()), score)
            return rank, mask, box, reason, {}
        _, assessed, _ = select_instances(self, assess, positive, negative, limit=3 if multi else 1)
        accepted = [(mask, rank[-1]) for rank, mask, _, reason, _ in assessed if reason is None]
        return accepted or [(np.zeros(self.size[::-1], dtype=bool), 0.)]
