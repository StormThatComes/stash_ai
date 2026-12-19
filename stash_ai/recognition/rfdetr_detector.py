"""Verified RF-DETR-XL person boxes for the shared top-down pose pipeline."""
from contextlib import ExitStack
from importlib.metadata import version, PackageNotFoundError
from types import SimpleNamespace

from . import rfdetr_registry as registry
from .rfdetr_logging import backbone_diagnostics


def assets(config):
    from .sapiensid_assets import _require_download
    from .sapiensid_downloads import install
    from .sapiensid_loading import local_path
    from .sapiensid_v1 import verify_checkpoint
    selected = config.data['sapiensid']['pose'].get('rfdetr_directory', '')
    directory = (local_path(config, selected) if selected else
                 config.model_dir / 'rfdetr_xl' / registry.SHA256)
    path = directory / registry.NAME
    if not path.exists():
        _require_download(config, path)
        install(registry.URL, path, registry.SIZE, registry.SHA256)
    verify_checkpoint(path, expected_size=registry.SIZE, expected_sha256=registry.SHA256)
    return path


def load(config):
    hint = ('RF-DETR-XL requires rfdetr==' + registry.VERSION + ' and rfdetr-plus==' + registry.PLUS_VERSION +
            '; install requirements-cpu.txt or requirements-gpu.txt in the existing CPU/GPU environment.')
    try:
        if version('rfdetr') != registry.VERSION or version('rfdetr-plus') != registry.PLUS_VERSION:
            raise RuntimeError(hint)
        from rfdetr_plus.models.detection import RFDETRXLargeConfig
        from rfdetr.models import build_model_from_config
        import torch
        from torchvision.ops import nms
    except (ImportError, PackageNotFoundError) as error:
        raise RuntimeError(hint) from error
    from .sapiensid_inference import load_verified_weights, resolve_device
    device = resolve_device(config.data['models']['device'])
    from .inference_precision import validate
    precision=config.data['execution'].get('rfdetr_precision','fp32')
    validate(device,precision)
    path = assets(config)
    # The builder constructs architecture only. A non-null pretrain_weights
    # disables backbone downloads; our verified loader owns all weight I/O.
    architecture = RFDETRXLargeConfig(pretrain_weights=str(path.resolve()), num_classes=90, device='cpu')
    with backbone_diagnostics('RF-DETR-XL', patch_size=architecture.patch_size):
        model = build_model_from_config(architecture)
    # Recent upstream detection models generate an empty keypoint-schema buffer,
    # absent from the original XL checkpoint. It carries no learned parameters.
    mask = model._kp_active_mask
    if not isinstance(mask, torch.Tensor) or tuple(mask.shape) != (0, 0):
        raise ValueError('RF-DETR-XL requires the pinned detection-only architecture.')
    model.register_buffer('_kp_active_mask', mask, persistent=False)
    load_verified_weights(model, path, expected_size=registry.SIZE, expected_sha256=registry.SHA256)
    return RFDETRDetector(model.float().to(device).eval(), device=device,
                          batch_size=config.data['sapiensid']['pose']['batch_size'],precision=precision,
                          contact_max_iou=config.data['sapiensid']['pose']['deduplication']['contact_max_iou'],
                          reserve=config.data['sapiensid']['pose']['deduplication']['enabled']
                              and config.data['sapiensid']['pose']['backend'] == 'pmpose')


class RFDETRDetector:
    """Person-only result tensors in original-image coordinates, on the CPU."""
    task = 'detect'

    def __init__(self, model, *, device, batch_size,precision='fp32', reserve=False, contact_max_iou=.94):
        self.reserve = reserve
        self.contact_max_iou=contact_max_iou
        from .inference_precision import validate
        validate(device,precision)
        self.precision=precision
        self.model, self.device, self.batch_size = model, device, batch_size
        from .adaptive_gpu import Batches
        self.batches=Batches(batch_size,'RF-DETR')

    def resident_modules(self):return [self.model]

    def predict(self, source, *, conf, iou, max_det, device=None, verbose=False, nms=True, retry_score=None, contact_retry=False):
        import torch
        images = source if isinstance(source, list) else [source]
        def calculate(batch):
            outputs=self._forward([image for _,image in batch])
            return self._decode(outputs,[image.size for _,image in batch],conf,iou,max_det,nms,
                                retry_score=retry_score, contact_retry=contact_retry, frame_offset=batch[0][0], reserve=self.reserve, contact_max_iou=self.contact_max_iou)
        with torch.inference_mode():
            return self.batches.run(list(enumerate(images)),calculate,self.device)

    def _forward(self, batch):
        import torch
        from torchvision.transforms import functional as transforms
        from .gpu_transfers import to_device
        with ExitStack() as stack:
            rgb = [image if image.mode == 'RGB' else stack.enter_context(image.convert('RGB')) for image in batch]
            # Match the pinned upstream predict(): RGB /255, bilinear square
            # resize without antialiasing, then ImageNet normalization.
            if len({image.size for image in rgb})==1:
                # One transfer for the usual fixed-size VTT frames. Resize stays
                # on the original device with identical interpolation settings.
                if torch.device(self.device).type == 'cuda':
                    pixels = torch.stack([transforms.pil_to_tensor(image) for image in rgb])
                    inputs = to_device(pixels,self.device).to(torch.get_default_dtype()).div_(255)
                else:
                    inputs = to_device(torch.stack([transforms.to_tensor(image) for image in rgb]), self.device)
                inputs=transforms.resize(inputs,[registry.RESOLUTION,registry.RESOLUTION],antialias=False)
            else:
                inputs = torch.stack([transforms.resize(to_device(transforms.to_tensor(image),self.device),
                    [registry.RESOLUTION, registry.RESOLUTION], antialias=False) for image in rgb])
            inputs = transforms.normalize(inputs, registry.MEAN, registry.STD)
            from .inference_precision import autocast
            with autocast(self.device,self.precision):
                return self.model(inputs.float())

    @staticmethod
    def _decode(outputs, sizes, threshold, iou, maximum, suppress, *, frame_offset=0, reserve=False, contact_max_iou=.94, retry_score=None, contact_retry=False):
        import torch
        from torchvision.ops import nms
        logits = outputs['pred_logits'].detach().float()
        boxes = outputs['pred_boxes'].detach().float()
        if (logits.ndim != 3 or logits.shape[0] != len(sizes) or logits.shape[2] != 91
                or boxes.shape != (*logits.shape[:2], 4)):
            raise ValueError('RF-DETR-XL returned malformed COCO91 detection shapes: '
                             f'logits={tuple(logits.shape)}, boxes={tuple(boxes.shape)}; '
                             f'input_frame_offset={frame_offset}.')
        for name, values in (('logits', logits), ('pred_boxes', boxes)):
            invalid = ~torch.isfinite(values)
            if invalid.any():
                frame, query, component = invalid.nonzero()[0].tolist()
                raise ValueError(f'RF-DETR-XL returned non-finite {name}; input_frame={frame_offset+frame}, '
                                 f'query={query}, component={component} (zero-based).')
        # Select the person channel before any top-k limit: other classes and
        # the same query's alternative labels cannot consume the people budget.
        # Compact on the inference device. Keep final sorting and NMS on CPU
        # to preserve stable query order for equal scores.
        person_logits = logits[..., registry.PERSON_LABEL]
        # Keep a floating-point margin at the threshold. Final CPU sigmoid,
        # geometry, stable ties and NMS use the original scalar contract.
        possible = (person_logits.sigmoid() >= (retry_score or threshold) - 8*torch.finfo(torch.float32).eps)
        frames, queries = possible.nonzero(as_tuple=True)
        packed = torch.cat((boxes[frames, queries], person_logits[frames, queries, None]), dim=1).cpu()
        frames = frames.cpu()
        results = []
        for index, (width, height) in enumerate(sizes):
            candidates = packed[frames == index]
            raw, confidence = candidates[:, :4], candidates[:, 4].sigmoid()
            valid = (raw[:, 2:] > 0).all(dim=1)
            corners = torch.cat((raw[:, :2] - raw[:, 2:] / 2, raw[:, :2] + raw[:, 2:] / 2), dim=1)
            box = corners * torch.tensor([width, height, width, height])
            box[:, 0::2].clamp_(0, width)
            box[:, 1::2].clamp_(0, height)
            keep = valid & (confidence > threshold) & (box[:, 2:] > box[:, :2]).all(dim=1)
            if retry_score:
                weak = (valid & (confidence > retry_score) & (confidence <= threshold)
                        & (box[:, 2:] > box[:, :2]).all(dim=1))
                weak_box, weak_score = box[weak], confidence[weak]
            box, confidence = box[keep], confidence[keep]
            order = torch.argsort(confidence, descending=True, stable=True)
            box, confidence = box[order], confidence[order]
            selected = nms(box, confidence, iou)[:maximum] if suppress else slice(None, maximum)
            parents = None
            if reserve and suppress and iou < contact_max_iou and 0 < len(selected) < maximum:
                from torchvision.ops import box_iou
                extra = nms(box, confidence, contact_max_iou)
                extra = extra[~torch.isin(extra, selected)]
                if len(extra):
                    overlaps = box_iou(box[extra], box[selected])
                    values, closest = overlaps.max(dim=1)
                    used, pending = set(), []
                    for idx, parent, overlap in zip(extra.tolist(), closest.tolist(), values.tolist()):
                        if parent not in used and iou < overlap < contact_max_iou:
                            pending.append((idx, parent))
                            used.add(parent)
                            if len(pending) + len(selected) == maximum:
                                break
                    if pending:
                        parents = torch.tensor([-1]*len(selected) + [p for _,p in pending])
                        selected = torch.cat((selected, selected.new_tensor([idx for idx,_ in pending])))
            box, confidence = box[selected], confidence[selected]
            # Do not let a low-scoring primary displace a strong contact reserve.
            if retry_score and (contact_retry or len(box) < 2) and len(box) < maximum:
                take = torch.argsort(weak_score, descending=True, stable=True)[:maximum-len(box)]
                box = torch.cat((box, weak_box[take]))
                confidence = torch.cat((confidence, weak_score[take]))
            results.append(SimpleNamespace(boxes=SimpleNamespace(xyxy=box, conf=confidence),
                                           reserve_parents=parents))
        return results
