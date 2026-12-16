"""Verified RF-DETR Keypoint Preview, used only as independent COCO17 evidence."""

from importlib.metadata import version

import numpy as np

from .profiling import pipeline_stage

NAME = 'rf-detr-keypoint-preview-xlarge.pth'
URL = 'https://storage.googleapis.com/rfdetr/' + NAME
SIZE = 163696618
SHA256 = '2b70ddf51d2b9e026b340030c7d9bd2cdca2532d081ec16fce8d1695b0ce6d98'


def load(config, device):
    from .rfdetr_logging import backbone_diagnostics
    from .rfdetr_masks import VERSION
    from .sapiensid_assets import _require_download
    from .sapiensid_downloads import install
    from .sapiensid_inference import load_verified_weights

    if version('rfdetr') != VERSION:
        raise RuntimeError('RF-DETR Keypoint Preview requires rfdetr==' + VERSION)
    from rfdetr.config import RFDETRKeypointPreviewConfig
    from rfdetr.models import build_model_from_config

    path = config.model_dir / 'rfdetr_keypoint' / SHA256 / NAME
    if not path.exists():
        _require_download(config, path)
        install(URL, path, SIZE, SHA256)
    cfg = RFDETRKeypointPreviewConfig(
        pretrain_weights=str(path.resolve()), num_classes=1, num_keypoints_per_class=[0, 17], device='cpu'
    )
    with backbone_diagnostics('RF-DETR Keypoint Preview', patch_size=cfg.patch_size):
        model = build_model_from_config(cfg)

    # 1.11.2 GroupPose no longer consumes the preview's standalone projection.
    # Only the four exact obsolete tensors in the pinned file may be discarded.
    def legacy_projection(module, state, *args):
        for suffix in ('0.weight', '0.bias', '2.weight', '2.bias'):
            del state['keypoint_head.keypoint_proj.' + suffix]

    hook = model.register_load_state_dict_pre_hook(legacy_projection)
    try:
        load_verified_weights(model, path, expected_size=SIZE, expected_sha256=SHA256)
    finally:
        hook.remove()
    return model.float().to(device).eval()


@pipeline_stage('rf_keypoint_verification')
def predict(model, image, device, minimum):
    import torch
    from torchvision.transforms import functional as T

    with torch.inference_mode(), image.convert('RGB') as rgb:
        pixels = T.resize(T.to_tensor(rgb).to(device), [576, 576], antialias=False)
        pixels = T.normalize(pixels, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        out = model(pixels[None])
        logits, raw = out['pred_logits'], out['pred_keypoints']
        if (
            logits.shape != (1, 100, 2)
            or raw.shape != (1, 100, 34, 8)
            or not torch.isfinite(logits).all()
            or not torch.isfinite(raw).all()
        ):
            raise ValueError('Malformed RF-DETR Keypoint Preview output.')
        # COCO person is class slot 1, each slot occupies 17 padded entries.
        people = logits[0, :, 1].sigmoid() >= minimum
        joints = raw[0, people, 17:]
        points = joints[..., :2].cpu().numpy() * np.asarray(image.size)
        scores = joints[..., 2].sigmoid().cpu().numpy()
        return np.where((scores >= minimum)[..., None], points, -1.0), scores
