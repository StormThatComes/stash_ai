"""One local RGB encoding, with independent SAM 3D Body mask decisions."""
from contextlib import contextmanager
import numpy as np


def encode(backbone, image, ray, batch):
    memo = batch.get('_stash_encoder')
    if memo is None:
        return backbone(image, extra_embed=ray)
    if 'features' not in memo:
        memo['features'] = backbone(image, extra_embed=ray)
    return memo['features']


def unpack(output):
    fields = ('pred_keypoints_2d', 'pred_vertices', 'pred_cam_t', 'focal_length')
    arrays = {key: output['mhr'][key].detach().float().cpu().numpy() for key in fields}
    return [dict(zip(fields, row)) for row in zip(*arrays.values(), strict=True)]


class Passes:
    def __init__(self, model, batch):
        self.model, self.batch = model, batch
        self.scores = batch['mask_score']

    def run(self, conditioned):
        import torch
        # A zero confidence selects Meta's learned no-mask embedding. An
        # all-zero pixel mask at confidence one is a different instruction.
        self.batch['mask_score'] = self.scores if conditioned else torch.zeros_like(self.scores)
        from .contact_profile import forward
        with forward('sam3d', getattr(self.scores, 'device', None)):
            return self.model.forward_step(self.batch, decoder_type='body')


@contextmanager
def shared(mesh, image, boxes, masks):
    """Match the pinned estimator's body path. No persistent GPU feature cache."""
    import torch
    from _stash_body3d.sam_3d_body.sam_3d_body_estimator import prepare_batch, recursive_to
    from .sam_3d_body_notices import torchscript_notices

    estimator = mesh.estimator
    mesh.options(image, boxes, masks)
    with image.convert('RGB') as frame, torch.cuda.device(mesh.device), torch.inference_mode(), torchscript_notices():
        rgb = np.array(frame)
        planes = None if masks is None else masks[..., None]
        scores = None if masks is None else np.ones(len(boxes), np.float32)
        data = prepare_batch(rgb, estimator.transform, np.asarray(boxes, np.float32), planes, scores)
        batch = recursive_to(data, mesh.device)
        estimator.model._initialize_batch(batch)
        if estimator.fov_estimator is not None:
            batch['cam_int'] = estimator.fov_estimator.get_cam_intrinsics(rgb).to(batch['img']).clone()
        batch['_stash_encoder'] = {}
        try:
            yield Passes(estimator.model, batch)
        finally:
            batch.pop('_stash_encoder', None)
