"""Top-down CIGPose-L. Decode paired SimCC vectors on the inference device."""
import numpy as np

from . import cigpose_registry as registry
from .profiling import pipeline_cuda_timing, pipeline_timing


def assets(config):
    from .sapiensid_assets import _require_download
    from .sapiensid_downloads import install
    from .sapiensid_loading import local_path
    folder = config.data['sapiensid']['pose']['cigpose_directory']
    directory = (local_path(config, folder) if folder else
                 config.model_dir / 'cigpose_l' / registry.SOURCE_REVISION)
    path = directory / registry.NAME
    if not path.exists():
        _require_download(config, path)
        install(registry.URL, path, registry.SIZE, registry.SHA256, label='CIGPose-L')
    return path


def load(config, device):
    import torch
    from .cigpose_network import CIGPoseL
    from .inference_precision import validate
    from .pmpose_pose import checkpoint_globals
    from .pose_crop_policy import CropPolicy
    from .sapiensid_inference import load_verified_weights
    settings = config.data['sapiensid']['pose']
    precision = config.data['execution'].get('cigpose_precision', 'fp32')
    validate(device, precision)
    path = assets(config)
    model = CIGPoseL()
    with torch.serialization.safe_globals(checkpoint_globals()):
        load_verified_weights(model, path, expected_size=registry.SIZE, expected_sha256=registry.SHA256)
    return CIGPose(model.float().to(device).eval(), device=device, precision=precision,
                   batch_size=settings['cigpose_batch_size'], first_pass=CropPolicy.from_settings(settings))


def _context_crop(rgb, box, destination):
    """MMPose TopdownAffine with 1.25 padding and no UDP endpoint correction."""
    import cv2
    size = np.asarray(registry.INPUT_SIZE, dtype=np.float32)
    center = (box[:2] + box[2:]) * .5
    step = np.max((box[2:] - box[:2]) * 1.25 / size)
    origin = center - size * step * .5
    matrix = np.array([[1., 0., -origin[0]], [0., 1., -origin[1]]]) / step
    cv2.warpAffine(rgb, matrix, registry.INPUT_SIZE, dst=destination, flags=cv2.INTER_LINEAR)
    return origin, step


def _prepare(frames, batch, policy):
    from .pose_box_crop import padding_rgb
    from .sapiens_pose_geometry import rgb_pixels
    width, height = registry.INPUT_SIZE
    pixels = np.empty((len(batch), height, width, 3), dtype=np.uint8)
    geometry = []
    last = None
    for target, (frame, _, box) in zip(pixels, batch):
        image = frames[frame][0]
        if frame != last:
            rgb = rgb_pixels(image)
            last = frame
        if policy is None:
            origin, step = _context_crop(rgb, box, target)
            layout = None
        else:
            layout = policy.box_crop(box, image.size, registry.INPUT_SIZE)
            layout.pixels(rgb, padding_rgb(policy, registry.MEAN), destination=target)
            # Undo OpenCV resize in pixel-centre coordinates, including letterbox offsets.
            low, high = np.asarray(layout.bounds[:2]), np.asarray(layout.bounds[2:])
            step = (high - low) / layout.extent
            origin = low + (.5 - np.asarray(layout.offset)) * step - .5
        geometry.append((origin, step, layout))
    inputs = pixels.astype(np.float32)
    inputs -= np.asarray(registry.MEAN, np.float32)
    inputs /= np.asarray(registry.STD, np.float32)
    return inputs.transpose(0, 3, 1, 2), geometry


def _decode(output, geometry):
    """Average corresponding view logits, then decode two bins per input pixel."""
    import torch
    count = len(geometry)
    if (not isinstance(output, (tuple, list)) or len(output) != 2 or
            any(not isinstance(v, torch.Tensor) or v.shape != (count * 2, 17, size * 2)
                for v, size in zip(output, registry.INPUT_SIZE))):
        raise ValueError('CIGPose-L requires two COCO17 SimCC outputs.')
    windows = None
    if geometry[0][2] is not None:
        # Keep bins inside the actual pixel footprint. Padding must never win an argmax.
        windows = torch.as_tensor(np.asarray([(layout.offset, layout.extent) for _, _, layout in geometry]),
                                  device=output[0].device)
    coords, strengths = [], []
    for axis, vector in enumerate(output):
        normal, mirror = vector.float().chunk(2)
        mirror = mirror[:, registry.FLIP]
        values = (normal + (mirror.flip(-1) if axis == 0 else mirror)) * .5
        finite = torch.isfinite(values).all(dim=-1)
        if windows is not None:
            start = 2 * windows[:, 0, axis, None] - 1
            end = start + 2 * windows[:, 1, axis, None]
            bins = torch.arange(values.size(-1), device=values.device)
            valid = (bins >= start) & (bins < end)
            values = values.masked_fill(~valid[:, None, :], -torch.inf)
        peak, index = values.max(dim=-1)
        coords.append(index.float() * .5)
        strengths.append(peak.masked_fill(~finite, torch.nan))
    # MMPose scores use the lower axis peak. Clamp to the shared [0, 1] contract.
    scores = torch.minimum(*strengths).clamp(0, 1)
    decoded = torch.stack([*coords, scores], dim=-1).cpu().numpy()
    if not np.isfinite(decoded).all():
        raise ValueError('CIGPose-L returned non-finite SimCC values.')
    result = []
    for row, (origin, step, layout) in zip(decoded, geometry):
        points, scores = row[:, :2], row[:, 2]
        points[:] = origin + points * step
        points[scores <= 0] = -1
        if layout is not None:
            layout.retain(points, scores)
        result.append((points, scores))
    return result


class CIGPose:
    def __init__(self, model, *, device, batch_size, first_pass, precision='fp32'):
        from .adaptive_gpu import Batches
        self.model, self.device, self.precision = model, device, precision
        self.batch_size, self.first_pass = batch_size, first_pass
        self.batches = Batches(batch_size, 'CIGPose')

    def resident_modules(self):
        return [self.model]

    def predict(self, image, bounds):
        return self.predict_many([(image, bounds)])[0]

    def predict_many(self, frames):
        import torch
        from .gpu_transfers import to_device
        from .inference_precision import autocast
        from .pose_crop_policy import active_policy
        frames = list(frames)
        policy = active_policy(self.first_pass)
        jobs, results = [], []
        for frame, (_, bounds) in enumerate(frames):
            count = len(bounds)
            results.append((np.empty((count, 17, 2), np.float32), np.empty((count, 17), np.float32)))
            if count:
                boxes = np.asarray(bounds, dtype=np.float32)
                if (boxes.shape != (count, 4) or not np.isfinite(boxes).all()
                        or np.any(boxes[:, 2:] <= boxes[:, :2])):
                    raise ValueError('CIGPose-L requires finite, non-empty person boxes.')
                jobs.extend((frame, i, box) for i, box in enumerate(boxes))

        def infer(batch):
            with pipeline_timing('cigpose_prepare'):
                crops, geometry = _prepare(frames, batch, policy)
                inputs = to_device(torch.from_numpy(crops), self.device)
            with autocast(self.device, self.precision), pipeline_cuda_timing('cigpose_forward', self.device):
                output = self.model(torch.cat((inputs, inputs.flip(-1))))
            with pipeline_timing('cigpose_decode'):
                return _decode(output, geometry)

        with torch.inference_mode():
            predictions = self.batches.run(jobs, infer, self.device)
        for (frame, i, _), (points, scores) in zip(jobs, predictions):
            results[frame][0][i], results[frame][1][i] = points, scores
        return results
