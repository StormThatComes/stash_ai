"""Optional Sapiens v1 pose, using verified public Meta TorchScript exports."""
from . import sapiens_pose_registry as registry


def asset(config):
    from .sapiensid_assets import _require_download
    from .sapiensid_downloads import install
    from .sapiensid_loading import local_path
    from .sapiensid_v1 import verify_checkpoint
    settings = config.data['sapiensid']['pose']
    model = registry.MODELS[settings['sapiens_variant']]
    value = settings['sapiens_directory']
    directory = (local_path(config, value) if value else config.model_dir / 'sapiens_pose' /
                 settings['sapiens_variant'] / model['revision'])
    path = directory / model['filename']
    if not path.exists():
        _require_download(config, path)
        url = f"https://huggingface.co/{model['repository']}/resolve/{model['revision']}/{model['filename']}"
        install(url, path, model['size'], model['sha256'])
    return verify_checkpoint(path, expected_size=model['size'], expected_sha256=model['sha256'])


def load(config, device):
    try:
        import cv2
        import torch
    except ImportError as error:
        raise RuntimeError('Sapiens Pose requires PyTorch and OpenCV; install requirements-cpu.txt or requirements-gpu.txt '
                           'for the selected runtime.') from error
    from .inference_precision import validate
    precision = config.data['execution'].get('sapiens_precision', 'fp32')
    validate(device, precision)
    # TorchScript is executable model code: only the exact pinned, hash-checked
    # upstream export is admitted. Remap saved CUDA tensors before moving it.
    model = torch.jit.load(str(asset(config)), map_location='cpu').float().eval()
    compact_head = config.data['execution'].get('sapiens_coco17_head', False)
    if compact_head:
        from .sapiens_pose_head import compact
        model = compact(model)
    model = model.to(device)
    from .pose_crop_policy import CropPolicy
    return SapiensPose(model, device=device, first_pass=CropPolicy.from_settings(config.data['sapiensid']['pose']),
        batch_size=config.data['sapiensid']['pose']['sapiens_batch_size'], precision=precision, compact_head=compact_head,
        device_decode=config.data['execution'].get('sapiens_device_decode', False))


class SapiensPose:
    def __init__(self, model, *, device, batch_size, precision='fp32', device_decode=False, compact_head=False, first_pass=None):
        from .adaptive_gpu import Batches
        self.batches = Batches(batch_size, 'Sapiens Pose')
        self.first_pass = first_pass
        self.compact_head = compact_head
        self.precision = precision
        self.device_decode = device_decode and str(device).split(':')[0] == 'cuda'
        self.model, self.device, self.batch_size = model, device, batch_size

    def resident_modules(self):
        return (self.model,)

    def predict(self, image, bounds):
        return self.predict_many([(image, bounds)])[0]

    def predict_many(self, frames):
        """Bound crop/heatmap memory by people per batch, including across cues."""
        import numpy as np
        import torch
        frames = list(frames)
        result, jobs = [], []
        for frame, (image, bounds) in enumerate(frames):
            result.append((np.empty((len(bounds), 17, 2), dtype=np.float32),
                           np.empty((len(bounds), 17), dtype=np.float32)))
            if not len(bounds):
                continue
            boxes = np.asarray(bounds, dtype=np.float32)
            if (boxes.shape != (len(bounds), 4) or not np.isfinite(boxes).all()
                    or np.any(boxes[:, 2:] <= boxes[:, :2])):
                raise ValueError('Sapiens Pose requires finite, non-empty person boxes.')
            jobs.extend((frame, index, box) for index, box in enumerate(boxes))
        from .sapiens_pose_geometry import prepared_batches
        from contextlib import closing
        from .pose_crop_policy import active_policy
        prepared = prepared_batches(frames, jobs, self.batches.maximum, first_pass=active_policy(self.first_pass),
                                    prefetch=str(self.device).split(':')[0] == 'cuda')
        with torch.inference_mode(), closing(prepared):
            for batch, host, geometry in prepared:
                def infer(indices):
                    part = slice(indices.start, indices.stop)
                    return self._infer(host[part], geometry[part])
                decoded = self.batches.run(range(len(batch)), infer, self.device)
                for (frame, index, _), (points, scores) in zip(batch, decoded):
                    result[frame][0][index] = points
                    result[frame][1][index] = scores
        return result

    def _infer(self, pixels, crops):
        import torch
        from .inference_precision import autocast
        from .profiling import count, pipeline_cuda_timing, pipeline_timing
        from .sapiens_pose_decode import decode_batch

        host = torch.from_numpy(pixels)
        with pipeline_timing('sapiens_pose_upload'), pipeline_cuda_timing('sapiens_pose_upload', self.device):
            inputs = host.to(self.device)
        with pipeline_timing('sapiens_pose_forward'), pipeline_cuda_timing('sapiens_pose_forward', self.device):
            with autocast(self.device, self.precision):
                output = self.model(inputs)
        width, height = registry.HEATMAP_SIZE
        channels = 17 if self.compact_head else 308
        if not isinstance(output, torch.Tensor) or output.shape != (len(crops), channels, height, width):
            raise ValueError('Sapiens Pose returned an invalid Goliath heatmap shape.')
        # CUDA work submitted by the forward can surface as a host wait here.
        with pipeline_timing('sapiens_pose_select_maps'):
            maps = (output if self.compact_head else output[:, registry.COCO17_INDICES]).detach().float()
            del inputs, output
        from .pose_box_crop import mask_padding
        with pipeline_timing('sapiens_pose_mask_padding'):
            maps = mask_padding(maps, [layout for layout, _, _ in crops])
        result = decode_batch(maps, crops, self.device_decode)
        for (layout, _, _), (points, scores) in zip(crops, result):
            if layout is not None:
                layout.retain(points, scores)
        count('sapiens_pose_batches')
        count('sapiens_pose_people', len(crops))
        return result
