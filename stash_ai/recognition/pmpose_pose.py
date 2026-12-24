"""Optional bbox-only PMPose adapter with separate OKS/presence/visibility."""
from .profiling import pipeline_stage, pipeline_timing, pipeline_bind
from . import pmpose_registry as registry


def assets(config):
    from .sapiensid_assets import _require_download
    from .sapiensid_downloads import install
    from .sapiensid_loading import local_path
    settings = config.data['sapiensid']['pose']
    spec = registry.selected(settings)
    value = settings['pmpose_directory']
    directory = local_path(config, value) if value else config.model_dir / f'pmpose_{spec.variant}' / registry.REVISION
    path = directory / spec.name
    if not path.exists():
        _require_download(config, path)
        install(spec.url, path, spec.size, spec.sha256)
    return path  # Hash and deserialize the same descriptor in load_verified_weights.


class _TrainingHistory:
    """Inert container for checkpoint metadata; no upstream code is imported."""


def _history_attribute(obj, name):
    # The pinned checkpoint pickles four HistoryBuffer methods in training
    # metadata. Never allow unrestricted getattr during deserialization.
    if obj is not _TrainingHistory or name not in ('min', 'max', 'current', 'mean'):
        raise ValueError('Unexpected OpenMMLab training metadata attribute.')
    return None


def checkpoint_globals():
    """Restricted metadata shared by the pinned PMPose and CIGPose checkpoints."""
    import numpy as np
    from numpy._core import multiarray
    allowed = [(multiarray._reconstruct, 'numpy.core.multiarray._reconstruct'),
               (multiarray.scalar, 'numpy.core.multiarray.scalar'), np.ndarray, np.dtype,
               *(type(np.dtype(t)) for t in ('float32', 'float64', 'uint8', 'int64')),
               (_TrainingHistory, 'mmengine.logging.history_buffer.HistoryBuffer'),
               (_history_attribute, 'builtins.getattr')]
    return allowed


def load(config, device):
    from .resident_models import BatchedPoseStage, current
    if current() is None:return _pipeline(_load_model(config,device),config,device)
    # A miss in downstream refinement need not reload weights for a cached raw pass.
    pose = BatchedPoseStage('pmpose_raw', lambda: _load_model(config, device), device,
                            batch_size=config.data['sapiensid']['pose']['pmpose_batch_size'])
    pose.supports_masked_batches=True
    pose.supports_rival_mask=True
    return _pipeline(pose,config,device)


def _load_model(config, device):
    from .inference_precision import validate
    validate(device,config.data['execution']['pmpose_precision'])
    try:
        import cv2
        import numpy as np
        import torch
    except ImportError as error:
        raise RuntimeError('PMPose requires PyTorch, NumPy and OpenCV in the CPU/GPU environment.') from error
    from .pmpose_network import PMPoseNetwork
    from .sapiensid_inference import load_verified_weights
    path = assets(config)
    spec = registry.selected(config.data['sapiensid']['pose'])
    model = PMPoseNetwork(spec)
    # Restricted weights-only loading of this hash-pinned training checkpoint.
    # NumPy arrays and inert HistoryBuffer metadata are discarded by the loader.
    allowed = checkpoint_globals()
    with torch.serialization.safe_globals(allowed):
        load_verified_weights(model, path, expected_size=spec.size, expected_sha256=spec.sha256)
    # Keep upstream error tensors through strict loading only. Forward never
    # reads this training head. Exclude it from both GPU and parked weights.
    if hasattr(getattr(model, 'head', None), 'error_layers'):
        model.head.error_layers = None
    model = model.float().to(device).eval()
    from .pose_crop_policy import CropPolicy
    settings = config.data['sapiensid']['pose']
    pose = PMPose(model, device=device, first_pass=CropPolicy.from_settings(settings),
                  batch_size=settings['pmpose_batch_size'],
                  fused_flip=config.data['execution']['pmpose_fused_flip'],
                  precision=config.data['execution']['pmpose_precision'],
                  check_flip=settings['refinement']['enabled'])
    return pose


def _pipeline(pose, config, device):
    """Assemble optional stages around one shared first-pass pose estimator."""
    from .cached_pose import RawPMPose
    settings = config.data['sapiensid']['pose'].get('refinement', {})
    from .inference_cache import current
    if current() is not None:
        from .pose_crop_policy import CropPolicy
        options = config.data['sapiensid']['pose']
        pose = RawPMPose(pose, device, variant=registry.selected(options).variant,
                         first_pass=CropPolicy.from_settings(options),
                         precision=config.data['execution']['pmpose_precision'], check_flip=settings.get('enabled', False))
    refined = None
    if settings.get('enabled', False):
        from .sam_pose2seg import load as load_segmenter
        from .pose_refinement import RefinedPMPose
        from .resident_models import current as model_pool, MaskStage
        segmenter=(MaskStage('pmpose_segmenter',lambda:load_segmenter(config,device),device,config)
                   if model_pool() is not None else load_segmenter(config,device))
        pose_settings = config.data['sapiensid']['pose']
        refined = RefinedPMPose(pose,segmenter,settings,
            joint_quality=dict(min_keypoint_score=pose_settings['keypoint_score_threshold'],
                               min_presence=pose_settings['pmpose_presence_threshold']),
            frame_batch_size=config.data['execution']['sam_frame_batch_size'],
            queue_bytes=config.data['execution']['refinement_queue_bytes'])
    deduplication = config.data['sapiensid']['pose'].get('deduplication', {})
    if deduplication.get('enabled', False):
        from .pose_deduplication import DeduplicatedPMPose
        pipeline = DeduplicatedPMPose(pose, deduplication, refined)
    else:
        pipeline = refined or pose
    from .rf_workflow import wrap as mask_first
    return mask_first(pipeline, refined, config, device)


class PMPose:
    supports_masked_batches = True
    supports_rival_mask = True
    def __init__(self, model, *, device, batch_size, fused_flip=True, precision='fp32', check_flip=False, first_pass=None):
        from .adaptive_gpu import Batches
        self.model, self.device, self.batch_size = model, device, batch_size
        self.batches=Batches(batch_size,'PMPose')
        from .inference_precision import validate
        validate(device,precision)
        self.first_pass = first_pass
        self.fused_flip=fused_flip
        self.check_flip = check_flip
        self.precision=precision

    def resident_modules(self):return [self.model]

    def predict(self, image, bounds, masks=None):
        return self.predict_many([(image, bounds, masks)])[0]

    def predict_many(self, frames):
        import numpy as np
        import torch
        from .pmpose_geometry import prepare, decode, normalize
        frames = list(frames)
        result, jobs = [], []
        for frame, item in enumerate(frames):
            image, bounds = item[:2]
            masks = item[2] if len(item) == 3 else None
            if masks is not None and len(masks) != len(bounds):
                raise ValueError('PMPose requires exactly one mask per person box.')
            count = len(bounds)
            result.append((np.empty((count, 17, 2), dtype=np.float32),
                           np.empty((count, 17), dtype=np.float32),
                           {key: np.empty((count, 17), dtype=np.float32) for key in (('presence', 'visibility', 'flip_agreement','alt_x','alt_y','alt_strength')
                                       if self.check_flip else ('presence', 'visibility'))}))
            if not count:
                continue
            boxes = np.asarray(bounds, dtype=np.float32)
            if boxes.shape != (count, 4) or not np.isfinite(boxes).all() or np.any(boxes[:, 2:] <= boxes[:, :2]):
                raise ValueError('PMPose requires finite, non-empty person boxes.')
            jobs.extend((frame, index, box, None if masks is None else masks[index])
                        for index, box in enumerate(boxes))
        from contextlib import nullcontext
        from concurrent.futures import ThreadPoolExecutor
        from .gpu_transfers import to_device
        cuda=str(self.device).split(':')[0]=='cuda'

        from .pose_crop_policy import active_policy
        from .pose_box_crop import mask_padding, padding_rgb
        policy = active_policy(self.first_pass)

        @pipeline_stage('pmpose_prepare')
        def prepare_batch(batch):
            prepared = []
            for job in batch:
                frame, _, box, mask = job
                image = frames[frame][0]
                layout = None
                if policy is None or mask is not None:
                    crop, center, scale = prepare(image, box, mask)
                else:
                    layout = policy.box_crop(box, image.size, registry.INPUT_SIZE)
                    with image.convert('RGB') as rgb:
                        pixels = layout.pixels(np.asarray(rgb), padding_rgb(policy, registry.MEAN))
                    crop = normalize(pixels)
                    center, scale = layout.geometry()
                prepared.append((job, (crop, center, scale, layout)))
            return prepared

        @pipeline_stage('pmpose_inference')
        def infer(prepared):
            inputs=to_device(torch.from_numpy(np.stack([crop for _,(crop,_,_,_) in prepared])),self.device)
            if self.fused_flip:
                doubled=self._forward(torch.cat((inputs,inputs.flip(-1))))
                output=[v[:len(inputs)] for v in doubled]
                flipped=[v[len(inputs):] for v in doubled]
            else:
                output=self._forward(inputs);flipped=self._forward(inputs.flip(-1))
            values=[(a+(b[:,registry.FLIP].flip(-1) if i==0 else b[:,registry.FLIP]))*.5
                    for i,(a,b) in enumerate(zip(output,flipped))]
            _, centers, scales, layouts = zip(*(geometry for _, geometry in prepared))
            centers, scales = np.stack(centers), np.stack(scales)
            values[0] = mask_padding(values[0], layouts)
            if cuda:
                from .pmpose_decode_batch import decode_batch
                points=decode_batch(values[0],centers,scales)
            else:
                points=[decode(h,c,s) for h,c,s in zip(values[0].cpu().numpy(),centers,scales)]
            with pipeline_timing('pmpose_probability_readback'):
                scores,presence,visibility=torch.stack(values[1:]).cpu().numpy()
            extras = []
            if self.check_flip:
                # Compare peak locations after restoring anatomical labels and image orientation.
                maps = mask_padding(output[0], layouts)
                mirrored = mask_padding(flipped[0][:, registry.FLIP].flip(-1), layouts)
                width, height = maps.shape[-1], maps.shape[-2]
                a, b = maps.flatten(2).argmax(-1), mirrored.flatten(2).argmax(-1)
                dx, dy = ((a % width)-(b % width))/width, ((a // width)-(b // width))/height
                extras.append((1 - torch.hypot(dx, dy) / .20).clamp(0,1).cpu().numpy())
                # Keep one distinct local maximum, expressed in source-image units.
                heat = torch.maximum(maps,mirrored)
                primary = heat.flatten(2).argmax(-1)[...,None,None]
                yy,xx = torch.meshgrid(torch.arange(height,device=heat.device),
                                        torch.arange(width,device=heat.device),indexing='ij')
                away = (xx-primary%width)**2 + (yy-primary//width)**2 >= 16
                peaks = heat == torch.nn.functional.max_pool2d(heat,3,1,1)
                strength,index = heat.masked_fill(~(away & peaks),0).flatten(2).max(-1)
                ratio = (strength/heat.flatten(2).amax(-1).clamp_min(1e-12)).cpu().numpy()
                indices = index.cpu().numpy()
                source = np.stack((indices%width/(width-1),indices//width/(height-1)),axis=-1)
                source = (source-.5)*scales[:,None,:]+centers[:,None,:]
                for i, layout in enumerate(layouts):
                    if layout is not None:
                        layout.retain(source[i], ratio[i])
                sizes = np.array([frames[job[0]][0].size for job,_ in prepared])[:,None,:]
                normalized = source / sizes
                ratio *= ((normalized>=0)&(normalized<1)).all(axis=-1)
                normalized = normalized.clip(0,1)
                extras.extend((normalized[:,:,0],normalized[:,:,1],ratio))
            for i, layout in enumerate(layouts):
                if layout is not None:
                    layout.retain(points[i], scores[i])
                    missing = scores[i] <= 0
                    presence[i, missing] = visibility[i, missing] = 0
            return list(zip(points,scores,presence,visibility,*extras))

        # A single future owns at most one additional batch of CPU crops.
        if not jobs:return result
        with torch.inference_mode(), (ThreadPoolExecutor(max_workers=1) if cuda else nullcontext()) as pool:
            position=0;pending=None
            while position<len(jobs):
                batch=jobs[position:position+self.batches.maximum] if pending is None else queued
                if pending is None:
                    prepared=prepare_batch(batch)
                else:
                    with pipeline_timing('pmpose_prepare_wait'):
                        prepared=pending.result()
                position+=len(batch)
                queued=jobs[position:position+self.batches.maximum]
                pending=pool.submit(pipeline_bind(prepare_batch),queued) if pool is not None and queued else None
                outputs=self.batches.run(prepared,infer,self.device)
                for ((frame,index,_,_),_), (points,scores,presence,visibility,*extra) in zip(prepared,outputs):
                    if extra:
                        for name, value in zip(('flip_agreement','alt_x','alt_y','alt_strength'),extra):
                            result[frame][2][name][index] = value
                    result[frame][0][index]=points;result[frame][1][index]=scores
                    result[frame][2]['presence'][index]=presence;result[frame][2]['visibility'][index]=visibility
        return result

    def _forward(self, inputs):
        import torch
        from .inference_precision import autocast
        from .profiling import pipeline_cuda_timing,pipeline_count
        with autocast(self.device,self.precision), pipeline_timing('pmpose_forward_host'), pipeline_cuda_timing('pmpose_forward',self.device):
            output = self.model(inputs)
        pipeline_count('pmpose_'+self.precision+'_forwards')
        shapes = ((len(inputs), 17, 64, 48),) + ((len(inputs), 17),) * 3
        if (not isinstance(output, (tuple, list)) or len(output) != 4 or
                any(not isinstance(v, torch.Tensor) or tuple(v.shape) != shape
                    for v, shape in zip(output, shapes))):
            raise ValueError('PMPose returned malformed heatmaps or probabilities.')
        # One scalar readback validates every output, including both flip views.
        with pipeline_timing('pmpose_output_validation'):
            with pipeline_timing('pmpose_validation_submit'), pipeline_cuda_timing('pmpose_validation_reduce', self.device):
                valid = torch.stack([(torch.isfinite(v) & (v >= 0) & (v <= 1)).all() for v in output]).all()
            # This existing host read can also wait for queued forward work.
            with pipeline_timing('pmpose_validation_readback'):
                if not bool(valid):
                    raise ValueError('PMPose returned malformed/non-finite heatmaps or probabilities.')
        return [value.float() for value in output]
