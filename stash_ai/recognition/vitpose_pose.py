"""Optional top-down COCO17 refinement of YOLO person boxes with ViTPose++ Large."""
import json

from . import vitpose_registry as registry


def assets(config):
    from .sapiensid_assets import _require_download
    from .sapiensid_downloads import install
    from .sapiensid_loading import local_path
    from .sapiensid_v1 import verify_checkpoint
    value = config.data['sapiensid']['pose']['vitpose_directory']
    directory = (local_path(config, value) if value else
                 config.model_dir / 'vitpose_plus_large' / registry.REVISION)
    for name, (size, checksum) in registry.ASSETS.items():
        path = directory / name
        if not path.exists():
            _require_download(config, path)
            install(registry.BASE_URL + name, path, size, checksum)
        # Verify existing files too; never silently replace a different model.
        verify_checkpoint(path, expected_size=size, expected_sha256=checksum)
    return directory


def batch_size(settings):
    return settings.get('vitpose_batch_size', settings['batch_size'])


def load(config, device):
    from .inference_precision import validate
    precision=config.data['execution'].get('vitpose_precision','fp32')
    device_decode = config.data['execution'].get('vitpose_device_decode',False)
    validate(device,precision)
    # Transformers imports these conditionally, then uses them unconditionally
    # during affine crops/heatmap decoding. Check before downloading any assets.
    try:
        import scipy.linalg
        import scipy.ndimage
    except ImportError as error:
        raise RuntimeError('ViTPose++ Large requires SciPy for image preprocessing and pose decoding; '
                           'install requirements-cpu.txt or requirements-gpu.txt in the CPU/GPU environment.') from error
    try:
        from transformers import VitPoseConfig, VitPoseImageProcessor, VitPoseForPoseEstimation
    except ImportError as error:
        raise RuntimeError('ViTPose++ Large requires transformers>=4.49; '
                           'install requirements-cpu.txt or requirements-gpu.txt in the CPU/GPU environment.') from error
    from .sapiensid_loading import checked_bytes
    directory = assets(config)
    def document(name):
        return json.loads(checked_bytes(directory / name, registry.ASSETS[name][1], limit=131072))
    processor = VitPoseImageProcessor.from_dict(document('preprocessor_config.json'))
    model_config = VitPoseConfig.from_dict(document('config.json'))
    model, loading = VitPoseForPoseEstimation.from_pretrained(
        str(directory), config=model_config, local_files_only=True,
        use_safetensors=True, trust_remote_code=False, output_loading_info=True)
    if any(loading.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
        raise ValueError('ViTPose++ checkpoint does not match the Transformers architecture; '
                         'install requirements-cpu.txt or requirements-gpu.txt in the CPU/GPU environment.')
    model = model.float().to(device).eval()
    settings = config.data['sapiensid']['pose']
    from .pose_crop_policy import CropPolicy
    return ViTPoseLarge(model, processor, device=device, first_pass=CropPolicy.from_settings(settings),
                        batch_size=batch_size(settings),precision=precision,device_decode=device_decode)


class ViTPoseLarge:
    """Preserve box order and image coordinates; bound work by people per batch."""

    def __init__(self, model, processor, *, device, batch_size,precision='fp32',device_decode=False,first_pass=None):
        self.device_decode = device_decode and str(device).split(':')[0] == 'cuda'
        from .inference_precision import validate
        validate(device,precision)
        self.first_pass = first_pass
        self.precision=precision
        self.model, self.processor = model, processor
        self.device, self.batch_size = device, batch_size
        self._preparer=self._decoder=None
        self.closed=False
        from .adaptive_gpu import Batches
        from .gpu_transfers import Transfers
        self.batches=Batches(batch_size,'ViTPose');self.transfers=Transfers(device)

    def predict(self, image, bounds):
        return self.predict_many([(image, bounds)])[0]

    def predict_many(self, frames):
        """Batch people across frames without changing their image coordinates."""
        import numpy as np
        import torch
        if self.closed:raise RuntimeError('ViTPose adapter is closed.')
        from .pose_crop_policy import active_policy
        from .pose_box_crop import BoxCrop, mask_padding, padding_rgb
        from .sapiens_pose_geometry import rgb_pixels
        from .vitpose_decode import decode_letterboxes
        policy = active_policy(self.first_pass)
        layouts = {}
        result, jobs = [], []
        for frame, (image, bounds) in enumerate(frames):
            count = len(bounds)
            result.append((np.empty((count,17,2), dtype=np.float32), np.empty((count,17), dtype=np.float32)))
            if not count:continue
            boxes = np.asarray(bounds,dtype=np.float32).copy()
            if boxes.shape != (count,4) or not np.isfinite(boxes).all() or np.any(boxes[:,2:]<=boxes[:,:2]):
                raise ValueError('ViTPose requires finite, non-empty person boxes.')
            if policy is not None:
                size = self.processor.size['width'], self.processor.size['height']
                for i, box in enumerate(boxes):
                    layouts[frame, i] = BoxCrop.build(box, image.size, size, policy.resize)
            boxes[:,2:] -= boxes[:,:2]
            jobs.extend((frame, index, box) for index,box in enumerate(boxes))
        from concurrent.futures import ThreadPoolExecutor
        from types import SimpleNamespace
        overlap = str(self.device).split(':')[0] in ('cuda','mps','xpu')
        def apply(batch, decoded):
            xy,confidence,labels=decoded
            for offset,(frame,index,_) in enumerate(batch):
                order=np.argsort(labels[offset])
                result[frame][0][index]=xy[offset,order]
                result[frame][1][index]=np.clip(confidence[offset,order],0.,1.)
                if policy is not None:
                    layouts[frame, index].retain(result[frame][0][index], result[frame][1][index])
        # At most one decode runs alongside the next inference. Only CPU-owned
        # heatmaps cross threads; the model and all device transfers stay here.
        pending=preparing=None
        if overlap and jobs and self._decoder is None:
            self._decoder=ThreadPoolExecutor(max_workers=1,thread_name_prefix='recognition-pose-decode')
            self._preparer=ThreadPoolExecutor(max_workers=1,thread_name_prefix='recognition-pose-prepare')
        decoder=self._decoder if overlap else None
        def prepare(batch):
            if policy is not None:
                fill = padding_rgb(policy, np.asarray(self.processor.image_mean) * 255.)
                images, crops = [], []
                last = None
                for frame, index, _ in batch:
                    if frame != last:
                        pixels = rgb_pixels(frames[frame][0])
                        last = frame
                    layout = layouts[frame, index]
                    images.append(layout.pixels(pixels, fill))
                    crops.append(layout)
                inputs = self.processor(images=images, boxes=None, do_affine_transform=False, return_tensors='pt')
                return inputs, crops
            owners=list(dict.fromkeys(frame for frame,_,_ in batch))
            images=[frames[frame][0] for frame in owners]
            boxes=[np.asarray([box for frame,_,box in batch if frame==owner]) for owner in owners]
            return self.processor(images=images[0] if len(images)==1 else images,boxes=boxes,return_tensors='pt'),boxes
        def decode_output(outputs, geometry, count):
            if policy is not None:
                return decode_letterboxes(outputs.heatmaps, geometry, self.processor)
            return self._decode(outputs, geometry, count)

        def infer(batch,prepared=None):
            from .gpu_transfers import to_device
            inputs, geometry = prepared if prepared is not None else prepare(batch)
            # Transfer fields separately so pinned CPU storage is used by both
            # BatchFeature and ordinary mapping processors.
            inputs={key:to_device(value,self.device) for key,value in inputs.items()}
            dataset_index=torch.zeros(len(batch),dtype=torch.long,device=self.device)
            from .inference_precision import autocast
            with autocast(self.device,self.precision):outputs=self.model(**inputs,dataset_index=dataset_index)
            if self.precision!='fp32':outputs=SimpleNamespace(heatmaps=outputs.heatmaps.float())
            if policy is not None:
                outputs = SimpleNamespace(heatmaps=mask_padding(outputs.heatmaps, geometry))
            if self.device_decode:
                from .vitpose_decode import compact
                decoded = compact(outputs.heatmaps, geometry, self.processor,
                                  lambda: decode_output(outputs, geometry, len(batch)), letterboxed=policy is not None)
                return [(batch, decoded, geometry)]
            if decoder is None:return [(batch, outputs, geometry)]
            return [(batch, self.transfers.read(outputs.heatmaps), geometry)]
        def decode(readback,boxes,count):
            return decode_output(SimpleNamespace(heatmaps=readback.wait()),boxes,count)
        try:
            with torch.inference_mode():
                for start in range(0,len(jobs),self.batch_size):
                    batch=jobs[start:start+self.batch_size]
                    prepared=preparing.result() if preparing is not None else prepare(batch)
                    preparing=None
                    if overlap and start+self.batch_size<len(jobs):
                        following=jobs[start+self.batch_size:start+2*self.batch_size]
                        preparing=self._preparer.submit(prepare,following)
                    records=self.batches.run(batch,lambda chunk:infer(chunk,prepared if len(chunk)==len(batch) else None),self.device)
                    for chunk,outputs,boxes in records:
                        if self.device_decode:apply(chunk,outputs)
                        elif decoder is None:apply(chunk,decode_output(outputs,boxes,len(chunk)))
                        else:
                            if pending is not None:
                                previous,future=pending;apply(previous,future.result())
                            pending=chunk,decoder.submit(decode,outputs,boxes,len(chunk))
                    del records,outputs,prepared
                if pending is not None:
                    batch,future=pending;apply(batch,future.result())

        finally:
            from stash_ai.runtime.cleanup import cleanup
            actions=[]
            if preparing is not None:actions.append(('finish pose preparation',preparing.result))
            if pending is not None:actions.append(('finish pose decoding',pending[1].result))
            actions.append(('finish pose readbacks',self.transfers.drain))
            cleanup(actions)
        return result

    def close(self):
        if self.closed:return
        self.closed=True
        from stash_ai.runtime.cleanup import cleanup
        from stash_ai.runtime.shutdown import call
        pools=[p for p in (self._preparer,self._decoder) if p is not None]
        cleanup([('stop pose CPU workers',lambda p=p:call(lambda:p.shutdown(wait=True,cancel_futures=True),self)) for p in pools])
        self._preparer=self._decoder=None
        self.transfers.close()
        self.model=None

    def _decode(self, outputs, boxes, count):
        import numpy as np
        import torch
        with torch.inference_mode():
            decoded = self.processor.post_process_pose_estimation(outputs,boxes=boxes,threshold=None)
            if len(decoded)!=len(boxes) or any(len(rows)!=len(b) for rows,b in zip(decoded,boxes)):
                raise ValueError('ViTPose returned an invalid person count.')
            people = [person for rows in decoded for person in rows]
            xy = torch.stack([p['keypoints'] for p in people]).detach().cpu().numpy()
            confidence = torch.stack([p['scores'] for p in people]).detach().cpu().numpy()
            labels = torch.stack([p['labels'] for p in people]).detach().cpu().numpy()
            if (xy.shape!=(count,17,2) or confidence.shape!=(count,17) or labels.shape!=(count,17)
                    or not np.all(np.sort(labels,axis=1)==np.arange(17))
                    or not np.isfinite(xy).all() or not np.isfinite(confidence).all()):
                raise ValueError('ViTPose returned malformed/non-finite COCO17 geometry.')
            return xy,confidence,labels
