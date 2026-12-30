"""Stage-local caching of raw person boxes and top-down predictions."""
from types import SimpleNamespace
from .inference_cache import many,current
from .pose_crop_policy import TOP_DOWN


def detections(owner,images,calculate):
    if current() is None:return calculate(images)
    from .inference_contracts import detector
    def compute(batch):
        results=[]
        for value in calculate(batch):
            record=dict(boxes=value.boxes.xyxy.detach().cpu().numpy(),scores=value.boxes.conf.detach().cpu().numpy())
            parents = getattr(value, 'reserve_parents', None)
            if parents is not None:
                record['reserve_parents'] = parents.numpy()
            if getattr(value,'keypoints',None) is not None:
                record.update(points=value.keypoints.xy.detach().cpu().numpy(),confidence=value.keypoints.conf.detach().cpu().numpy())
            import numpy as np
            scores,boxes=record['scores'],record['boxes']
            if (scores.ndim!=1 or boxes.shape!=(len(scores),4)
                    or any(not np.isfinite(array).all() for array in record.values())
                    or np.any((scores<0)|(scores>1))):
                raise ValueError('Person detector returned malformed/non-finite geometry; result was not cached.')
            results.append(record)
        return results
    values=many('person_detection',[detector(owner.config),owner.device],images,compute)
    import torch
    return [SimpleNamespace(reserve_parents=torch.from_numpy(v['reserve_parents']) if 'reserve_parents' in v else None,
        boxes=SimpleNamespace(xyxy=torch.from_numpy(v['boxes']),conf=torch.from_numpy(v['scores'])),
        keypoints=SimpleNamespace(xy=torch.from_numpy(v['points']),conf=torch.from_numpy(v['confidence'])) if 'points' in v else None) for v in values]


class Pose:
    def __init__(self,model,config,device):
        from .inference_contracts import pose
        self.model=model;self.contract=pose(config),str(device)
        from .mask_backends import RF_BACKENDS
        from .mask_usage import applications
        settings = config.data['sapiensid']['pose']
        refinement = settings.get('refinement', {})
        self.face_prompts = refinement.get('enabled') and (refinement.get('recover_prompt_points') or refinement.get('rf_mask_first'))
        from .pose_refinement_config import mesh_temporal
        self.refinement_settings=refinement
        # A face prompt is already part of the key. Only neighbouring cues
        # require ordered replay when the RF mask decision is otherwise local.
        self.local_rf = (
            self.face_prompts and refinement.get('backend') in RF_BACKENDS
            and settings['backend'] in TOP_DOWN
            and not (refinement.get('rf_mask_first') and (refinement.get('rf_temporal_limbs')
                or refinement.get('rf_contact_temporal') or mesh_temporal(refinement)))
            and not (refinement.get('recover_prompt_points')
                     and applications(refinement, generic=settings['backend'] != 'pmpose')['pose_refinement'])
        )
        if self.local_rf:
            # Generic estimators also use this floor during joint ownership.
            # Invalidate derived contact decisions without dropping the raw model caches.
            changed = refinement.get('rf_mask_first') and any(refinement.get(k) for k in (
                'rf_local_retry','rf_contact_recovery','rf_negative_enabled','rf_contact_mesh'))
            version = 'local-rf-v2' if changed else 'local-rf-v1'
            if refinement.get('rf_mask_first') and refinement.get('rf_contact_mesh'):
                version = 'local-rf-mesh-anatomy-v1'
            self.contract = self.contract, version, settings['keypoint_score_threshold']
    def __getattr__(self,name):return getattr(self.model,name)
    def predict(self,image,bounds):return self.predict_many([(image,bounds)])[0]
    def _calculate(self, frames):
        batched = getattr(self.model, 'predict_many', None)
        if callable(batched):
            return batched(frames)
        return [self.model.predict(*frame) for frame in frames]

    def predict_many(self,frames):
        frames = list(frames)
        from .detection_phases import active
        from .pose_deduplication_audit import active as auditing
        if any(active(image) is not None or auditing(image) or hasattr(image, '_tuner_mask_replay')
               for image, _ in frames):
            # Cached final poses have no intermediate history. Raw model caches
            # remain reusable; replay the decision pipeline to capture real stages.
            return self._calculate(frames)
        if self.face_prompts and not self.local_rf and any(hasattr(f[0], '_recognition_scan') for f in frames):
            # Raw inference remains cached. The temporal mask plan consumes cues in order.
            return self._calculate(frames)
        from .inference_cache import fingerprint
        from .prompt_recovery import faces_for
        def key(frame):
            faces = faces_for(frame[0]) if self.face_prompts else ()
            reserves = getattr(frame[0], '_pose_reserves', {})
            if self.refinement_settings.get('enabled'):
                from .refinement_budget import Budget
                inputs = (frame, sorted(reserves.items()), [list(f.row) for f in faces],
                          Budget(frame[0], self.refinement_settings).remaining)
                if self.refinement_settings.get('rf_mask_first') and self.refinement_settings.get('rf_local_retry'):
                    from .rf_single_box import control_slot
                    signature = getattr(frame[0], '_recognition_cue_signature', None)
                    # Only the admission bit is relevant, not the scene or ordinal.
                    inputs += (control_slot(getattr(frame[0], '_recognition_scan', None), signature[0])
                               if signature else None,)
                if (self.refinement_settings.get('rf_recover_pair')
                        or self.refinement_settings.get('rf_contact_recovery')):
                    inputs += (getattr(frame[0], '_rf_detection_skipped', False),)
                if self.refinement_settings.get('rf_detector_retry_score'):
                    inputs += (getattr(frame[0], '_rf_detector_candidates', None),)
                return fingerprint(inputs)
            if reserves:
                return fingerprint((frame, sorted(reserves.items()), [list(f.row) for f in faces]))
            return fingerprint((frame, [list(f.row) for f in faces])) if faces else fingerprint(frame)
        return many('pose',self.contract,list(frames),self._calculate,key=key)


class RawPMPose(Pose):
    """Cache raw first and masked passes by their exact pixels, boxes and masks."""
    def __init__(self,model,device,*,variant='b', precision='fp32', check_flip=False, first_pass=None):
        from .pmpose_registry import MODELS
        spec = MODELS[variant]
        self.model = model
        self.contract = [spec.sha256, spec.inference, str(device)]
        if check_flip:self.contract.append('flip-alternate-peak-v3-max-views')
        if precision!='fp32':self.contract.append({'precision':precision})
        self.context_contract = self.contract
        if first_pass is not None:
            self.contract = [*self.contract, first_pass.contract()]

    def predict(self,image,bounds,masks=None):
        return self.predict_many([(image,bounds,masks)])[0]

    def predict_many(self,frames):
        from .pose_crop_policy import raw_contract
        key = raw_contract(self.contract, self.context_contract)
        return many('raw_pmpose',key,list(frames),self.model.predict_many)


class RawSapiens(Pose):
    """Cache decoded COCO17 predictions before prompt recovery or deduplication."""
    def __init__(self, model, config, device):
        from .sapiens_pose_registry import configured_contract
        self.model = model
        model_contract = configured_contract(config)
        self.contract = [model_contract, str(device)]
        self.context_contract = [{k: v for k, v in model_contract.items() if k != 'first_pass'}, str(device)]

    def predict_many(self, frames):
        from .sapiens_pose_cache import predict
        from .pose_crop_policy import raw_contract
        from .profiling import pipeline_count
        frames = list(frames)
        pipeline_count('sapiens_pose_requested_crops', sum(len(boxes) for _, boxes in frames))
        key = raw_contract(self.contract, self.context_contract)
        return predict(frames, key, self._calculate)


class RawCIGPose(Pose):
    """Reuse decoded SimCC predictions across mask and tuning decisions."""
    def __init__(self, model, config, device):
        from .cigpose_registry import configured_contract
        self.model = model
        contract = configured_contract(config)
        self.contract = [contract, str(device)]
        self.context_contract = [{k: v for k, v in contract.items() if k != 'first_pass'}, str(device)]

    def predict_many(self, frames):
        from .pose_crop_policy import raw_contract
        key = raw_contract(self.contract, self.context_contract)
        return many('raw_cigpose', key, list(frames), self._calculate)
