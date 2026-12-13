"""SAM masks for COCO17 estimators without model-specific visibility heads."""
import numpy as np
from .pose_refinement import RefinedPMPose


class ConfidencePose:
    """Common COCO17 contract, with explicitly unmeasured probability proxies."""
    def __init__(self,pose):self.pose=pose
    supports_masked_batches=True
    def __getattr__(self,name):return getattr(self.pose,name)
    def close(self):
        from .resident_models import release
        release(self.pose)
    def predict_many(self,frames):
        from contextlib import ExitStack, nullcontext
        from PIL import Image
        from .pose_crop_policy import wider_context
        frames = list(frames)
        result = [(np.empty((len(f[1]), 17, 2), np.float32), np.empty((len(f[1]), 17), np.float32))
                  for f in frames]
        with ExitStack() as stack:
            first, second = [], []
            for frame, (image, boxes, *extra) in enumerate(frames):
                masks = extra[0] if extra else None
                if masks is None:
                    first.append(((image, boxes), frame, None))
                    continue
                if len(masks) != len(boxes):
                    raise ValueError('Masked pose requires one mask per person.')
                with image.convert('RGB') as converted:
                    rgb = np.asarray(converted).copy()
                for index, (box, mask) in enumerate(zip(boxes, masks)):
                    if mask.shape != (image.height, image.width):
                        raise ValueError('Invalid pose conditioning mask.')
                    pixels = np.where(mask[:, :, None], rgb, (rgb * .25).astype(np.uint8))
                    conditioned = stack.enter_context(Image.fromarray(pixels))
                    second.append(((conditioned, [box]), frame, index))
            for jobs, scope in ((first, nullcontext()), (second, wider_context())):
                if not jobs:
                    continue
                with scope:
                    values = self.pose.predict_many([job for job, _, _ in jobs])
                if len(values) != len(jobs):
                    raise ValueError('Invalid generic pose batch count.')
                for (_, frame, index), (xy, score) in zip(jobs, values):
                    if index is None:
                        result[frame] = xy, score
                    else:
                        result[frame][0][index], result[frame][1][index] = xy[0], score[0]
        return [(xy,score,dict(presence=score.copy(),visibility=score.copy())) for xy,score in result]
    def predict(self,image,bounds,masks=None):return self.predict_many([(image,bounds,masks)])[0]


class PoseMasks(RefinedPMPose):
    """Confidence proxies select prompts; they never become measured visibility."""
    def predict_many(self, frames):
        frames = list(frames)
        from .refinement_budget import begin
        begin(frames,self.settings)
        from .rf_workflow import first_pass
        values = first_pass(self.pose, frames)
        predictions = [value if len(value)==3 else
                       (value[0],value[1],dict(presence=value[1].copy(),visibility=value[1].copy())) for value in values]
        return self.refine_many(frames,predictions)

    generic_estimator = True

    def _apply_second_pass(self,pending,result,records,original,refined):
        super()._apply_second_pass(pending,result,records,original,refined)
        for i,*_ in pending:
            records[i].update(point_evidence='confidence_proxy',visibility_measured=False)



def wrap(pose, config, device):
    from .sam_pose2seg import load
    from .resident_models import current, MaskStage
    settings=config.data['sapiensid']['pose']
    pose=ConfidencePose(pose)
    refined=None
    if settings['refinement']['enabled']:
        segmenter = (MaskStage('pose_segmenter', lambda: load(config, device), device, config)
                     if current() is not None else load(config, device))
        refined=PoseMasks(pose,segmenter,settings['refinement'],
            joint_quality=dict(min_keypoint_score=settings['keypoint_score_threshold']),
            frame_batch_size=config.data['execution']['sam_frame_batch_size'],
            queue_bytes=config.data['execution']['refinement_queue_bytes'])
    if settings['deduplication']['enabled']:
        from .pose_deduplication import DeduplicatedPMPose
        pipeline = DeduplicatedPMPose(pose, settings['deduplication'], refined)
    else:
        pipeline = refined or pose
    from .rf_workflow import wrap as mask_first
    return mask_first(pipeline, refined, config, device)
