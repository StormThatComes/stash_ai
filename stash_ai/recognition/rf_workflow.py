"""Opt-in RF-DETR mask-first pipeline, bounded to one cue of dense CPU data."""

from contextlib import ExitStack, contextmanager
from dataclasses import replace

import numpy as np
from PIL import Image

from . import detection_phases as phases
from . import rf_instances as instances
from . import rf_rotation
from .profiling import pipeline_count, pipeline_stage
from .prompt_recovery import faces_for
from .refinement_budget import budget


def wrap(pipeline, refined, config, device):
    if refined is None or not refined.settings.get('rf_mask_first'):
        return pipeline
    return Workflow(pipeline, refined, config, device)


def first_pass(pose, frames):
    state = getattr(frames[0][0], '_rf_state', None) if len(frames) == 1 else None
    return [state.predict(pose)] if state is not None else pose.predict_many(frames)


class Workflow:
    def __init__(self, pipeline, refined, config, device):
        self.pipeline, self.refined = pipeline, refined
        self.settings = refined.settings
        self.config, self.device = config, device
        self.sam = self.verifier = None

    def close(self):
        from .resident_models import release

        self.sam = self.verifier = None
        release(self.pipeline)

    def verify(self, image):
        from . import rf_keypoints

        if self.verifier is None:
            self.verifier = rf_keypoints.load(self.config, self.device)
        return rf_keypoints.predict(self.verifier, image, self.device, self.settings['rf_min_score'])[0]

    @pipeline_stage('rf_fallback_sam')
    def prompted(self, image, positive, negative):
        from .sam_pose2seg import load

        if self.sam is None:
            body = self.config.data['sapiensid']
            settings = dict(self.settings, backend='sam_pose2seg', directory='', rf_mask_first=False)
            pose = dict(body['pose'], refinement=settings)
            data = dict(self.config.data, sapiensid=dict(body, pose=pose))
            self.sam = load(replace(self.config, data=data), self.device)
        with self.sam.frame(image) as decoder:
            return decoder.predict(positive, list(negative))

    @contextmanager
    def mask_frame(self, image):
        from .rf_selection import Replay

        yield Replay(self, image)

    def predict(self, image, bounds):
        return self.predict_many([(image, bounds)])[0]

    def predict_many(self, frames):
        results = []
        limit = self.settings['rf_max_instances']
        from .pose_refinement import overlaps

        for image, bounds in frames:
            if self.settings['mode'] == 'overlap' and not any(
                overlaps(a, b, self.settings['overlap_threshold'])
                for i, a in enumerate(bounds)
                for b in bounds[:i]
            ):
                results.extend(self.pipeline.predict_many([(image, bounds)]))
                continue
            if not len(bounds) or len(bounds) > limit or image.width * image.height * limit > 32 * 1024**2:
                if len(bounds):
                    pipeline_count('rf_frame_limit', 1)
                results.extend(self.pipeline.predict_many([(image, bounds)]))
                continue
            image._rf_state = Frame(self, image, bounds)
            try:
                results.extend(self.pipeline.predict_many([(image, bounds)]))
            finally:
                del image._rf_state
        return results


def combine(rows):
    return (
        np.concatenate([r[0] for r in rows]),
        np.concatenate([r[1] for r in rows]),
        {k: np.concatenate([r[2][k] for r in rows]) for k in rows[0][2]},
    )


def extract(workflow, image, roi):
    with ExitStack() as stack:
        view = stack.enter_context(image.crop(roi)) if roi else image
        source = stack.enter_context(workflow.refined.segmenter.frame(view))
        return instances.proposals(source, image.size, roi, workflow.settings['rf_max_instances'])


class Frame:
    def __init__(self, workflow, image, bounds):
        self.workflow, self.image, self.bounds = workflow, image, bounds
        self.settings, self.size = workflow.settings, image.size
        self.indices = list(range(len(bounds)))
        self.trace = [{} for _ in bounds]
        self.roi = None

    def others(self, index):
        return [v for k, v in self.matches.items() if k != index]

    def prepare(self, evidence):
        from .pose_refinement import overlaps

        s, image = self.settings, self.image

        def match(roi):
            pool = extract(self.workflow, image, roi)
            matches, margins = instances.match(self.bounds, pool, s, faces_for(image), evidence)
            return pool, instances.separate(matches), margins

        self.pool, self.matches, self.margins = match(None)
        contact = [
            i
            for i, box in enumerate(self.bounds)
            if any(j != i and overlaps(box, b, s['overlap_threshold']) for j, b in enumerate(self.bounds))
        ]
        self.active = set(contact if s['mode'] == 'overlap' else self.indices)
        if s['rf_local_retry'] and any(i not in self.matches for i in contact):
            roi = instances.roi_for(self.bounds, image.size, s['rf_roi_padding'])
            if roi != [0, 0, *image.size] and budget(image, s).admit('rf_local'):
                pool, matches, margins = match(roi)
                if self.matches.keys() < matches.keys():
                    self.pool, self.matches, self.margins, self.roi = pool, matches, margins, roi
        self.independent = set(self.matches) & self.active if s['rf_mask_dedup'] else set()
        pipeline_count('rf_distinct_matches', len(self.matches))

    def adjacent(self, raw):
        from .pose_context import contexts

        s, image = self.settings, self.image
        signature = getattr(image, '_recognition_cue_signature', None)
        if (
            s['rf_temporal_limbs']
            and signature
            and getattr(image, '_recognition_pose_source', None)
            and budget(image, s).admit('rf_neighbours', 2)
        ):
            context = contexts(self.workflow.refined, [(image, self.bounds)], [raw])
            scan, cue = image._recognition_scan, signature[0]
            return [context.get((scan, cue + d)) for d in (-1, 1)], context.get((scan, cue))
        return [], None

    def copied_core(self, prediction, i, box):
        from .pose_refinement import CORE

        xy, scores = prediction[:2]
        valid = scores[:, CORE] > self.settings['min_keypoint_score']
        distance = np.linalg.norm(xy[:, CORE] - xy[i, list(CORE)], axis=2)
        tolerance = max(
            self.settings['limb_peer_min_pixels'],
            self.settings['limb_peer_distance_fraction'] * np.hypot(box[2] - box[0], box[3] - box[1]),
        )
        shared = valid & valid[i] & (distance < tolerance)
        shared[i] = False
        return bool((shared.sum(axis=1) >= 3).any())

    @pipeline_stage('rf_mask_first')
    def predict(self, pose):
        image, s = self.image, self.settings
        xy, refs = None, {}
        if s['rf_keypoint_check'] and budget(image, s).admit('rf_keypoint'):
            xy = self.workflow.verify(image)
            refs = rf_rotation.references(self.bounds, {}, xy, s['rf_match_margin'])
        self.prepare(refs)
        if xy is not None:
            refs = rf_rotation.references(self.bounds, self.matches, xy, s['rf_match_margin'])
        with ExitStack() as stack:
            rgb = np.asarray(stack.enter_context(image.convert('RGB')))
            frames = []
            for i, box in enumerate(self.bounds):
                view = image
                target = self.matches.get(i)
                if target and i in self.active:
                    pixels = instances.condition(rgb, target, self.others(i), s)
                    view = stack.enter_context(Image.fromarray(pixels))
                    self.trace[i].update(query=int(target.query), margin=self.margins[i])
                frames.append((view, [box]))
            raw = list(pose.predict_many(frames))
            if len(raw) != len(frames):
                raise ValueError('Unexpected RF conditioned pose count.')
            prediction = combine(raw)
            phases.pose(image, 'RF first pass · conditioned poses', self.bounds, prediction, reset=True)
            temporal = self.adjacent(prediction)
            for i, (view, (box,)) in enumerate(frames):
                if i not in self.active:
                    continue
                target = self.matches.get(i)
                if target:
                    phases.mask(
                        image,
                        f'RF instance D{i} · margin {self.margins[i]:.3f}',
                        i,
                        instances.owned_mask(target, self.others(i), s),
                        {},
                        rejected=False,
                    )
                rivals = self.others(i)
                if self.copied_core(prediction, i, box):
                    self.trace[i]['copied_core'] = True
                if self.workflow.refined.mask_usage['keypoint_filtering'] and target:
                    raw[i] = rf_rotation.resolve_limbs(
                        raw[i], temporal, i, target.mask, rivals, s, self.trace[i]
                    )
                raw[i] = rf_rotation.choose(
                    pose, image, view, box, i, raw[i], target, rivals, refs.get(i), s, temporal, self.trace[i]
                )
                angle = self.trace[i]['angle']
                phases.pose(image, f'RF selected D{i} · {angle}°', [box], raw[i], indices=[i])
            return combine(raw)
