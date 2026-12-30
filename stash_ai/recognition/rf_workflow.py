"""Opt-in RF-DETR mask-first pipeline, with bounded pose batches across cues."""

from contextlib import ExitStack, closing, contextmanager
from dataclasses import replace
from itertools import chain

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
    if not frames or getattr(frames[0][0], '_rf_state', None) is None:
        return pose.predict_many(frames)
    return _mask_first(pose, [image._rf_state for image, _ in frames])


def _view_bytes(image, bounds, limit):
    # One binary and one probability plane per proposal, plus one Pillow
    # RGB view per detector box. Leave the remaining space for rotated crops.
    return image.width * image.height * (2 * limit + 4 * len(bounds))


@pipeline_stage('rf_mask_first')
def _mask_first(pose, states):
    """Run the initial views together, then batch only the admitted rotations."""
    from .pose_refinement_config import mesh_temporal
    from .rf_seg_batch import prime
    prime(states)
    with ExitStack() as stack:
        views = [state.inputs(stack) for state in states]
        flat = [item for group in views for item in group]
        raw = list(pose.predict_many(flat))
        if len(raw) != len(flat):
            raise ValueError('Unexpected RF conditioned pose count.')
        pipeline_count('rf_mask_first_cues', len(states))
        pipeline_count('rf_first_pass_inputs', len(flat))
        policy = states[0].settings
        if policy['rf_temporal_limbs'] or policy.get('rf_contact_temporal') or mesh_temporal(policy):
            _prepare_neighbours(pose, states)
        requests, plans, offset = [], [], 0
        remaining = states[0].workflow.refined.queue_bytes
        for state, group in zip(states, views):
            plans.append(state.plan(group, raw[offset:offset + len(group)], requests))
            remaining -= _view_bytes(state.image, state.bounds, state.settings['rf_max_instances'])
            offset += len(group)
        outputs = iter(rf_rotation.rotated_many(pose, requests, max(0, remaining)))
        return [state.select(pose, outputs, *plan) for state, plan in zip(states, plans)]


@pipeline_stage('rf_temporal_window')
def _prepare_neighbours(pose, states):
    """Use raw detector boxes already available for verified adjacent VTT cues."""
    from .pose_context import raw_neighbour

    available = {}
    for state in states:
        image = state.image
        signature = getattr(image, '_recognition_cue_signature', None)
        source = getattr(image, '_recognition_pose_source', None)
        if signature and source and signature[1] is not None:
            key = id(source[0]), id(source[1]), image._recognition_scan, signature[0]
            available[key] = state
            cue = signature[0]
            origins = getattr(source[0], 'origins', None)
            count = sum(1 for i in (cue-1, cue+1) if 0<=i<len(source[0].cues)
                        and (origins is None or not origins[max(cue,i)][2]))
            if count and budget(image, state.settings).admit('rf_neighbours', count):
                pipeline_count('rf_neighbour_reservations', count)
                state.neighbours = {}

    requested = {}
    for (source, model, scan, cue), state in available.items():
        if state.neighbours is None:
            continue
        current = state.image._recognition_cue_signature
        for index in (cue - 1, cue + 1):
            origins = getattr(state.image._recognition_pose_source[0], 'origins', None)
            if origins and 0<=index<len(origins) and origins[max(index,cue)][2]:
                continue
            other = available.get((source, model, scan, index))
            if other is None:
                continue
            adjacent = other.image._recognition_cue_signature
            later = current if cue > index else adjacent
            if current[1] is None or adjacent[1] != current[1] or len(later) < 5 or not later[4]:
                continue  # Let the source reader check cuts and uncertain transitions.
            requested.setdefault(other, []).append(state)

    if requested:
        # A conditioned pose could already include feedback from its neighbour.
        # Evaluate each distinct unconditioned frame once, including normal dedup.
        pipeline_count('rf_neighbour_batch_frames', len(requested))
        rows = pose.predict_many([(other.image, other.bounds) for other in requested])
        for (other, targets), row in zip(requested.items(), rows, strict=True):
            image = other.image
            key = image._recognition_scan, image._recognition_cue_signature[0]
            value = raw_neighbour(other.workflow.refined, image._recognition_pose_source[1], image, other.bounds, row)
            for state in targets:
                state.neighbours[key] = value
            pipeline_count('rf_neighbour_reuses', len(targets))


class Workflow:
    def __init__(self, pipeline, refined, config, device):
        self.pipeline, self.refined = pipeline, refined
        self.settings = refined.settings
        self.config, self.device = config, device
        self.sam = self.verifier = self.contact_rtmo = self.contact_parts = self.contact_mesh = None

    def close(self):
        from .resident_models import release

        sam, self.sam = self.sam, None
        self.verifier = None
        from .contact_residency import close as close_contact
        close_contact(self)
        release(self.contact_parts)
        self.contact_parts = None
        if self.contact_rtmo is not None:
            self.contact_rtmo.close()
            self.contact_rtmo = None
        try:
            release(sam)
        finally:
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
            from .resident_models import current, PromptStage
            config = replace(self.config, data=data)
            pool = current()
            if pool is not None and pool.limit and str(self.device).startswith('cuda'):
                execution = data['execution']
                key = ('rf_prompted_sam', str(config.model_dir), str(self.device),
                       execution['sam_precision'], execution['sam_frame_batch_size'],
                       execution['sam_prompt_batch_size'])
                device = self.device
                self.sam = PromptStage(key, lambda: load(config, device), device)
            else:
                pipeline_count('rf_prompt_sam_loads')
                self.sam = load(config, self.device)
        state = getattr(image, '_rf_state', None)
        if state is not None and state.prompt_stack is not None:
            if state.decoder is None:
                state.decoder = state.prompt_stack.enter_context(self.sam.frame(image))
                pipeline_count('rf_sam_encodings')
            return state.decoder.predict(positive, list(negative))
        with self.sam.frame(image) as decoder:
            return decoder.predict(positive, list(negative))

    @contextmanager
    def mask_frame(self, image):
        from .rf_selection import Replay

        with ExitStack() as stack:
            # Backfill has no active first-pass frame. Share the lazy SAM
            # embedding between both prompts and all corrected people here.
            if self.settings.get('rf_negative_enabled') and not hasattr(image, '_rf_state'):
                image._rf_state = Frame(self, image, [])
                image._rf_state.prompt_stack = stack
                stack.callback(delattr, image, '_rf_state')
            yield Replay(self, image)

    def predict(self, image, bounds):
        return self.predict_many([(image, bounds)])[0]

    def predict_many(self, frames):
        results = []
        limit = self.settings['rf_max_instances']
        from .pose_refinement import overlaps

        # Keep fallback frames on their ordinary pipeline. Each RF window owns
        # only its CPU masks and views after the bounded segmentation forward.
        from .rf_frame_limits import bypass
        window, charge, active = [], 0, False
        fallback = []

        def flush():
            if not window:
                return
            with ExitStack() as stack:
                if active:
                    for image, bounds in window:
                        image._rf_state = Frame(self, image, bounds)
                        stack.callback(delattr, image, '_rf_state')
                elif (self.settings.get('rf_local_retry') and self.settings.get('rf_soft_masks')
                      and self.settings.get('mode') == 'all'):
                    for (image, _), skipped in zip(window, fallback, strict=True):
                        if skipped and skipped['reason'] == 'instance_limit':
                            from .rf_overflow import Handoff
                            # Soft planes alone can occupy 16 MiB. Share the
                            # queue across images and allow space for packed IDs.
                            cap = min(self.refined.queue_bytes // len(window), 32 * 1024**2)
                            image._rf_handoff = Handoff(cap)
                            stack.callback(delattr, image, '_rf_handoff')
                            image._rf_overflow = self
                            image._rf_exclusions = {}
                            stack.callback(delattr, image, '_rf_exclusions')
                            stack.callback(delattr, image, '_rf_overflow')
                rows = self.pipeline.predict_many(window)
                from .pose_refinement_config import additional_instance
                if active and additional_instance(self.settings):
                    from . import rf_unassigned
                    rows = [rf_unassigned.recover(self, image, row)
                            for (image, _), row in zip(window, rows, strict=True)]
                if self.settings.get('rf_recover_pair'):
                    from .rf_pair_recovery import recover
                    rows = [recover(self, image, bounds, row)
                            for (image, bounds), row in zip(window, rows, strict=True)]
                if self.settings.get('rf_detector_retry_score'):
                    from .rf_detector_retry import retry
                    rows = [retry(self, image, bounds, row)
                            for (image, bounds), row in zip(window, rows, strict=True)]
                if self.settings.get('rf_contact_recovery'):
                    from .rf_contact import recover_local
                    rows = [recover_local(self, image, bounds, row)
                            for (image, bounds), row in zip(window, rows, strict=True)]
                if self.settings.get('rf_limb_guard'):
                    from .rf_limb_guard import verify
                    rows = [verify(self, image, bounds, row)
                            for (image, bounds), row in zip(window, rows, strict=True)]
                for row, skipped in zip(rows, fallback, strict=True):
                    if skipped and len(row) > 3 and row[3]:
                        for record in row[3]:
                            record['rf_mask_first_bypass'] = dict(skipped)
                            if retry := record.pop('rf_overflow_pose', None):
                                record['rf_mask_first_bypass']['pose_retry'] = retry
                from .pose_refinement_config import head_retry
                if head_retry(self.settings) and not getattr(self.refined, 'generic_estimator', False):
                    # Only use jobs still free after contact, split and limb verification.
                    from .rf_head_retry import recover_heads
                    recover_heads(self, window, rows)
                for (image, _), row, skipped in zip(window, rows, fallback, strict=True):
                    if len(row) > 3 and row[3] and ('rf_recovered_score' in row[3][0]
                            or 'rf_local_score' in row[3][0] or 'rf_additional_score' in row[3][-1]
                            or row[3][0].get('rf_limb_check', {}).get('result') == 'recovered'):
                        from .pose_deduplication_audit import selected_retry
                        selected_retry(image, row)
                    state = getattr(image, '_rf_state', None)
                    if getattr(state, 'dedup_settings', None) and len(row) > 3 and row[3]:
                        from .rf_pose_guard import finalize
                        finalize(state, row[:3], row[3])
                    if self.settings.get('rf_contact_mesh') or self.settings.get('rf_contact_mesh_preview') == 'always':
                        from .rf_mesh_audit import finish
                        finish(self, image, state, row, skipped)
                    if (self.settings.get('rf_contact_recovery') or self.settings.get('rf_contact_mesh')) and len(row) > 3 and row[3]:
                        allowance = budget(image, self.settings)
                        for record in row[3]:
                            record['retry_budget'] = dict(remaining=allowance.remaining,
                                used=dict(allowance.used), skipped=dict(allowance.skipped))
                    if phases.active(image) is not None:
                        phases.rf_result(image, row)
                results.extend(rows)
            window.clear()
            fallback.clear()

        # Bidirectional prompts require unconditioned neighbouring poses even
        # when both cues happen to be present in the same detector batch.
        single = self.refined.requires_second_pass and self.settings['bidirectional_prompts']
        from .pose_window import frames as pose_window
        # RF segmentation still splits work at frame_batch_size. Only the
        # downstream pose queue benefits from additional independent frames.
        window_limit = pose_window(self.config, self.refined.frame_batch_size)
        for image, bounds in frames:
            use_rf = len(bounds) > 0 and (self.settings['mode'] != 'overlap' or any(
                overlaps(a, b, self.settings['overlap_threshold'])
                for i, a in enumerate(bounds)
                for b in bounds[:i]
            ))
            skipped = bypass(image.size, len(bounds), limit) if use_rf else None
            if skipped:
                pipeline_count('rf_frame_limit')
                pipeline_count('rf_frame_' + skipped['reason'])
                use_rf = False
            amount = _view_bytes(image, bounds, limit) if use_rf else 0
            if window and (single or active != use_rf or len(window) >= window_limit
                           or charge + amount > self.refined.queue_bytes
                           or any(previous is image for previous, _ in window)):
                flush()
                charge = 0
            active = use_rf
            window.append((image, bounds))
            fallback.append(skipped)
            charge += amount
        flush()
        return results


def combine(rows):
    return (
        np.concatenate([r[0] for r in rows]),
        np.concatenate([r[1] for r in rows]),
        {k: np.concatenate([r[2][k] for r in rows]) for k in rows[0][2]},
    )


def extract(workflow, image, roi):
    source = workflow.refined.segmenter
    provider = getattr(source, 'cached_proposals', None)
    if provider is None:
        return _extract(workflow, image, roi)
    return provider([image], lambda frames: [_extract(workflow, frame, roi) for frame in frames],
                    limit=workflow.settings['rf_max_instances'], roi=roi)[0]


@pipeline_stage('rf_mask_extraction')
def _extract(workflow, image, roi):
    with ExitStack() as stack:
        view = stack.enter_context(image.crop(roi)) if roi else image
        source = stack.enter_context(workflow.refined.segmenter.frame(view))
        return instances.proposals(source, image.size, roi, workflow.settings['rf_max_instances'])


def isolated_mask_policy(config):
    if config is None:
        return None
    body = config.data['sapiensid']
    s = body['pose'].get('refinement', {})
    collection = body.get('collection', {})
    if (s.get('enabled') and s.get('rf_mask_first') and s.get('rf_local_retry')
            and s.get('mode')=='all' and s.get('mask_sharpness',True)
            and collection.get('enabled') and collection.get('measure_kim_blur')):
        return ('face-crop-kim-v8', collection['min_person_pixels'], collection.get('min_keypoints',0))


class Frame:
    def __init__(self, workflow, image, bounds):
        self.workflow, self.image, self.bounds = workflow, image, bounds
        self.settings, self.size = workflow.settings, image.size
        self.indices = list(range(len(bounds)))
        self.trace = [{} for _ in bounds]
        self.head_views = {}
        self.initial_pool = None
        self.seg_angle = 0
        self.roi = None
        self.local_rois = {}
        self.tried_rois = set()
        self.neighbours = self.prompt_stack = self.decoder = None

    @contextmanager
    def prompts(self, candidates):
        # The lazy selector completes all shared retries before yielding the
        # first mask. Release SAM features and autocast before any masked pose.
        with closing(candidates):
            with ExitStack() as stack:
                self.prompt_stack = stack
                try:
                    first = next(candidates, None)
                finally:
                    self.prompt_stack = self.decoder = None
            yield chain((first,), candidates) if first is not None else ()

    def others(self, index):
        return [v for k, v in self.matches.items() if k != index]

    def prepare(self, evidence):
        from .pose_refinement import overlaps

        s, image = self.settings, self.image

        def match(roi):
            if roi:
                self.tried_rois.add(tuple(roi))
            if roi is None and self.initial_pool is not None:
                pool, self.initial_pool = self.initial_pool, None
            else:
                pool = extract(self.workflow, image, roi)
            faces = faces_for(image)
            matches, margins = instances.match(self.bounds, pool, s, faces, evidence)
            if roi is None and not self.seg_angle:
                from .rf_composite import resolve
                matches, margins = resolve(self, pool, matches, margins, faces, evidence)
            distinct = instances.separate(matches)
            if roi is None:
                self.contested = {i: p for i, p in matches.items() if i not in distinct}
            return pool, distinct, margins

        self.pool, self.matches, self.margins = match(None)
        for i, trace in enumerate(self.trace):
            initial = self.matches.get(i)
            trace['initial_assignment'] = dict(
                pool=len(self.pool), query=int(initial.query) if initial else None,
                score=float(initial.score) if initial else None,
                margin=float(self.margins[i]) if initial else None)
        if phases.active(image) is not None:
            phases.rf_pool(image, self.seg_angle, self.pool, {p.query for p in self.matches.values()},
                           description='initial assignment')
        contact = [
            i
            for i, box in enumerate(self.bounds)
            if any(j != i and overlaps(box, b, s['overlap_threshold']) for j, b in enumerate(self.bounds))
        ]
        self.active = set(contact if s['mode'] == 'overlap' else self.indices)
        isolated = (len(self.bounds)==1 and 0 in self.active and not self.matches and
                    isolated_mask_policy(getattr(self.workflow, 'config', None)))
        if isolated:
            l,t,r,b = self.bounds[0]
            isolated = min(r-l,b-t) >= isolated[1]
        if s['rf_local_retry'] and (isolated or any(i not in self.matches for i in contact)):
            kind = 'isolated' if isolated else 'contact'
            missing = self.active - self.matches.keys()
            pipeline_count('rf_retry_' + kind + '_eligible',len(missing))
            for i in missing:
                self.trace[i]['local_retry'] = dict(kind=kind, result='full_frame')
            roi = instances.roi_for(self.bounds, image.size, s['rf_roi_padding'])
            if roi != [0, 0, *image.size] and budget(image, s).admit('rf_local'):
                if isolated:
                    self.trace[0]['isolated_mask_retry'] = True
                from .profiling import pipeline_timing
                pipeline_count('rf_retry_' + kind + '_jobs')
                with pipeline_timing('rf_retry_' + kind):
                    pool, matches, margins = match(roi)
                for i in missing:
                    self.trace[i]['local_retry']['result'] = 'unchanged'
                if self.matches.keys() < matches.keys():
                    from .rf_mask_lifecycle import retained_cores
                    lost = retained_cores(self.matches, matches, evidence)
                    if lost:
                        for i in missing:
                            self.trace[i]['local_retry'].update(result='lost_owner_support', lost=lost)
                    else:
                        self.pool, self.matches, self.margins, self.roi = pool, matches, margins, roi
                    for i in missing.intersection(self.matches):
                        self.trace[i]['local_retry']['result'] = 'matched'
                        pipeline_count('rf_retry_' + kind + '_matched')
            elif roi != [0,0,*image.size]:
                for i in missing:
                    self.trace[i]['local_retry']['result'] = 'budget'
        if len(self.bounds)>1 and self.active - self.matches.keys():
            from .rf_contact_retry import retry
            retry(self,evidence)
        if (s.get('rf_seg_rotation_retry') and len(self.bounds) == 2 and contact
                and not hasattr(self, 'retry_budget')):
            from .rf_seg_rotation import retry_contact
            retry_contact(self, evidence)
        if self.roi or self.local_rois or self.seg_angle:
            self.contested = {}
        self.independent = set(self.matches) & self.active if s['rf_mask_dedup'] else set()
        pipeline_count('rf_distinct_matches', len(self.matches))

    def adjacent(self, raw):
        from .pose_context import contexts

        image = self.image
        if self.neighbours is not None:
            context = contexts(self.workflow.refined, [(image, self.bounds)], [raw], neighbours=self.neighbours)
            scan, cue = image._recognition_scan, image._recognition_cue_signature[0]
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

    def inputs(self, stack):
        image, s = self.image, self.settings
        xy, self.refs = None, {}
        if s['rf_keypoint_check'] and budget(image, s).admit('rf_keypoint'):
            xy = self.workflow.verify(image)
            self.refs = rf_rotation.references(self.bounds, {}, xy, s['rf_match_margin'])
        self.prepare(self.refs)
        if xy is not None:
            self.refs = rf_rotation.references(self.bounds, self.matches, xy, s['rf_match_margin'])
        frames = []
        with image.convert('RGB') as rgb_image:
            rgb = np.asarray(rgb_image)
            for i, box in enumerate(self.bounds):
                view = image
                target = self.matches.get(i)
                if target and i in self.active:
                    pixels = instances.condition(rgb, target, self.others(i), s)
                    view = stack.enter_context(closing(Image.fromarray(pixels)))
                    self.trace[i].update(query=int(target.query), margin=self.margins[i])
                frames.append((view, [box]))
        return frames

    def plan(self, frames, raw, requests):
        searches = []
        prediction = combine(raw)
        from .rf_exclusive_pose import resolve
        if resolve(self, raw, prediction):
            prediction = combine(raw)
        from .rf_pose_conflicts import reserve
        self.collision_reserve = reserve(self, prediction)
        phases.pose(self.image, 'RF first pass · conditioned poses', self.bounds, prediction, reset=True)
        self.contact_window = self.adjacent(prediction)
        temporal = self.contact_window if self.settings['rf_temporal_limbs'] else ([], None)
        if len(self.bounds)==1 and self.settings['rf_local_retry']:
            from .rf_single_box import converging
            self.converging = converging(*temporal,self.bounds[0])
        order = range(len(frames))
        if self.collision_reserve:
            order = sorted(order, key=lambda i: i in self.collision_pair)
        for i in order:
            view, (box,) = frames[i]
            if i not in self.active:
                continue
            target, rivals = self.matches.get(i), self.others(i)
            if self.trace[i].get('contact_split') == 'exclusive_pose':
                self.trace[i]['angle'] = 0
                continue
            if self.copied_core(prediction, i, box):
                self.trace[i]['copied_core'] = True
            if self.workflow.refined.mask_usage['keypoint_filtering'] and target:
                raw[i] = rf_rotation.resolve_limbs(
                    raw[i], temporal, i, target.mask, rivals, self.settings, self.trace[i]
                )
            angles = rf_rotation.plan(
                self.image, box, i, raw[i], target, rivals, self.refs.get(i), self.settings, temporal, self.trace[i]
            )
            requests.extend((view, box, angle) for angle in angles)
            searches.append((i, view, angles))
        return raw, temporal, searches

    def select(self, pose, outputs, raw, temporal, searches):
        for i, view, angles in searches:
            box, target, rivals = self.bounds[i], self.matches.get(i), self.others(i)
            if target and phases.active(self.image) is not None:
                phases.mask(
                    self.image,
                    f'RF instance D{i} · margin {self.margins[i]:.3f}',
                    i,
                    instances.owned_mask(target, rivals, self.settings),
                    {},
                    rejected=False,
                )
            trials = [(angle, next(outputs)) for angle in angles]
            raw[i] = rf_rotation.choose(
                pose, self.image, view, box, i, raw[i], target, rivals, self.refs.get(i),
                self.settings, temporal, self.trace[i], trials=trials
            )
            angle = self.trace[i]['angle']
            limbs = self.trace[i].get('limb_angles', {})
            detail = ''.join(f' · {name} {source}°' for name, source in limbs.items())
            phases.pose(self.image, f'RF selected D{i} · {angle}°{detail}', [box], raw[i], indices=[i])
        from .rf_exclusive_pose import remeasure_shoulder
        prediction = remeasure_shoulder(self, pose, combine(raw))
        if self.settings.get('rf_contact_temporal'):
            from .rf_contact_temporal import measure
            measure(self, prediction, self.contact_window)
        return prediction
