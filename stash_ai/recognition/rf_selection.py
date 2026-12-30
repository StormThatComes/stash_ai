"""Adapt precomputed RF instances to the existing prompt, cleanup and pair checks."""

import numpy as np

from . import rf_instances as instances
from .mask_cleanup import inside
from .refinement_budget import budget


def finish(state, owner, image, bounds, prediction, *, defer=None):
    from .rf_single_box import retry
    if any(state.settings.get(k) for k in ('rf_contact_profile', 'rf_contact_rtmo', 'rf_contact_roi_retry',
                                           'rf_contact_parts', 'rf_contact_mesh_candidates', 'rf_contact_limb_width_check')):
        from .rf_contact_signals import inspect
        inspect(state, prediction, bounds)
    retry(state,prediction)
    from .rf_torso_prompts import resolve
    resolved = resolve(state, prediction, bounds)
    if resolved is not prediction and defer is None:
        from .rf_wrist_crop import retry as wrist_retry
        revised = wrist_retry(state, owner, bounds, resolved, _select)
        if revised is not None:
            return revised
    return _select(state, owner, image, bounds, resolved, defer=defer)


def _select(state, owner, image, bounds, prediction, *, defer=None):
    plan = owner._plan(bounds, prediction, image)
    _, records, cores, jobs = plan
    if len(jobs)>1 and hasattr(state,'contact_points'):
        from .rf_contact_priority import priority
        jobs.sort(key=lambda job: -priority(state.trace[state.indices[job[0]]]))
    planned = {i for i, *_ in jobs}
    from .rf_workflow import isolated_mask_policy
    if (len(bounds) == len(state.bounds) == 2 and set(state.indices) == {0, 1}
            and isolated_mask_policy(getattr(state.workflow, 'config', None))):
        # Keep original reliable measurements. Recovered prompts cannot
        # independently certify a person or relax the other person's veto.
        from .prompt_recovery import eligible
        valid = eligible(*prediction, bounds, state.settings)[0]
        state.weak_support = {
            index: (prediction[0][i, list(cores[i])], prediction[0][i, valid[i]])
            for i, index in enumerate(state.indices)}
        from .rf_rejected_pair import reassign
        reassign(state)
    if state.settings.get('rf_negative_enabled'):
        from .rf_negative_mask import NegativeMask
        state.negative_mask = NegativeMask(state, bounds, prediction, cores)
    for i, record in enumerate(records):
        index = state.indices[i]
        record['rf_pose'] = state.trace[index]
        roi = getattr(state,'local_rois',{}).get(index, state.roi)
        if roi:
            record['rf_roi'] = roi
        elif getattr(state, 'seg_angle', 0):
            record['rf_seg_angle'] = state.seg_angle
        target = state.matches.get(index)
        if index not in state.active or i in planned or record['reason'] == 'no_overlap':
            continue
        # A measured partial pose should not fall through to a geometric
        # seed, which cannot participate in Negative Mask correction.
        limbs = state.negative_mask.limbs(i) if state.settings.get('rf_negative_enabled') else []
        use_limbs = len(limbs) >= state.settings['min_prompt_points']
        if target is None and not use_limbs:
            continue
        peers = [prediction[0][j, ks] for j, ks in enumerate(cores) if j != i]
        foreign = np.concatenate(peers) if peers else np.empty((0, 2))
        if use_limbs:
            jobs.append((i, np.asarray(limbs, dtype=np.intp), foreign))
            record['rf_limb_prompts'] = limbs
            continue
        # A geometric seed checks only mask connectivity. It is never a measured joint.
        import cv2

        l, t, r, b = bounds[i]
        mask = instances.owned_mask(target, state.others(index), owner.settings)[t:b, l:r]
        if not mask.any():
            continue
        depth = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
        y, x = np.unravel_index(depth.argmax(), depth.shape)
        record.update(
            rf_seed=[int(l + x), int(t + y)],
            separated=False,
            mask_usage=dict(
                record['mask_usage'],
                body_admission=False,
                contact_confirmation=False,
                body_encoder_input=False,
                pose_refinement=False,
            ),
        )
        jobs.append((i, np.empty(0, dtype=np.intp), foreign))
    if state.settings.get('rf_rerank_candidates'):
        from .rf_rerank import prepare
        prepare(state, prediction[0], cores)
    selected = owner.candidates(image, bounds, prediction, plan, None, decoder=Decoder(state))
    with state.prompts(selected) as masks:
        return owner.refine(image, bounds, prediction, plan=plan, selected=masks, defer=defer)


class Decoder:
    def __init__(self, state):
        self.state, self.size = state, state.size
        self.exclusive = None

    def iter_instances(self):
        for proposal in self.pool:
            if proposal is self.exclusive:
                mask = instances.exclusive_mask(proposal, self.others)
            else:
                mask = instances.owned_mask(proposal, self.others, self.state.settings)
            yield proposal.query, (mask, proposal.score)

    def select(self, i, assess, positive, negative, record):
        from .instance_mask_candidates import select_instances

        from . import detection_phases as phases
        state = self.state
        index = state.indices[i]
        self.review_instance = None
        capture = phases.active(getattr(state, 'image', None))
        if (capture is not None and not capture.samples_only) or getattr(getattr(state,'image',None),'_review_phases',None):
            def review(query, variant, reason):
                phases.rf_candidate(state.image, i, query, variant[0], variant[1], reason)
            self.review_instance = review
        target = state.matches.get(index)
        local = getattr(state,'local_rois',{})
        self.others = [] if index in local else [v for k,v in state.matches.items() if k!=index and k not in local]
        if index not in local and not record.get('rf_roi'):
            self.others = getattr(state, 'exclusive_peers', {}).get(index, self.others)
        reserved = {p.query for p in self.others}
        self.pool = [target] if target else [p for p in state.pool if p.query not in reserved]
        record['rf_peers'] = sorted(map(int, reserved))
        ranker = getattr(state, 'rankers', {}).get(index)
        if ranker is not None and 'rf_seed' not in record:
            # Local queries have a separate ID space. The ranker only operates
            # over the current shared pool, respecting the other owners.
            self.pool = [p for p in state.pool if p.query not in reserved]
        else:
            ranker = None
        # Only the full-frame query remeasured on exclusive pixels. A crop can
        # reuse the same numeric query ID and must keep its own mask policy.
        pose = record.get('rf_pose') or {}
        self.exclusive = (target if reserved and not record.get('rf_roi')
                          and pose.get('contact_split') == 'exclusive_pose'
                          and target is not None and pose.get('query') == target.query else None)
        # Keep the query pair atomic. Reranking a single side onto another
        # silhouette would invalidate both pixel exclusions and their replay.
        locked = self.exclusive is not None
        if locked:
            self.pool = [target]
        variants, assessments, count = select_instances(self, assess, positive, negative, rerank=ranker)
        if self.exclusive is not None:
            for *_, edits in assessments:
                if edits['mask_instance'] == self.exclusive.query:
                    edits['rf_exclusive_peers'] = record['rf_peers'].copy()
            self.exclusive = None
        s = state.settings
        chosen = assessments[0][4].get('mask_instance')
        if (hasattr(state, 'contact_points') and chosen is not None
                and (target is None or chosen != target.query)):
            from .rf_contact_signals import measure
            measure(state, i, variants[0][0])
        conflict = record.pop('rf_retry_conflict', False)
        correction = getattr(state, 'negative_mask', None)
        if capture is not None and (correction is None or conflict):
            phases.rf_skip(state.image, i, 'retry conflict' if conflict else 'disabled')
            if s.get('rf_contact_mesh'):
                from .rf_mesh_audit import skipped
                skipped(state, record['detector_bounds'], 'retry conflict' if conflict else 'Negative Mask disabled')
        if correction is not None and not conflict:
            revised = correction.correct(i, variants[0], assessments[0], assess, positive, negative, record)
            if revised is not None and locked:
                # Negative Mask may only subtract from the exact exclusive input.
                variant, check = revised
                if (check[4].get('mask_instance') != target.query
                        or np.any(variant[0] & ~variants[0][0])):
                    revised = None
                else:
                    check[4]['rf_exclusive_peers'] = record['rf_peers'].copy()
            if revised is not None:
                variant, check = revised
                options, checks = [variant], [check]
                original = assessments[0]
                report = record['rf_negative_check']
                report['alternative'] = ('original_rejected' if original[3] else 'single_person')
                if original[3] is None and len(state.indices) > 1:
                    # Only offer the very same RF query, with its own validation
                    # and cleanup edits. Never replay a SAM cut on the original.
                    joints = correction.xy[i, correction.valid[i]]
                    lost = int((inside(check[1], joints) & ~inside(original[1], joints)).sum())
                    report.update(alternative='lost_joints' if lost else 'available', alternative_lost_joints=lost)
                    if not lost:
                        options.append(variants[0])
                        checks.append((*original[:4], dict(original[4], rf_original_fallback=True)))
                return options, checks, count + 1
        if locked:
            return variants, assessments, count
        if target is not None and not conflict and all(a[3] for a in assessments):
            from .rf_mask_lifecycle import alternative
            state.trace[index].setdefault('first_rejection', assessments[0][3])
            weak = assessments[0][4].get('recovery_check')
            if weak:
                state.trace[index].setdefault('recovery_check', weak)
            other = alternative(state, index, target, positive, record)
            if other is not None:
                self.pool = [other]
                candidates, checks, extra = select_instances(self, assess, positive, negative)
                count += extra
                passed = any(a[3] is None for a in checks)
                state.trace[index]['second_instance'].update(
                    accepted=passed, reason=None if passed else checks[0][3])
                if passed:
                    return candidates, checks, count
            if weak and assessments[0][3] == 'weak_recovery_mask':
                from .rf_mask_lifecycle import retry_weak
                local_result = retry_weak(state, index, positive, record, weak)
                if local_result:
                    proposal, roi, retry = local_result
                    # A local instance has no query IDs in common with the
                    # original RF pool. Peer protection happened in frame space.
                    self.others = []
                    self.pool = [proposal]
                    candidates, checks, extra = select_instances(self, assess, positive, negative)
                    count += extra
                    if checks[0][3] is None:
                        record.update(rf_roi=roi, rf_peers=[])
                        retry['result'] = 'matched'
                        from .profiling import pipeline_count
                        pipeline_count('rf_retry_weak_mask_matched')
                        return candidates, checks, count
                    retry.update(result='rejected', reason=checks[0][3])
        if not conflict and all(a[3] for a in assessments):
            from .rf_mask_lifecycle import retry_supported
            extra = retry_supported(state,index,positive,negative,record,assessments[0][3])
            if extra:
                proposal, roi, retry = extra
                self.pool,self.others = [proposal],[]
                candidates, checks, additional = select_instances(self, assess, positive, negative)
                count += additional
                if retry['kind'] in ('kim_foreign_core', 'kim_peer_excluded', 'kim_face_crop') and checks[0][3] is None:
                    cleaned = checks[0][1]
                    contaminated = (checks[0][4].get('foreign_prompt_hits')
                                    or any(np.any(cleaned & p.mask) for k, p in state.matches.items() if k != index))
                    required = state.kim_required if retry['kind'] == 'kim_face_crop' else positive
                    if contaminated or not inside(cleaned, required).all():
                        retry.update(result='rejected', reason='foreign_core_in_mask' if contaminated
                                     else 'missing_prompt_support')
                        return variants, assessments, count
                if checks[0][3] is None:
                    if retry['kind'] == 'kim_face_crop':
                        from .rf_face_retry import digest
                        checks[0][4]['rf_face_digest'] = digest(proposal.mask)
                    record.update(rf_roi=roi,rf_peers=[])
                    retry['result']='matched'
                    from .profiling import pipeline_count
                    pipeline_count('rf_kim_supported_matched')
                    return candidates,checks,count
                retry.update(result='rejected',reason=checks[0][3])
                self.others = [p for k,p in state.matches.items() if k!=index and k not in local]
        if conflict and all(a[3] for a in assessments):
            state.trace[index].setdefault('kim_retry_skip', 'ownership_conflict')
        if (
            s['rf_sam_fallback']
            and 'rf_seed' not in record
            and not record.get('rf_fallback')
            and (conflict or all(a[3] for a in assessments))
        ):
            if not budget(state.image, s).admit('rf_sam', record=record):
                record['rf_fallback'] = dict(reason='shared_retry_budget')
                return variants, assessments, count
            variant = state.workflow.prompted(state.image, positive, negative)
            rank, mask, box, reason, edits = assess(variant, sam=True)
            if reason is None and (
                variant[1] < s['rf_sam_score']
                or inside(mask, negative).any()
                or not inside(mask, positive).any()
            ):
                reason = 'sam_support_or_score'
            if reason is None:
                # The last RF trial may have used its own ROI query space.
                # SAM and all expanded proposals share frame coordinates.
                candidate = instances.Proposal(-1, mask, variant[1])
                if any(instances.shared(candidate, peer) > 0.15
                       for k, peer in state.matches.items() if k != index):
                    reason = 'shared_mask_pixels'
            record['rf_fallback'] = dict(
                reason=reason,
                score=float(variant[1]),
                rf_reason='shared_mask_pixels' if conflict else assessments[0][3],
            )
            if not reason:
                return [variant], [(rank, mask, box, None, dict(edits, rf_sam=True))], count + 1
        return variants, assessments, count


class Replay:
    """Rebuild the selected local/full instance and its competing pixels from query IDs."""

    def __init__(self, workflow, image):
        self.workflow, self.image = workflow, image
        self.roi, self.pool, self.angle = None, None, 0

    def predict_record(self, details, points, negative):
        from .rf_workflow import extract

        if details.get('rf_torso_crop'):
            from .rf_torso_crop import replay
            return replay(self.workflow, self.image, details)
        if details.get('rf_sam'):
            return self.workflow.prompted(self.image, points, negative)
        if 'rf_pose' not in details:
            with self.workflow.refined.segmenter.frame(self.image) as source:
                if peers := details.get('rf_overflow_peers'):
                    from .rf_overflow import exclusive_mask
                    return exclusive_mask(source, details.get('mask_instance'), peers)
                return source.predict_instance(details.get('mask_instance'))
        local = details.get('rf_contact_roi')
        roi = local or details.get('rf_roi')
        angle = 0 if roi and not local else details.get('rf_seg_angle', 0)
        if self.pool is None or self.roi != roi or self.angle != angle:
            from .rf_seg_rotation import oriented
            if local:
                from .rf_contact_roi import extract_view
                pool = extract_view(self.workflow, self.image, local, angle)
            else:
                pool = oriented(self.workflow, self.image, angle) if angle else extract(self.workflow, self.image, roi)
            self.pool = {p.query: p for p in pool}
            self.roi, self.angle = roi, angle
        target = self.pool.get(details.get('mask_instance'))
        rivals = details.get('rf_peers', ())
        if target is None or any(k not in self.pool for k in rivals):
            return None
        peers = [self.pool[k] for k in rivals]
        pose = details['rf_pose']
        if 'rf_exclusive_peers' in details:
            if (not rivals or roi or angle or details['rf_exclusive_peers'] != rivals
                    or pose.get('query') != target.query or pose.get('contact_split') != 'exclusive_pose'):
                return None
            mask = instances.exclusive_mask(target, peers)
        elif pose.get('unassigned_query') == target.query:
            mask = instances.exclusive_mask(target, peers)
        else:
            mask = instances.owned_mask(target, peers, self.workflow.settings)
        if 'rf_face_digest' in details:
            from .rf_face_retry import digest
            if digest(mask) != details['rf_face_digest']:
                return None
        if details.get('rf_negative'):
            from .rf_negative_mask import replay
            mask = replay(self.workflow, self.image, mask, details['rf_negative'])
            if mask is None:
                return None
        return mask, target.score
