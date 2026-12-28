"""SapiensID v1 person embeddings anchored to real detected face observations."""
from .profiling import pipeline_count, pipeline_stage, pipeline_timing
import math
from threading import get_ident

from .models import YuNetDetector
from .sapiensid_v1 import EMBEDDING_DIMENSIONS, preprocessing_contract
from .encoder_resize import BodyResize
from .sapiensid_loading import UPSTREAM_COMMIT, load_encoder, load_pose
from .sapiensid_registry import POSE_SHA256, LEGACY_POSE_SHA256, POSE_INFERENCE, MODELS
from .person_association import DEFAULT_HEAD_ERROR, association_rejection, head_error_limit, policy as association_policy

CONTRACT = 'sapiensid-v1-coco17-pose-face-anchor-square384-v4'


def input_contract(config):
    pose = config.data['sapiensid']['pose']
    if pose.get('detector', 'yolo') != 'yolo':
        name = pose['backend']
        if name == 'pmpose' and pose.get('pmpose_variant', 'b') != 'b':
            name += '-' + pose['pmpose_variant']
        return f"sapiensid-v1-{pose['detector']}-{name}-coco17-face-anchor-square384-v1"
    if config.data['sapiensid']['pose'].get('backend', 'yolo') == 'sapiens':
        return 'sapiensid-v1-sapiens-pose-coco17-face-anchor-square384-v1'
    if pose.get('backend') == 'cigpose_l':
        return 'sapiensid-v1-cigpose-l-coco17-face-anchor-square384-v1'
    if config.data['sapiensid']['pose'].get('backend', 'yolo') == 'vitpose_plus_large':
        return 'sapiensid-v1-vitpose-plus-large-coco17-face-anchor-square384-v1'
    if pose.get('backend', 'yolo') == 'pmpose':
        return f"sapiensid-v1-pmpose-{pose.get('pmpose_variant', 'b')}-coco17-face-anchor-square384-v1"
    checksum = config.data['sapiensid']['pose']['sha256'] or POSE_SHA256
    if checksum == LEGACY_POSE_SHA256:
        return 'sapiensid-v1-yolov8-pose-face-anchor-square384-v3'
    return CONTRACT


def identity_contract(config):
    settings = config.data['sapiensid']
    result = {'contract': input_contract(config), 'source_revision': UPSTREAM_COMMIT,
            'face_person_association': association_policy(config),
            'model_variant': settings['model']['variant'],
            'model_sha256': MODELS[settings['model']['variant']]['sha256'],
            'model_yaml_sha256': settings['model']['model_yaml_sha256'],
            'pose_sha256': settings['pose']['sha256'] or POSE_SHA256,
            'pose_inference': POSE_INFERENCE, 'preprocessing': preprocessing_contract(config.data),
            'person_score_threshold': settings['pose']['score_threshold'],
            'keypoint_score_threshold': settings['pose']['keypoint_score_threshold'],
            'person_nms_threshold': settings['pose']['nms_threshold'],
            'max_people_per_frame': settings['pose']['max_people_per_frame']}
    if settings['pose'].get('detector', 'yolo') != 'yolo':
        from .person_detector import contract as detector_contract
        result['person_detector'] = detector_contract(settings['pose']['detector'])
        result.pop('pose_sha256')
        result.pop('pose_inference')
    if settings['pose'].get('backend','yolo')=='rtmo':
        from .rtmo_registry import contract as rtmo_contract
        result['person_detector']=rtmo_contract(settings['pose'])
    if settings['pose'].get('backend', 'yolo') == 'vitpose_plus_large':
        from .vitpose_registry import contract as vitpose_contract
        result['pose_refiner'] = vitpose_contract(settings['pose'])
    elif settings['pose'].get('backend') == 'cigpose_l':
        from .cigpose_registry import configured_contract
        result['pose_refiner'] = configured_contract(config)
    elif settings['pose'].get('backend', 'yolo') == 'sapiens':
        from .sapiens_pose_registry import configured_contract as sapiens_contract
        result['pose_refiner'] = sapiens_contract(config)
    elif settings['pose'].get('backend', 'yolo') == 'pmpose':
        from .pmpose_registry import contract as pmpose_contract
        result['pose_refiner'] = pmpose_contract(settings['pose'])
    if settings['pose'].get('backend', 'yolo') in ('vitpose_plus_large', 'sapiens', 'cigpose_l', 'rtmo') and settings['pose'].get('refinement',{}).get('enabled'):
        from .pose_refinement_config import generic_contract
        result['pose_mask'] = generic_contract(config)
    if settings['pose'].get('backend','yolo')!='pmpose' and settings['pose'].get('deduplication',{}).get('enabled'):
        from .pose_deduplication_config import contract
        result['pose_deduplication']=contract(settings['pose']['deduplication'])
    from .inference_precision import contract as precision_contract
    result.update(precision_contract(config))
    return result


def association_choices(faces, people, head_error=DEFAULT_HEAD_ERROR, *, mask_proofs=None, masks=None):
    """Require unique face -> person and person -> face head-region membership.

    Contained faces need a measured nose/eye inside the face box. Partially
    contained faces additionally need corresponding landmark agreement.
    Person-box overlap alone cannot establish ownership. Ambiguity is withheld;
    neither detector confidence nor ordering breaks a cross-person tie.
    """
    choices = []
    masks = {} if masks is None else masks
    for i, face in enumerate(faces):
        candidates, mismatches = [], []
        for j, person in enumerate(people):
            reason = association_rejection(face, person, head_error)
            if reason is None:
                candidates.append(j)
            elif reason == 'head_landmark_mismatch':
                mismatches.append(j)
        # Tightening the YAML tolerance must also disable profile recovery.
        if not candidates and len(mismatches) == 1 and DEFAULT_HEAD_ERROR <= head_error < 1/3:
            from .profile_association import profile_match
            j = mismatches[0]
            proof = profile_match(face, people[j], faces, people, masks)
            if proof is not None:
                candidates.append(j)
                if mask_proofs is not None:
                    mask_proofs[i] = proof
        choices.append(candidates)
    return choices


def associate(faces, people, head_error=DEFAULT_HEAD_ERROR):
    from .person_association import resolve
    return resolve(faces, people, association_choices(faces, people, head_error), head_error)


from .person_geometry import adjust_pose, body_points


class SapiensIDFaces(YuNetDetector):
    dimensions = EMBEDDING_DIMENSIONS

    def __init__(self, config, paths, *, load_identity=True, load_detector=True):
        self.encoder = self.pose = self.pose_refiner = None
        self._person_frame = None
        self._prepared_frames = {}
        self.owner = get_ident()
        try:
            self.config=config
            self.resize = BodyResize.from_data(config.data)
            self.provenance={}
            self.detector=self.ort_detector=None
            self.has_detector=load_detector
            if load_detector:
                super().__init__(config, paths)
            else:
                from .kim_blur import Estimator
                self.kim_blur = getattr(paths, 'kim_blur', None) or Estimator(config)
            from .sapiensid_inference import resolve_device
            from .resident_models import BatchedPoseStage, Encoder, Stage, current
            lazy=current() is not None
            if lazy:
                self.device=str(resolve_device(config.data['models']['device']))
                if load_identity:self.encoder=Encoder(config,lambda:load_encoder(config),self.device)
                self.pose=Stage('person_detector',lambda:load_pose(config),self.device)
            else:
                if load_identity:self.encoder=load_encoder(config)
                self.device=str(self.encoder.device if self.encoder else resolve_device(config.data['models']['device']))
                self.pose=load_pose(config)
            pose_settings = config.data['sapiensid']['pose']
            backend = pose_settings['backend']
            if backend in ('vitpose_plus_large', 'sapiens', 'cigpose_l'):
                if backend == 'vitpose_plus_large':
                    from .vitpose_pose import batch_size as vitpose_batch_size, load
                    people_per_batch = vitpose_batch_size(pose_settings)
                elif backend == 'cigpose_l':
                    from .cigpose_pose import load
                    people_per_batch = pose_settings['cigpose_batch_size']
                else:
                    from .sapiens_pose import load
                    people_per_batch = pose_settings['sapiens_batch_size']
                self.pose_refiner = (
                    BatchedPoseStage('pose_refiner', lambda: load(config, self.device),
                                     self.device, batch_size=people_per_batch)
                    if lazy else load(config, self.device)
                )
                if backend == 'cigpose_l':
                    from .cached_pose import RawCIGPose
                    self.pose_refiner = RawCIGPose(self.pose_refiner, config, self.device)
                if backend == 'sapiens':
                    from .cached_pose import RawSapiens
                    self.pose_refiner = RawSapiens(self.pose_refiner, config, self.device)
            elif backend == 'pmpose':
                from .pmpose_pose import load
                self.pose_refiner = Stage('pose_refiner',lambda:load(config,self.device),self.device) if lazy else load(config,self.device)
            if backend == 'rtmo' and pose_settings['refinement']['enabled']:
                from .rtmo_detector import SeededPose
                self.pose_refiner=SeededPose()
            if (self.pose_refiner is not None and backend != 'pmpose'
                    and (pose_settings['refinement']['enabled'] or pose_settings['deduplication']['enabled'])):
                from .pose_masks import wrap
                self.pose_refiner = wrap(self.pose_refiner, config, self.device)
            if self.pose_refiner is not None:
                from .cached_pose import Pose
                self.pose_refiner=Pose(self.pose_refiner,config,self.device)
            self.provenance['recognizer'] = identity_contract(config)
        except BaseException:
            self.close()
            raise

    def _owner(self):
        if get_ident() != self.owner:
            raise RuntimeError('SapiensID inference must remain on its owning thread.')

    def detect(self, image, faces=None, *, force_pose=False, _defer=None, _result=None):
        """Detect faces/people; visual audits can inspect pose even without faces."""
        self._owner()
        if faces is None and not self.has_detector:
            raise ValueError('Supplemental collection requires retained face detections.')
        faces = super().detect(image) if faces is None else faces
        prepared = self._prepared_frames.pop(id(image), None)
        if prepared is not None:
            original, expected_faces, people = prepared
            if original is not image or [tuple(f.row) for f in faces] != [tuple(f.row) for f in expected_faces]:
                raise ValueError('Prepared pose frame changed before consumption.')
            return self._activate(image, faces, people)
        # Prepared frames return above. Neighbour lookups use force_pose and
        # must not inflate the denominator for per-source-frame costs.
        source_frame = not force_pose and self.config.data['sapiensid']['pose'].get('backend') == 'sapiens'
        if source_frame:
            pipeline_count('sapiens_pose_source_frames')
        people = []
        if force_pose or faces or self.config.data['sapiensid']['collection']['enabled']:
            settings = self.config.data['sapiensid']
            results = self._predict_pose(image) if _result is None else [_result]
            if len(results) != 1:
                raise ValueError('SapiensID pose detector returned an invalid frame count.')
            result = results[0]
            import numpy as np
            boxes = result.boxes.xyxy.detach().cpu().numpy()
            scores = result.boxes.conf.detach().cpu().numpy()
            if (scores.ndim != 1 or boxes.shape != (len(scores), 4)
                    or any(not np.isfinite(a).all() for a in (boxes, scores))
                    or np.any((scores < 0) | (scores > 1))):
                raise ValueError('SapiensID pose detector returned malformed/non-finite geometry.')
            if len(boxes) > settings['pose']['max_people_per_frame']*(2 if settings['pose']['deduplication']['enabled'] else 1):
                raise ValueError('SapiensID pose detector exceeded the configured result count.')
            selected, bounds = [], []
            for index, (box, score) in enumerate(zip(boxes, scores)):
                if score <= settings['pose']['score_threshold']:
                    continue
                left, top = max(0, math.floor(box[0])), max(0, math.floor(box[1]))
                right, bottom = min(image.width, math.ceil(box[2])), min(image.height, math.ceil(box[3]))
                if left >= right or top >= bottom:
                    raise ValueError('SapiensID pose detector returned an empty person box.')
                selected.append(index)
                bounds.append([left, top, right, bottom])
            if source_frame:
                pipeline_count('sapiens_pose_detected_boxes', len(bounds))
            image._rf_detection_skipped = False
            from .rf_detector_retry import candidates
            image._rf_detector_candidates = candidates(settings['pose'], image.size, boxes, scores, selected, bounds)
            parents = getattr(result, 'reserve_parents', None)
            from . import detection_phases as phases
            phases.boxes(image, bounds)
            image._pose_reserves = {} if parents is None else {
                k:selected.index(int(parents[i])) for k,i in enumerate(selected) if int(parents[i]) in selected}
            if settings['pose']['backend']=='rtmo' and self.pose_refiner is not None:
                image._rtmo_points=(bounds,result.keypoints.xy.detach().cpu().numpy()[selected],
                                    result.keypoints.conf.detach().cpu().numpy()[selected])
            if self.pose_refiner is not None:
                if _defer is not None:
                    _defer.append((image, faces, bounds, [float(scores[i]) for i in selected]))
                    return faces
                from .prompt_recovery import face_inputs
                with pipeline_timing('pose_estimation'), face_inputs([(image, faces)]):
                    prediction = self.pose_refiner.predict(image, bounds)
            else:
                points = result.keypoints.xy.detach().cpu().numpy()
                confidences = result.keypoints.conf.detach().cpu().numpy()
                if (points.shape != (len(scores), 17, 2) or confidences.shape != (len(scores), 17)
                        or any(not np.isfinite(a).all() for a in (points, confidences))
                        or np.any((confidences < 0) | (confidences > 1))):
                    raise ValueError('SapiensID pose detector returned malformed COCO17 geometry.')
                points, confidences = points[selected], confidences[selected]
                prediction = points, confidences
            if len(prediction) <= 3:
                phases.pose(image, 'Initial keypoints (before output filters)', bounds, prediction)
            people = self._people(bounds, [float(scores[i]) for i in selected], *prediction)
            phases.output_people(image, people, prediction=prediction, settings=settings['pose'])
        if _defer is not None:
            image._rf_detector_candidates = None
            image._rf_detection_skipped = True
            _defer.append((image, faces, [], []))
            return faces
        return self._activate(image, faces, people)

    def _people(self, bounds, scores, points, confidences, probabilities=None, refinements=None, deduplication=None):
        import numpy as np
        settings = self.config.data['sapiensid']['pose']
        extra = bool(refinements and 'rf_additional_score' in refinements[-1])
        if extra:
            from .pose_refinement_config import additional_instance
            last = refinements[-1]
            score = last['rf_additional_score']
            policy = settings['refinement']
            query = last.get('mask_instance')
            if (not additional_instance(policy) or len(refinements) != len(bounds)+1 or len(bounds)<2
                    or len(refinements)>min(policy['rf_max_instances'], settings['max_people_per_frame'])
                    or not policy['min_mask_score'] <= score <= 1 or not last.get('mask_valid')
                    or type(query) is not int or query < 0
                    or last.get('rf_pose',{}).get('unassigned_query') != query):
                raise ValueError('Unexpected RF additional instance.')
            bounds = [*bounds, last['detector_bounds']]
            scores = [*scores, score]
        local = bool(refinements and 'rf_local_score' in refinements[0])
        if local:
            from .rf_contact import sources
            bounds, scores = sources(settings, bounds, scores, refinements)
        recovered = bool(refinements and 'rf_recovered_score' in refinements[0])
        if recovered:
            from .rf_detector_retry import threshold
            adaptive = 'rf_detector_retry' in refinements[0]
            enabled = threshold(settings) if adaptive else settings['refinement'].get('rf_recover_pair')
            if (not enabled or len(bounds) > 1
                    or len(refinements) != 2 or settings['max_people_per_frame'] < 2):
                raise ValueError('Unexpected RF pair recovery.')
            bounds = [record['detector_bounds'] for record in refinements]
            scores = [record['rf_recovered_score'] for record in refinements]
            if any(not 0 <= score <= 1 for score in scores):
                raise ValueError('Invalid RF pair confidence.')
        if deduplication is not None:
            kept = deduplication['kept_indices']
            suppressed = deduplication['suppressed_by']
            if (not settings.get('deduplication', {}).get('enabled')
                    or len(scores) != len(bounds) or len(suppressed) != len(bounds)
                    or any(type(i) is not int or not 0 <= i < len(bounds) for i in kept)
                    or kept != sorted(set(kept)) or bool(bounds) != bool(kept)
                    or any((representative is not None if i in kept else
                            type(representative) is not int or representative not in kept)
                           for i, representative in enumerate(suppressed))):
                raise ValueError('Unexpected PMPose deduplication selection metadata.')
            if 'audit' in deduplication:
                for row, score in zip(deduplication['audit']['detections'], scores):
                    i = row['detector_index']
                    segment = ((recovered and not adaptive) or (local and i < 2)
                               or (extra and i == len(bounds)-1))
                    row['segmentation_score' if segment else 'detector_score'] = float(score)
            bounds, scores = [bounds[i] for i in kept], [scores[i] for i in kept]
        if (points.shape != (len(bounds),17,2) or confidences.shape != (len(bounds),17)
                or any(not np.isfinite(a).all() for a in (points,confidences))
                or np.any((confidences<0)|(confidences>1))):
            raise ValueError('SapiensID pose detector returned malformed/non-finite geometry.')
        if settings.get('backend') == 'pmpose':
            if (not isinstance(probabilities, dict) or set(probabilities) not in ({'presence', 'visibility'}, {'presence', 'visibility', 'flip_agreement'},
                    {'presence','visibility','flip_agreement','alt_x','alt_y','alt_strength'}) or
                    any(not isinstance(v, np.ndarray) or v.shape != (len(bounds), 17)
                        or not np.isfinite(v).all() or np.any((v < 0) | (v > 1))
                        for v in probabilities.values())):
                raise ValueError('PMPose requires separate finite presence and visibility probabilities.')
        if refinements is not None:
            if (not settings.get('refinement', {}).get('enabled', False) or
                    len(refinements) != len(bounds)):
                raise ValueError('Unexpected PMPose refinement metadata.')
            for original, record in zip(bounds, refinements):
                box = np.asarray(record['bounds'])
                if (record['detector_bounds'] != list(original) or box.shape != (4,) or
                        not np.isfinite(box).all() or np.any(box[2:] <= box[:2]) or
                        np.any(box[:2] > original[:2]) or np.any(box[2:] < original[2:])):
                    raise ValueError('PMPose refinement returned invalid expanded bounds.')
            bounds = [record['bounds'] for record in refinements]
        people = []
        for index, (box, score, raw, confidence) in enumerate(zip(bounds, scores, points, confidences)):
            left, top, right, bottom = box
            kps = raw.copy()
            usable = (confidence > settings['keypoint_score_threshold']) & (kps >= 0).all(axis=1)
            usable &= (kps[:,0]>=left)&(kps[:,0]<right)&(kps[:,1]>=top)&(kps[:,1]<bottom)
            details = dict(keypoint_scores=confidence.tolist(), keypoint_score_kind='confidence',
                           keypoint_visibility_measured=False)
            if settings.get('backend') == 'cigpose_l':
                details['keypoint_score_kind'] = 'simcc_confidence'
            if settings.get('backend') == 'pmpose':
                details = dict(keypoint_scores=confidence.tolist(), keypoint_score_kind='expected_oks', keypoint_visibility_measured=True)
                for key in ('presence', 'visibility'):
                    values = probabilities[key][index]
                    details['keypoint_' + key] = values.tolist()
                    threshold = settings['pmpose_' + key + '_threshold']
                    if threshold > 0:
                        usable &= values > threshold
            from .mask_usage import applications
            details['mask_usage'] = applications(settings['refinement'], generic=settings['backend'] != 'pmpose')
            kps[~usable] = -1
            if refinements is not None:
                details['pose_refinement'] = refinements[index]
                if local and index < 2:
                    details['score_source'] = 'rf_segmentation'
                if recovered:
                    details['score_source'] = 'rf_detector' if adaptive else 'rf_segmentation'
                if extra and index == len(refinements)-1:
                    details['score_source'] = 'rf_segmentation'
                if 'rf_seed' in refinements[index]:
                    details['mask_usage'] = refinements[index]['mask_usage']
            from .joint_evidence import states
            details['keypoint_states']=states(usable,details,refinements[index] if refinements else {})
            if deduplication is not None:
                original = kept[index]
                details['pose_deduplication'] = dict(detector_index=original,
                    suppressed_detector_indices=[i for i, representative in enumerate(suppressed)
                                                 if representative == original])
                for fragment in deduplication.get('copied_fragments', ()):
                    if fragment['person_index'] == index:
                        details['pose_deduplication']['copied_fragment'] = fragment
                        for joint in fragment['withheld_indices']:
                            details['keypoint_states'][joint] = 'conflicted'
            people.append(dict(bounds=box,keypoints=kps.tolist(),score=float(score),**details))
        return people

    def _predict_pose(self, source):
        from .inference_cache import current
        if current() is None:return self._predict_pose_raw(source)
        from .cached_pose import detections
        return detections(self,source if isinstance(source,list) else [source],self._predict_pose_raw)

    @pipeline_stage('person_detection')
    def _predict_pose_raw(self, source):
        settings = self.config.data['sapiensid']['pose']
        from .profiling import count
        count('person_detector_batches')
        count('person_detector_frames', len(source) if isinstance(source,list) else 1)
        # YOLO selects its one-to-many head; D-FINE applies person-only NMS.
        reserve = (settings['backend']=='pmpose' and settings['deduplication']['enabled']
                   and settings['detector']!='rfdetr_xl')
        from .rf_detector_retry import threshold
        floor = threshold(settings)
        values = self.pose.predict(source=source, device=self.device, verbose=False, nms=True,
            conf=settings['score_threshold'], iou=settings['deduplication']['contact_max_iou'] if reserve else settings['nms_threshold'],
            max_det=settings['max_people_per_frame']*(2 if reserve else 1),
            **({'retry_score': floor} if floor else {}),
            **({'contact_retry': True} if floor and settings['refinement'].get('rf_contact_recovery') else {}))
        if reserve:
            from .contact_reserves import select
            values = [select(v,settings['nms_threshold'],settings['max_people_per_frame'],
                             contact_max_iou=settings['deduplication']['contact_max_iou']) for v in values]
        return values

    @property
    def pose_window(self):
        from .pose_window import frames
        return frames(self.config, self.config.data['sapiensid']['pose']['batch_size'])

    def detect_many(self, frames):
        self._owner()
        if self._prepared_frames:
            raise RuntimeError('Consume prepared pose frames before preparing another batch.')
        frames=list(frames)
        if len({id(image) for image,_ in frames})!=len(frames):
            raise ValueError('Pose batch must contain distinct frame objects.')
        resolved=[];groups={}
        for image,faces in frames:
            if faces is None:
                if not self.has_detector:
                    raise ValueError('Supplemental collection requires retained face detections.')
                faces=super().detect(image)
            resolved.append((image,faces))
            if faces or self.config.data['sapiensid']['collection']['enabled']:
                # Equal shapes preserve YOLO's single-frame rectangular padding.
                groups.setdefault(image.size,[]).append(image)
        detections={};maximum=self.config.data['sapiensid']['pose']['batch_size']
        for images in groups.values():
            for start in range(0,len(images),maximum):
                batch=images[start:start+maximum]
                outputs=self._predict_pose(batch)
                if len(outputs)!=len(batch):
                    raise ValueError('SapiensID pose detector returned an invalid frame count.')
                detections.update((id(image),result) for image,result in zip(batch,outputs))
        batched=self.pose_refiner is not None and callable(getattr(self.pose_refiner,'predict_many',None))
        deferred=[];prepared={}
        for image,faces in resolved:
            self.detect(image,faces=faces,_result=detections.get(id(image)),_defer=deferred if batched else None)
            if not batched:prepared[id(image)]=image,faces,self.frame_people
        if batched:
            from .prompt_recovery import face_inputs
            with pipeline_timing('pose_estimation'), face_inputs((image, faces) for image, faces, _, _ in deferred):
                predictions=self.pose_refiner.predict_many([(image,bounds) for image,_,bounds,_ in deferred])
            if len(predictions)!=len(deferred):
                raise ValueError('Pose refiner returned an invalid frame count.')
            for (image,faces,bounds,scores),prediction in zip(deferred,predictions):
                prepared[id(image)]=image,faces,self._people(bounds,scores,*prediction)
                from .detection_phases import output_people
                output_people(image, prepared[id(image)][2], prediction=prediction,
                              settings=self.config.data['sapiensid']['pose'])
        self._prepared_frames=prepared

    def _activate(self, image, faces, people):
        from .crowded_retry import retry_people
        people = retry_people(self, image, faces, people)
        from .crowd_context import remember
        remember(self,image,people)
        head_error = head_error_limit(getattr(self, 'config', None))
        matches = associate(faces, people, head_error)
        from . import contact_faces
        if len(people) >= 2 and faces and contact_faces.enabled(self.config):
            contact_faces.guard_body_inputs(faces, people, matches, image.size, head_error)
        self.frame_people, self.face_matches = people, matches
        self._person_frame = image, {tuple(face.row): people[index] if index is not None else None
                                     for face, index in zip(faces, matches)}
        return faces

    def _person(self, image, face):
        if self._person_frame is None or self._person_frame[0] is not image:
            self.detect(image)
        return self._person_frame[1].get(tuple(face.row))

    def observation_quality(self, image, face):
        self._owner()
        person = self._person(image, face)
        from .body_collection import inspection_quality, kim_quality, public_person, quality
        measured, reason = {}, 'person_face_association_unavailable'
        if person:
            settings = self.config.data['sapiensid']['collection']
            measured, _ = quality(image, person, self.frame_people, settings, self.resize)
            measured, reason = kim_quality(self, image, person, self.config, measured)
            if person.get('pose_refinement', {}).get('pose_ownership_blocked'):
                reason = 'person_pose_ownership_conflict'
            if reason is None and settings.get('measure_kim_blur'):
                from .sharpness_gates import failure
                if metric := failure(measured, settings):
                    reason = 'person_' + metric
        return {'identity_input': input_contract(self.config), 'person': public_person(person),
                'quality': inspection_quality(measured, self.config), 'identity_rejection': reason}

    def _person_geometry(self, image, face):
        import numpy as np
        self._owner()
        person = self._person(image, face)
        if person is None:
            raise ValueError('SapiensID requires an unambiguous measured face/person association.')
        return self.person_geometry(image, person, face)

    def person_geometry(self, image, person, face=None):
        import numpy as np
        self._owner()
        left, top, right, bottom = person['bounds']
        points = body_points(person)
        points.extend([[x-left, y-top] for x,y in face.landmarks] if face is not None else [[-1.,-1.]]*5)
        # Face/person detectors can disagree at the crop boundary even after a
        # unique association. Omit out-of-crop measurements, never clamp them
        # into fabricated border landmarks. Check in the same float32 domain
        # as prepare_person_input: rounding can put a point on the excluded
        # right/bottom edge. All inference and audit paths share this geometry.
        points = np.asarray(points, dtype=np.float32)
        if points.shape != (22, 2) or not np.isfinite(points).all():
            raise ValueError('SapiensID requires 22 finite pixel landmark pairs.')
        outside = ((points < 0) | (points >= [right-left, bottom-top])).any(axis=1)
        points[outside] = -1
        return person['bounds'], points.tolist()

    def person_input(self, image, face):
        value = self._person_geometry(image,face)
        mask = self._person(image,face).get('pose_refinement', {}).get('encoder_mask')
        return (*value,mask) if mask else value

    @pipeline_stage('body_embedding')
    def embed_inputs(self, prepared):
        self._owner()
        return self.encoder.embed_prepared(prepared)

    def embed(self, image, face):
        return self.embed_faces(image,[face])[0]

    def embed_faces(self, image, faces):
        from contextlib import ExitStack
        self._owner()
        if self.encoder is None:
            raise RuntimeError('The alignment audit does not load a recognition encoder.')
        if not 1<=len(faces)<=self.encoder.max_batch_size:
            raise ValueError('SapiensID face batch exceeds the configured limit.')
        with ExitStack() as stack:
            persons=[]
            for face in faces:
                bounds,points=self._person_geometry(image,face)
                from .person_geometry import encoder_crop
                mask = self._person(image,face).get('pose_refinement', {}).get('encoder_mask')
                persons.append((stack.enter_context(encoder_crop(image,bounds,mask)),points))
            return self.encoder.embed_person_batch(persons)

    def audit_input(self, image, face):
        from .sapiensid_v1 import prepare_person_input
        bounds, points = self._person_geometry(image, face)
        from .person_geometry import encoder_crop
        mask = self._person(image,face).get('pose_refinement', {}).get('encoder_mask')
        with encoder_crop(image,bounds,mask) as crop:
            return prepare_person_input(crop, points, self.resize)


    def release_frame(self, previous):
        super().release_frame(previous)
        self._person_frame = None

    def close(self):
        self._owner()
        self._person_frame = None
        self._prepared_frames.clear()
        detector,self.pose=self.pose,None
        refiner=self.pose_refiner
        self.pose_refiner = None
        try:
            from stash_ai.runtime.cleanup import cleanup
            actions=[]
            from .resident_models import Stage
            if isinstance(detector,Stage):actions.append(('close person detector',detector.close))
            if refiner is not None and callable(getattr(refiner,'close',None)):actions.append(('close pose refiner',refiner.close))
            if self.encoder is not None:actions.append(('close person encoder',self.encoder.close))
            cleanup(actions)
        finally:
            self.encoder = None
            super().close()
