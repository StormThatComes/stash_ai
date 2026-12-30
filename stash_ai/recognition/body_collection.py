"""Prepare all detected people once, optionally sharing their evidence with a face."""
import hashlib
import numpy as np

from .pose_refinement_config import retained_head_retry
from .encoder_resize import BodyResize
from .profiling import pipeline_timing
from . import body_quality_cache
from .body_observations import contract, identifier


def _pixels(image,bounds,mask=None, *, measure=True, encoder_mask=None, resize=BodyResize()):
    left,top,right,bottom=bounds
    with image.crop(bounds) as crop, crop.convert('RGB') as rgb, rgb.convert('L') as gray:
        measured=None
        if measure:
            from .model_input_quality import body
            measured=body(rgb,mask,encoder_mask,resize)
            from .blur_quality import score
            measured['portrait_sharpness'] = body_quality_cache.portrait(
                np.asarray(gray,dtype=np.float32),mask,score)
        pixel_digest=hashlib.sha256(str(rgb.size).encode('ascii')+rgb.tobytes()).hexdigest()
        with gray.resize((9,8)) as thumb:
            small=np.asarray(thumb)
            bits=(small[:,1:]>small[:,:-1]).flatten()
            appearance_hash=format(sum(int(v)<<i for i,v in enumerate(bits)),'016x')
    return measured,pixel_digest,appearance_hash


def quality(image,person,people,settings,resize=BodyResize(), *, masks=None):
    from .inference_cache import many
    from .person_geometry import body_points
    joints = body_points(person, anatomical=True)
    bounds=person['bounds'];left,top,right,bottom=bounds
    from .mask_usage import uses
    packed = person.get('pose_refinement',{}).get('encoder_mask') if uses(person, 'body_encoder_input') else None
    from .body_overlap import foreground_mask
    from .person_geometry import unpack_mask
    with pipeline_timing('body_quality_masks'):
        foreground = foreground_mask(person) if masks is None else masks[id(person)]
        masked_sharpness = uses(person, 'sharpness')
        mask = foreground[0] if foreground is not None and masked_sharpness else None
        encoder_mask = unpack_mask(packed,right-left,bottom-top) if packed else None
    # The measurement region and the encoder foreground are independent inputs.
    if mask is not None or packed:
        # Cache only pixel-derived measurements. Admission, peer overlap,
        # pose quality and all per-cue metadata are evaluated below.
        key = body_quality_cache.aggregate(resize, True)
        sharp,pixel_digest,appearance_hash = many(
            'body_quality', key, [(image, bounds, mask, encoder_mask)],
            lambda values: [_pixels(pixels, box, region, encoder_mask=encoder, resize=resize)
                            for pixels, box, region, encoder in values])[0]
    else:
        key = body_quality_cache.aggregate(resize, False)
        sharp,pixel_digest,appearance_hash=many('body_quality',key,[(image,bounds)],
            lambda values:[_pixels(pixels,box,resize=resize) for pixels,box in values])[0]
    source_pixel_digest = pixel_digest
    if packed:
        pixel_digest,appearance_hash = body_quality_cache.signature(
            image, bounds, packed, source_pixel_digest, _pixels)
    if masked_sharpness and mask is None:
        sharp=dict(sharp,crop_sharpness=sharp.get('sharpness'),sharpness=0.,sharpness_normalized=0.,
                   portrait_sharpness=0.,sharpness_pixels=0, focus_sharpness=None, motion_sharpness=None,
                   directional_sharpness=None, directional_sharpness_angle=None, directional_sharpness_tiles=0,
                   detail_sharpness=None, detail_sharpness_tiles=0, sharpness_preview=None,
                   sharpness_confidence=0., sharpness_split_status='unavailable',
                   sharpness_split_reason='mask_unavailable', sharpness_split_diagnostics=None)
    if not masked_sharpness:
        from .body_edge_width import empty
        from .sharpness_gates import BODY_EDGE_METHOD
        sharp = dict(sharp, body_edge_width=dict(method=BODY_EDGE_METHOD,
                     interior=empty('mask_disabled'), outline=empty('mask_disabled')))
    else:
        sharp = dict(sharp)  # Keep the cached pixel measurements independent of this detection.
    sharp['sharpness_method']=('sam_mask' if mask is not None else 'unavailable') if masked_sharpness else 'person_crop'
    from .body_overlap import measure
    overlaps=measure(person,people,report_above=settings['max_overlap'],masks=masks,audit=True)
    detected=sum(x>=0 and y>=0 for x,y in person['keypoints'])
    points=sum(x >= 0 and y >= 0 for x, y in joints)
    border=sum((left==0,top==0,right==image.width,bottom==image.height))
    details = person.get('pose_refinement', {})
    if 'mask_applied' in details:
        details['mask_applied'].update(sharpness=mask is not None,
            body_encoder_input=bool(packed), overlap=uses(person, 'overlap') and foreground is not None)
    measured=dict(pixel_digest=pixel_digest,appearance_hash=appearance_hash,width=right-left,height=bottom-top,
                  keypoints=points,detected_keypoints=detected,border_edges=border,**sharp,**overlaps)
    if details.get('pose_ownership_blocked'):
        measured['pose_ownership_blocked'] = True
    if packed:
        measured['foreground_hash'] = appearance_hash
        # Matching uses the masked input digest. VTT inspection verifies the original pixels.
        measured['source_pixel_digest'] = source_pixel_digest
    return measured, next(_quality_failures(measured, settings), None)


def _quality_failures(measured, settings):
    """Apply the current policy to a measurement without changing its contents."""
    from .body_overlap import admission_overlap
    from .sharpness_gates import failure, requires_pixels
    if measured.get('pose_ownership_blocked'):
        yield 'person_pose_ownership_conflict'
    if min(measured['width'], measured['height']) < settings['min_person_pixels']:
        yield 'person_pixels'
    if (not measured.get('sharpness_pixels') and requires_pixels(settings)
            and not settings.get('measure_kim_blur')):
        yield 'person_sharpness_mask_unavailable'
    if blur_failure := failure(measured, settings):
        yield 'person_' + blur_failure
    if measured['keypoints'] < settings['min_keypoints']:
        yield 'person_keypoints'
    overlap = admission_overlap(measured)
    if overlap is not None and overlap > settings['max_overlap']:
        yield 'person_overlap'


def _collection_record(measured, settings, kim=None, *, quality_passed=False):
    """Keep admission diagnostics on the observation, separate from reusable measurements."""
    from . import kim_policy
    failures = []
    if not quality_passed and {'width', 'height', 'keypoints'} <= measured.keys():
        failures.extend(_quality_failures(measured, settings))
    result = dict(measured, collection_failures=failures)
    if settings.get('measure_kim_blur'):
        result['kim_blur'] = kim
        failures.extend(kim_policy.failure_codes(kim, settings))
        if 'person_kim_blur_unavailable' in failures:
            other = set(failures)-{'person_kim_blur_unavailable'}
            result['kim_recovery'] = ('mask_only' if not other else
                'pose_required' if other=={'person_keypoints'} else 'other_gates')
    return result


def kim_quality(model, image, person, config, measured, *, masks=None):
    settings = config.data['sapiensid']['collection']
    if not settings.get('measure_kim_blur'):
        return _collection_record(measured, settings), None
    from .kim_policy import failure
    record = _kim_input(getattr(model, 'kim_blur', None), image, person, config, masks)
    failed = failure(record, settings)
    return _collection_record(measured, settings, record), 'person_' + failed if failed else None


def _kim_input(estimator, image, person, config, masks):
    from . import kim_blur
    from .body_overlap import foreground_mask
    from .mask_usage import uses
    masked = config.data['sapiensid']['pose']['refinement']['enabled'] and uses(person, 'sharpness')
    foreground = (masks[id(person)] if masks is not None else foreground_mask(person)) if masked else None
    return kim_blur.body(estimator, image, person, foreground, masked=masked)


def inspection_quality(measured, config):
    kim = measured.get('kim_blur')
    if (kim and kim.get('region') == 'sam_mask' and 'preview' in kim
            and not config.data['sapiensid']['storage']['retain_body_masks']):
        measured = dict(measured, kim_blur={k:v for k,v in kim.items() if k != 'preview'})
    recipe = measured.get('sharpness_preview')
    if (recipe and not config.data['sapiensid']['storage']['retain_body_masks']
            and (measured.get('sharpness_method') == 'sam_mask' or recipe.get('masked_input') or 'encoder_mask' in recipe)):
        return dict(measured, sharpness_preview=None, sharpness_preview_status='mask_retention_disabled')
    return measured


def foreground_mask_available(person):
    from .body_overlap import foreground_mask
    return foreground_mask(person) is not None


def public_person(person):
    """Keep frame-local quality/encoder masks out of observation metadata."""
    masks = {'encoder_mask', 'overlap_mask'}
    if person is None or not masks.intersection(person.get('pose_refinement', {})):
        return person
    details = {k:v for k,v in person['pose_refinement'].items() if k not in masks}
    return dict(person, pose_refinement=details)


def isolated_torso(person, people):
    from .track_geometry import torso_points
    points = torso_points(person)
    if len(people)<2 or len(points)<3:
        return False
    def inside(point, box):
        x,y = point
        return box[0]<=x<=box[2] and box[1]<=y<=box[3]
    if not all(inside(point, person['bounds']) for point in points.values()):
        return False
    for peer in people:
        if peer is person:
            continue
        foreign = torso_points(peer)
        if (len(foreign)<3 or any(inside(p, peer['bounds']) for p in points.values())
                or any(inside(p, person['bounds']) for p in foreign.values())):
            return False
    return True


def collect(pipeline,db,model,config,scan,cue,seconds,image,rows,faces, *, expected=None, captured=None, kim_records=None):
    expected=expected or contract(config)
    if captured is None:
        people, matches = model.frame_people, model.face_matches
    else:
        people, matches, measurements, *prepared_masks = captured
    from .sapiensid_backend import association_choices
    from .person_association import head_error_limit
    head_error = head_error_limit(config)
    settings=config.data['sapiensid']['collection']
    resize=BodyResize.from_data(config.data)
    from .body_overlap import cue_masks
    masks = prepared_masks[0] if captured is not None and prepared_masks else cue_masks(people)
    profile_links = {}
    choices = association_choices(faces, people, head_error, mask_proofs=profile_links, masks=masks)
    if captured is None and len(people)>1 and config.data['execution']['scan_cpu_workers']>1:
        def measure(pixels, person):
            return quality(pixels,person,people,settings,resize,masks=masks)
        measurements=list(pipeline.stage.ordered(measure,image,people,extra=16384))
    elif captured is None:measurements=[quality(image,person,people,settings,resize,masks=masks) for person in people]
    if people and image is not None:
        from .body_perspectives import frame_signature, orientation
        captured = getattr(image, '_recognition_cue_signature', None)
        signature = captured[2] if captured and captured[0]==cue else frame_signature(image)
        for person, (measurement, _) in zip(people, measurements):
            from .cue_origin import record as record_origin
            record_origin(image,measurement)
            measurement['frame_signature'] = signature
            measurement['frame_size'] = list(image.size)
            if captured and captured[0]==cue and captured[1] is not None:
                measurement['view_shot'] = captured[1]
                measurement['transition_verified'] = bool(len(captured)>4 and captured[4])
            measurement['detected_people'] = len(people)
            measurement['orientation'] = orientation(person)
    from .face_mask_ownership import merged_heads
    merged, distinct_faces, mask_links = merged_heads(rows, faces, people, matches, choices, masks, head_error)
    items=[]
    # Keep unavailable face projections for the existing hybrid/report path.
    for row,match in zip(rows,matches):
        if row['rejected'] is None and (match is None or match in merged):
            items.append(([row['id'],dict(person=None,identity_rejection='person_face_association_unavailable'),None,None],None))
    records = None
    if settings.get('measure_kim_blur'):
        from . import kim_blur, kim_policy
        records = kim_records
        if records is None:
            records = kim_blur.grouped(getattr(model, 'kim_blur', None), people,
                lambda estimator, person: _kim_input(estimator, image, person, config, masks))
        if len(records) != len(people):
            raise ValueError('Body Kim records do not match the detected people.')
    for index,person in enumerate(people):
        merged_pair = index in merged
        associated=next((i for i,m in enumerate(matches) if m==index),None)
        face=faces[associated] if associated is not None else None
        row=rows[associated] if associated is not None else None
        measured,reason=measurements[index]
        measured = _collection_record(measured, settings, records[index] if records is not None else None,
                                      quality_passed=reason is None)
        if records is not None:
            failed = kim_policy.failure(records[index], settings)
            if failed:
                reason = 'person_' + failed
        measured = inspection_quality(measured, config)
        if 'overlap_peer_index' in measured:
            peer = people[measured['overlap_peer_index']]
            measured['overlap_peer_observation'] = identifier(scan, cue, peer, expected)
        ambiguous=associated is None and any(index in candidates for candidates in choices)
        refinement = person.get('pose_refinement', {})
        if 'rf_pose' in refinement:
            from .rf_mask_lifecycle import trace
            measured['rf_quality'] = trace(refinement, masks[id(person)],
                                           records[index] if records is not None else None)
        if retry := refinement.get('rf_pose',{}).get('local_retry'):
            measured['rf_local_retry'] = dict(retry, face_linked=associated is not None,
                mask_valid=bool(refinement.get('mask_valid')), kim_available=bool(
                    records is not None and kim_policy.measured(records[index])))
        measured['embedding_foreground']='masked' if refinement.get('encoder_mask') else 'full'
        from .mask_usage import uses, admission_conflict
        if not refinement.get('encoder_mask'):
            measured['embedding_mask_reason'] = ('disabled' if not uses(person, 'body_encoder_input')
                else 'mask_not_separated' if masks[id(person)] is not None else 'mask_unavailable')
        separated = uses(person, 'body_admission') and refinement.get('separated') and (
            refinement.get('mask_valid') or refinement.get('status') in ('refined','masked'))
        if separated and (ambiguous or reason == 'person_overlap'):
            measured['query_only_reason'] = 'unassigned_face' if ambiguous else 'separated_overlap'
        if ambiguous and not separated:
            if reason is None and not merged_pair and isolated_torso(person,people):
                measured.update(query_only=True,query_only_reason='independent_torso_unassigned_face')
            else:
                reason = reason or 'person_face_association_ambiguous'
        if reason == 'person_overlap' and separated:
            reason = None
            measured['query_only'] = True
        if ambiguous and separated:
            measured['query_only'] = True
        if refinement.get('rf_torso_crop_blocker') == 'rival_limb':
            measured['rf_torso_crop_blocker'] = 'rival_limb'
        if crop := refinement.get('rf_torso_crop'):
            measured['rf_torso_crop'] = crop['prior']
        if retry := (refinement.get('rf_mask_first_bypass') or {}).get('pose_retry'):
            measured['rf_overflow_pose'] = retry
        if 'rf_pose' in refinement:
            from .rf_single_box import protect
            protect(refinement,measured)
        if refinement.get('contact_pose_recovered') or 'rf_additional_score' in refinement:
            measured.update(query_only=True,query_only_reason='contact_pose_recovered')
        if person.get('future_torso_retry'):
            measured.update(query_only=True,query_only_reason='future_torso_retry')
        if distinct_faces and (len(people)==1 or merged_pair):
            measured['expected_people'] = len(people)+1
        if (row is not None and row['rejected'] is not None
                and retained_head_retry(refinement).get('result') == 'measured'):
            # The pose stage precedes face quality checks. Keep the independent
            # body, but never publish a new link to a rejected detection.
            row = face = None
        if merged_pair:
            measured.update(query_only=True, query_only_reason='unresolved_partner')
            # Neither face owns a merged body. Keep the independent face observations.
            row = face = None
        elif index in mask_links:
            measured['mask_face_association'] = mask_links[index]
            # The bystander can still be visible to an unmasked encoder.
            if not refinement.get('encoder_mask') and not measured.get('query_only'):
                measured.update(query_only=True, query_only_reason='unmasked_neighbour')
        if admission_conflict(person):
            reason = 'person_mask_conflict'
        if refinement.get('pose_ownership_blocked'):
            reason = 'person_pose_ownership_conflict'
        failures = measured['collection_failures']
        if ambiguous and not separated and not measured.get('query_only'):
            failures.append('person_face_association_ambiguous')
        if reason and reason not in failures:
            failures.append(reason)
        if 'person_kim_blur_unavailable' in failures:
            from .body_diagnostics import recovery
            measured['kim_recovery'] = recovery(failures, (measured.get('kim_blur') or {}).get('status'))
        if 'mask_applied' in refinement:
            refinement['mask_applied']['body_admission'] = bool(separated or admission_conflict(person))
        face_accepted=row is not None and row['rejected'] is None
        if face_accepted and associated in profile_links:
            measured['mask_face_association'] = profile_links[associated]
        if 'mask_face_association' in measured and 'mask_applied' in refinement:
            refinement['mask_applied']['contact_confirmation'] = True
        if face_accepted and len(people) > 1:
            from .contact_face_evidence import measure as contact_evidence
            measured['contact_face_evidence'] = contact_evidence(face, person, people,
                face_id=row['id'], faces=faces, mask_cache=masks, head_error=head_error)
            proof = measured['contact_face_evidence']
            for peer in [*proof['peers'], *proof.get('upper_body', {}).get('peers', ())]:
                peer['observation'] = identifier(scan, cue, people[peer['person_index']], expected)
        from .contact_measurements import describe
        measured['contact_review'] = describe(person, people, masks, measured, settings, face_accepted, faces=faces)
        # Rejected face geometry must not invent head landmarks for a body query.
        usable_face=face if face_accepted else None
        metadata=dict(person=public_person(person),quality=measured,identity_rejection=reason,
            face_status='accepted' if face_accepted else 'rejected' if row is not None else 'absent',
            _body=dict(scan=scan,cue=cue,seconds=seconds,contract=expected,
                       face=row['id'] if row is not None else None,
                       face_accepted=face_accepted,rejected=reason))
        if masks[id(person)] is not None and config.data['sapiensid']['storage']['retain_body_masks']:
            from .retained_body_masks import compress_mask
            metadata['_quality_mask'] = compress_mask(refinement['overlap_mask'])
        record=[identifier(scan,cue,person,expected),metadata,None,None]
        value=model.person_geometry(image,person,usable_face) if reason is None else None
        if value is not None and refinement.get('encoder_mask'):
            value = (*value, refinement['encoder_mask'])
        probe = settings.get('foreground_probe','off')
        if config.data['sapiensid']['pose']['refinement'].get('rf_separated_probe'):
            from .separated_probe import request
            if probe not in ('enforce','paired_contact') and request(measured, refinement, face_accepted):
                metadata['_separated_probe'] = True
                probe = 'audit'
        if probe!='off':
            from .body_probe import prepare
            prepare(probe, model, image, value, person, people, masks, metadata, resize,
                    queue=getattr(pipeline,'queue_probe',None))
        from .review_inference import variant_context
        if variant_context() is not None:
            from .review_domains import prepare as challenge
            challenge(pipeline,image,value,person,people,masks,metadata,resize)
        items.append((record,value))
    marker=[None,dict(_body_cue=(scan,expected,cue)),None,None]
    pipeline.collect_items(db,image,items+[ (marker,None) ])
