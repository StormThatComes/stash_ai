"""Model-independent contracts for optional retained person evidence.

This module must remain usable without torch, CUDA or model assets.
"""
from contextvars import ContextVar
from . import kim_policy
from .config import digest
from .pose_crop_policy import TOP_DOWN
from .sapiensid_registry import (POSE_NAME, POSE_SHA256, LEGACY_POSE_SHA256, POSE_INFERENCE,
                                MODEL_YAML_SHA256, MODELS, WB4M_SHA256, UPSTREAM_COMMIT)

contact_revision = ContextVar('retained_contact_revision', default=True)


def contact_collection(body):
    mask = body['pose'].get('refinement', {})
    return (body['collection'].get('foreground_probe') == 'audit' or
            bool(mask.get('enabled') and mask.get('rf_mask_first') and
                 any(mask.get(k) for k in ('rf_contact_rank','rf_contact_roi_retry','rf_local_retry',
                                           'rf_single_box_risk','rf_separated_probe'))))


DIMENSIONS = 4096
CONTRACT = 'sapiensid-person-v4'
SCHEMA = '''
CREATE TABLE person_evidence (
 observation TEXT NOT NULL REFERENCES observations(id),
 contract TEXT NOT NULL,
 status TEXT NOT NULL CHECK(status IN ('ready','unavailable')),
 metadata TEXT NOT NULL,
 embedding BLOB,
 crop BLOB,
 PRIMARY KEY(observation,contract),
 CHECK((status='ready' AND embedding IS NOT NULL AND length(embedding)=16384)
    OR (status='unavailable' AND embedding IS NULL)));
'''
LEGACY_SCHEMA = SCHEMA
SCHEMA = SCHEMA.replace('length(embedding)=16384', "(length(embedding)=16384 OR (substr(embedding,1,5)=X'626f64793a' AND length(embedding) BETWEEN 6 AND 255))")



def defaults():
    from .pose_refinement_config import defaults as refinement_defaults
    from .pose_deduplication_config import defaults as deduplication_defaults
    from .person_association import DEFAULT_HEAD_ERROR
    from .body_observations import defaults as collection_defaults
    from .body_identity import defaults as identity_defaults
    from .body_global import defaults as global_defaults
    return dict(enabled=False, max_head_landmark_error=DEFAULT_HEAD_ERROR,
        collection=collection_defaults(),identities=identity_defaults(),global_matching=global_defaults(),
        model=dict(variant='wb12m', upscale='bilinear', downscale='bilinear',source_directory='recognition_models/sapiensid_v1/source',
            checkpoint_directory='', model_yaml_sha256=MODEL_YAML_SHA256),
        pose=dict(path='recognition_models/sapiensid_v1/'+POSE_NAME,sha256=POSE_SHA256,score_threshold=.5,keypoint_score_threshold=.5,
                  first_pass_resize='fit',first_pass_padding='white',
                  first_pass_upscale='bilinear',first_pass_downscale='bilinear',
                  nms_threshold=.7,max_people_per_frame=100,backend='yolo',detector='yolo',dfine_directory='',rfdetr_directory='',
                  cigpose_directory='',cigpose_batch_size=4,
                  vitpose_directory='',batch_size=4,rtmo_directory='',rtmo_torso_nms=False,
                  sapiens_variant='0.3b',sapiens_directory='',sapiens_batch_size=1,
                  pmpose_variant='b',pmpose_directory='',pmpose_batch_size=1,pmpose_presence_threshold=.5,pmpose_visibility_threshold=0.,
                  refinement=refinement_defaults(), deduplication=deduplication_defaults()),
        matching=dict(face_floor=.4,person_threshold=.85,ambiguity_margin=.1,min_support=3),
        execution=dict(batch_size=1,reference_bytes=134217728,witness_cache_bytes=16*1024**2,plan_bytes=16777216,
                       max_candidate_pairs=100000,max_witness_comparisons=1000000),
        consolidation=dict(scope='selected',scene_ids=[],max_scenes=1000),
        storage=dict(retain_person_crops=True, retain_body_masks=True))


def validate(settings, *, detection_preview=False):
    from .config import _number
    from .parameter_domains import BODY_SHARPNESS, BATCH, MAX_PEOPLE, PROBABILITY
    pose = settings['pose']
    if pose['backend'] not in ('yolo', *TOP_DOWN, 'rtmo'):
        raise ValueError('sapiensid.pose.backend must be yolo, vitpose_plus_large, sapiens, pmpose, cigpose_l or rtmo.')
    if pose['detector'] not in ('yolo', 'dfine_l', 'dfine_x', 'rfdetr_xl', 'rtmo'):
        raise ValueError('sapiensid.pose.detector must be yolo, dfine_l, dfine_x, rfdetr_xl or rtmo.')
    if (pose['detector']=='rtmo') != (pose['backend']=='rtmo'):
        raise ValueError('RTMO requires both pose.detector.backend and pose.estimator.backend to be rtmo; it supplies both outputs.')
    if pose['first_pass_resize'] not in ('fit', 'native'):
        raise ValueError('pose.estimator.first_pass.resize must be fit or native.')
    if pose['first_pass_padding'] not in ('white', 'model_mean'):
        raise ValueError('pose.estimator.first_pass.padding must be white or model_mean.')
    if type(pose['rtmo_torso_nms']) is not bool:raise ValueError('RTMO torso_nms must be boolean.')
    if pose['detector'] != 'yolo' and pose['backend'] == 'yolo':
        raise ValueError('sapiensid.pose.detector '+str(pose['detector'])+
                         ' requires pose.backend: sapiens, vitpose_plus_large, cigpose_l or pmpose; '
                         'this detector supplies boxes, not keypoints.')
    BATCH.validate(pose['cigpose_batch_size'], 'sapiensid.pose.cigpose_batch_size')
    BATCH.validate(pose['batch_size'], 'sapiensid.pose.batch_size')
    if pose['sapiens_variant'] not in ('0.3b', '0.6b', '1b'):
        raise ValueError('sapiensid.pose.sapiens_variant must be 0.3b, 0.6b or 1b.')
    BATCH.validate(pose['sapiens_batch_size'], 'sapiensid.pose.sapiens_batch_size')
    if pose['pmpose_variant'] not in ('b', 'l', 'h'):
        raise ValueError('sapiensid.pose.pmpose_variant must be b, l or h.')
    BATCH.validate(pose['pmpose_batch_size'], 'sapiensid.pose.pmpose_batch_size')
    for key in ('pmpose_presence_threshold', 'pmpose_visibility_threshold'):
        PROBABILITY.validate(pose[key], 'sapiensid.pose.' + key)
    from .pose_refinement_config import validate as validate_refinement
    from .pose_deduplication_config import validate as validate_deduplication
    validate_refinement(pose)
    if not detection_preview or pose['backend']=='pmpose':
        validate_deduplication(pose)
    collection=settings['collection']
    if collection.get('foreground_probe','off') not in ('off','audit','enforce','paired_contact'):
        raise ValueError('body.collection.foreground_probe must be off, audit, enforce or paired_contact.')
    if type(collection['enabled']) is not bool:
        raise ValueError('sapiensid.collection.enabled must be boolean.')
    if collection['enabled'] and not settings['enabled']:
        raise ValueError('sapiensid.collection.enabled requires sapiensid.enabled.')
    for key,low,high in (('min_person_pixels',1,8192),('min_keypoints',1,17)):
        if type(collection[key]) is not int or not low<=collection[key]<=high:
            raise ValueError('Invalid sapiensid.collection.'+key)
    BODY_SHARPNESS.validate(collection['min_sharpness'], 'sapiensid.collection.min_sharpness')
    PROBABILITY.validate(settings['max_head_landmark_error'], 'body.collection.max_head_landmark_error')
    _number(collection['max_overlap'],'sapiensid.collection.max_overlap',0,1)
    identity=settings['identities']
    for key in ('correct_contact_face_links','defer_contact_births'):
        if type(identity[key]) is not bool:raise ValueError('sapiensid.identities.'+key+' must be boolean.')
    _number(identity['mixed_mask_score_penalty'],'sapiensid.identities.mixed_mask_score_penalty',0,.3)
    _number(identity['contact_birth_support'],'sapiensid.identities.contact_birth_support',1,8,integer=True)
    for key,low,high in (('contact_max_cues',2,64),('contact_max_hidden',0,8),('contact_max_people',2,4)):
        _number(identity[key],'sapiensid.identities.'+key,low,high,integer=True)
    from .pose_anchor_rules import validate as validate_anchor_rules
    validate_anchor_rules(identity.get('anchor_keypoint_rules', {}))
    from .face_landmark_fallback import validate as validate_fallback
    validate_fallback(identity['anchor_face_landmark_fallback'])
    if type(identity['enabled']) is not bool or identity['enabled'] and not collection['enabled']:
        raise ValueError('sapiensid.identities.enabled requires independent collection.')
    for key in ('extended_track_graph','turn_recovery'):
        if identity.get(key) is not None and type(identity[key]) is not bool:
            raise ValueError(f'sapiensid.identities.{key} must be boolean or null.')
    _number(identity.get('turn_similarity_discount',.06),'sapiensid.identities.turn_similarity_discount',0,1)
    if type(identity.get('body_first_matching',False)) is not bool:
        raise ValueError('sapiensid.identities.body_first_matching must be boolean.')
    if type(identity.get('tracklet_matching',False)) is not bool:
        raise ValueError('sapiensid.identities.tracklet_matching must be boolean.')
    if identity.get('endpoint_matching') is not None and type(identity['endpoint_matching']) is not bool:
        raise ValueError('sapiensid.identities.endpoint_matching must be boolean or null.')
    if identity.get('scene_bonus_mode','fixed') not in ('fixed','evidence'):
        raise ValueError('sapiensid.identities.scene_bonus_mode must be fixed or evidence.')
    bonus = identity.get('scene_match_bonus')
    if bonus is not None:
        _number(bonus,'sapiensid.identities.scene_match_bonus',0,.1)
    track = identity.get('track_similarity_threshold')
    if track is not None:
        _number(track, 'sapiensid.identities.track_similarity_threshold', 0, 1)
    for key in ('match_threshold','cohesion_threshold','ambiguity_margin'):
        _number(identity[key],'sapiensid.identities.'+key,0,1)
    for key,low,high in (('min_support',2,100000),('attach_min_support',1,100000),
                         ('anchor_min_keypoints',1,17),('min_appearance_distance',0,64)):
        if type(identity[key]) is not int or not low<=identity[key]<=high:
            raise ValueError('Invalid sapiensid.identities.'+key)
    _number(identity['anchor_min_sharpness'],'sapiensid.identities.anchor_min_sharpness',0,1000000)
    minimum=identity['anchor_min_person_pixels']
    if minimum is not None and (type(minimum) is not int or not 1<=minimum<=8192):
        raise ValueError('sapiensid.identities.anchor_min_person_pixels must be null or an integer in [1,8192].')
    global_matching=settings['global_matching']
    if type(global_matching['enabled']) is not bool or global_matching['enabled'] and not identity['enabled']:
        raise ValueError('sapiensid.global_matching.enabled requires body identities.')
    for key in ('match_threshold','cohesion_threshold','ambiguity_margin'):
        _number(global_matching[key],'sapiensid.global_matching.'+key,0,1)
    for key in ('min_support','max_references'):
        if type(global_matching[key]) is not int or not 1<=global_matching[key]<=100000:
            raise ValueError('Invalid sapiensid.global_matching.'+key)
    if global_matching['max_references']<global_matching['min_support']:
        raise ValueError('Global max_references must cover min_support.')
    from .encoder_resize import UPSCALE, DOWNSCALE
    for key, choices in (('upscale', UPSCALE), ('downscale', DOWNSCALE)):
        if settings['model'][key] not in choices:
            raise ValueError(f'body.encoder.{key} must be one of {choices}.')
        if pose.get(f'first_pass_{key}', 'bilinear') not in choices:
            raise ValueError(f'pose.estimator.first_pass.{key} must be one of {choices}.')
    variant=settings['model']['variant']
    if not isinstance(variant,str) or variant not in MODELS:
        raise ValueError('sapiensid.model.variant must be wb12m or wb4m.')
    consolidation=settings['consolidation']
    if consolidation['scope'] not in ('selected','retained'):
        raise ValueError('sapiensid.consolidation.scope must be selected or retained.')
    scenes=consolidation['scene_ids']
    if (not isinstance(scenes,(list,tuple)) or len(scenes)>100000 or
            any(not isinstance(s,str) or not s.isascii() or not s.isdecimal() or int(s)<1 or str(int(s))!=s for s in scenes)):
        raise ValueError('sapiensid.consolidation.scene_ids must contain canonical scene IDs.')
    if type(consolidation['max_scenes']) is not int or not 1<=consolidation['max_scenes']<=100000:
        raise ValueError('sapiensid.consolidation.max_scenes must be in [1,100000].')
    for key in ('enabled',):
        if type(settings[key]) is not bool:
            raise ValueError('sapiensid.'+key+' must be boolean.')
    for key in ('retain_person_crops', 'retain_body_masks'):
        if type(settings['storage'][key]) is not bool:
            raise ValueError(f'storage.{key} must be boolean.')
    for section,keys in (('pose',('score_threshold','keypoint_score_threshold','nms_threshold')),
                         ('matching',('face_floor','person_threshold','ambiguity_margin'))):
        for key in keys:
            PROBABILITY.validate(settings[section][key], f'sapiensid.{section}.{key}')
    MAX_PEOPLE.validate(pose['max_people_per_frame'], 'sapiensid.pose.max_people_per_frame')
    for section,key in (('matching','min_support'),
                        ('execution','batch_size'),('execution','reference_bytes'),
                        ('execution','witness_cache_bytes'),('execution','plan_bytes'),('execution','max_candidate_pairs'),('execution','max_witness_comparisons')):
        value=settings[section][key]
        if type(value) is not int or value<1:
            raise ValueError(f'sapiensid.{section}.{key} must be a positive integer.')
    if settings['execution']['batch_size']>16:
        raise ValueError('sapiensid.execution.batch_size must be in [1,16].')
    for section,key in (('model','source_directory'),('model','checkpoint_directory'),('pose','path'),
                        ('pose','cigpose_directory'),('pose','vitpose_directory'),('pose','sapiens_directory'),('pose','dfine_directory'),
                        ('pose','pmpose_directory'),('pose','rfdetr_directory'),('pose','rtmo_directory')):
        value=settings[section][key]
        if not isinstance(value,str) or '\x00' in value or value and not value.strip():
            raise ValueError(f'sapiensid.{section}.{key} requires a local path.')
    for section,key in (('model','model_yaml_sha256'),('pose','sha256')):
        value=settings[section][key]
        if not isinstance(value,str) or (value or settings['enabled'] and section=='model') and (
                len(value)!=64 or any(c not in '0123456789abcdef' for c in value)):
            raise ValueError(f'sapiensid.{section}.{key} requires a lowercase SHA256.')


def contract(config,*,legacy_boundaries=False,legacy_association=False,legacy_mask_quality=False,
             legacy_mask_overlap=False,legacy_foreground_sharpness=False,legacy_drift_mask=False,legacy_mask_prompts=False,
             legacy_pair_fallback=False,legacy_contact_masks=False,legacy_sharpness=False,legacy_input_sharpness=False,
             legacy_split_sharpness=False,legacy_split_profiles=False,legacy_selective_pose=False,legacy_mask_precision=False, legacy_tile_fit=False, legacy_directional=False, legacy_regional=False, legacy_edge_width=False, legacy_detail_gate=False, detail_gate_version=None, legacy_kim=False,
             previous_kim_admission=False, kim_admission=kim_policy.ADMISSION, previous_directional_admission=False,
             previous_isolated_retry=False, previous_probe=False):
    """Version collected evidence; omit paths, identity thresholds and budgets."""
    if previous_kim_admission:
        kim_admission = None
    s=config.data['sapiensid']
    variant=s['model']['variant'];model=MODELS[variant]
    evidence=dict(format='sapiensid-person-v3' if legacy_boundaries else CONTRACT,model_yaml=s['model']['model_yaml_sha256'],
        pose={k:(v or POSE_SHA256) if k=='sha256' else v for k,v in s['pose'].items()
              if k not in ('first_pass_resize','first_pass_padding','first_pass_upscale','first_pass_downscale',
                           'cigpose_directory','cigpose_batch_size',
                           'refinement','deduplication','path','backend','vitpose_directory','batch_size','vitpose_batch_size',
                           'sapiens_variant','sapiens_directory','sapiens_batch_size','detector','dfine_directory','rfdetr_directory','rtmo_directory','rtmo_torso_nms',
                           'pmpose_variant','pmpose_directory','pmpose_batch_size','pmpose_presence_threshold','pmpose_visibility_threshold')})
    from .encoder_resize import BodyResize
    evidence.update(BodyResize.from_data(config.data).contract())
    if evidence['pose']['sha256'] != LEGACY_POSE_SHA256:
        evidence['pose_inference'] = POSE_INFERENCE
    if s['pose'].get('detector', 'yolo') != 'yolo':
        from .person_detector import contract as detector_contract
        evidence['person_detector'] = detector_contract(s['pose']['detector'])
        evidence['pose'].pop('sha256')
        evidence.pop('pose_inference', None)
    if s['pose'].get('backend','yolo')=='rtmo':
        from .rtmo_registry import contract as rtmo_contract
        evidence['person_detector']=rtmo_contract(s['pose'])
    # Historical run snapshots predate this selector and always used YOLO.
    if s['pose'].get('backend', 'yolo') == 'vitpose_plus_large':
        from .vitpose_registry import contract as vitpose_contract
        evidence['pose_refiner'] = vitpose_contract(s['pose'])
    elif s['pose'].get('backend') == 'cigpose_l':
        from .cigpose_registry import configured_contract
        evidence['pose_refiner'] = configured_contract(config)
    elif s['pose'].get('backend', 'yolo') == 'sapiens':
        from .sapiens_pose_registry import configured_contract as sapiens_contract
        evidence['pose_refiner'] = sapiens_contract(config)
    elif s['pose'].get('backend', 'yolo') == 'pmpose':
        from .pmpose_registry import contract as pmpose_contract
        evidence['pose_refiner'] = pmpose_contract(s['pose'])
        historical = (legacy_mask_prompts or legacy_drift_mask or legacy_foreground_sharpness or
                      legacy_mask_overlap or legacy_mask_quality or legacy_association or legacy_boundaries)
        if historical and 'refinement' in evidence['pose_refiner']:
            old = evidence['pose_refiner']['refinement']
            old['version'] = 'pmpose-sam-pose2seg-refinement-v3'
            old.pop('max_negative_prompt_points_per_neighbor', None)
    if variant=='wb4m' and model['sha256']==WB4M_SHA256:
        # Keep the historical format identifiable for conservative legacy rivals.
        evidence['format']='sapiensid-wb4m-person-v2' if legacy_boundaries else 'sapiensid-wb4m-person-v3'
    else:
        evidence.update(variant=variant,model_sha256=model['sha256'],source_revision=UPSTREAM_COMMIT)
    if legacy_association is not True and not legacy_boundaries:
        from .person_association import policy
        historical = {
            'v7': 'contact-head-ownership-v7', 'v6': 'contact-head-ownership-v6',
            'v5': 'contact-ownership-v5', 'v4': 'visible-landmark-track-retry-v4',
            'v3': 'joint-landmark-assignment-v3', 'partial': 'landmark-supported-partial-face-v1',
            'joint': 'joint-landmark-assignment-v2',
        }
        evidence['face_person_association'] = policy(config, version=historical.get(legacy_association))
    if legacy_association == 'joint' and 'refinement' in evidence.get('pose_refiner', {}):
        evidence['pose_refiner']['refinement']['version'] = 'pmpose-sam-pose2seg-refinement-v2'
    elif legacy_association and legacy_association not in ('v3','v4','v5','v6') and 'refinement' in evidence.get('pose_refiner', {}):
        old = evidence['pose_refiner']['refinement']
        old.pop('masked_identity_crop', None)
        old['version'] = 'pmpose-sam-pose2seg-refinement-v1'
    from .inference_precision import contract as precision_contract
    evidence.update(precision_contract(config))
    refinement = s['pose'].get('refinement',{})
    if (probe := s['collection'].get('foreground_probe','off'))!='off':
        evidence['foreground_probe'] = ('paired-contact-v1' if probe=='paired_contact' else
                                        'paired-vtt-v3' if probe=='audit' else 'unshared-interior-v1',probe)
    if refinement.get('rf_mask_first'):
        from .rf_workflow import isolated_mask_policy
        if retry := isolated_mask_policy(config):
            previous = 'isolated-weak-mask-kim-v4' if previous_isolated_retry=='v4' else 'isolated-contact-kim-v3'
            if previous_isolated_retry == 'v8':
                evidence['isolated_mask_retry'] = ('face-crop-kim-v8', *retry[1:])
            elif previous_isolated_retry == 'v7':
                evidence['isolated_mask_retry'] = ('isolated-foreign-core-kim-v7', *retry[1:])
            elif previous_isolated_retry == 'v6':
                evidence['isolated_mask_retry'] = ('peer-exclusion-kim-v6', *retry[1:])
            elif previous_isolated_retry == 'v5':
                evidence['isolated_mask_retry'] = ('supported-mask-kim-v5', *retry[1:])
            else:
                evidence['isolated_mask_retry'] = (previous, retry[1]) if previous_isolated_retry else retry
            if not previous_isolated_retry and retry[0] == 'face-crop-kim-v8':
                evidence['paired_weak_retry'] = 'independent-protected-roi-v1'
    if not refinement.get('mask_sharpness', True):
        evidence['body_sharpness_source'] = 'source-person-crop-v1'
    pre_contact_switch = (legacy_contact_masks or legacy_boundaries or legacy_association or legacy_mask_quality
                          or legacy_mask_overlap or legacy_foreground_sharpness or legacy_drift_mask
                          or legacy_mask_prompts or legacy_pair_fallback)
    pre_sharpness = legacy_sharpness or pre_contact_switch
    if s['pose'].get('backend','yolo')!='pmpose' and refinement.get('enabled'):
        from .pose_refinement_config import contract as mask_contract, generic_contract
        # Every historical format predates the precision field, including when
        # the caller selects it directly rather than via compatible_contracts.
        historical_mask = (pre_sharpness or legacy_input_sharpness or legacy_split_sharpness
                           or legacy_split_profiles or legacy_selective_pose or legacy_mask_precision)
        evidence['pose_mask'] = mask_contract(refinement, generic=True) if historical_mask else generic_contract(config)
    if s['pose'].get('backend','yolo')!='pmpose' and s['pose'].get('deduplication',{}).get('enabled'):
        from .pose_deduplication_config import contract as dedup_contract
        evidence['pose_deduplication']=dedup_contract(s['pose']['deduplication'])
    if (refinement.get('enabled') and refinement.get('masked_identity_crop')
            and not legacy_mask_quality and not legacy_association and not legacy_boundaries):
        evidence['body_mask_quality'] = 'interior-laplacian-v1'
    if (refinement.get('enabled') and not legacy_mask_overlap and not legacy_mask_quality
            and not legacy_association and not legacy_boundaries):
        evidence['body_mask_overlap'] = 'foreground-fraction-box-fallback-v1'
        if not legacy_foreground_sharpness:
            evidence['body_foreground_sharpness'] = 'sam-interior-required-v2'
            if not legacy_drift_mask:
                evidence['quality_mask_on_drift'] = 'owned-original-crop-v1'
                if not legacy_mask_prompts and not legacy_pair_fallback:
                    evidence['body_mask_overlap'] = 'directional-mask-admission-v2'
    if pre_contact_switch:
        # Reproduce pre-switch hashes for frozen legacy rivals; adding a default
        # must not make previously collected contracts impossible to identify.
        for mask in (evidence.get('pose_mask', {}), evidence.get('pose_refiner', {}).get('refinement', {})):
            mask.pop('mask_contact_confirmation', None)
    if pre_sharpness:
        for mask in (evidence.get('pose_mask', {}), evidence.get('pose_refiner', {}).get('refinement', {})):
            mask.pop('limb_drift_fraction', None)
            mask.pop('limb_selection', None)
    else:
        from .sharpness_policy import ALGORITHM
        evidence['sharpness_algorithm'] = ALGORITHM
        if not legacy_input_sharpness:
            from .sharpness_policy import INPUT_SPACE
            evidence['sharpness_space'] = INPUT_SPACE
            if not legacy_split_sharpness:
                from .split_blur import METHOD, LEGACY_METHOD, EQUAL_SPAN_METHOD
                evidence['split_sharpness'] = (LEGACY_METHOD if legacy_split_profiles else
                    EQUAL_SPAN_METHOD if legacy_tile_fit or legacy_selective_pose else METHOD)
                if (not any((legacy_selective_pose, legacy_split_profiles, legacy_tile_fit, legacy_mask_precision, legacy_directional))
                        and 'min_directional_sharpness' in s['collection']):
                    evidence['directional_detail'] = 'multiscale-gradient-detail-v2-directional'
                    if not legacy_regional and not legacy_edge_width and 'max_edge_width_px' in s['collection']:
                        from .sharpness_gates import BODY_EDGE_METHOD
                        evidence['body_edge_width'] = BODY_EDGE_METHOD
                        if not legacy_kim and not legacy_detail_gate and detail_gate_version is None:
                            if stamp := kim_policy.contract(s['collection'], admission=kim_admission):
                                evidence['kim_blur'] = stamp
                                if kim_admission is not None:
                                    # Face-associated collection now also gates on available body scores.
                                    from .sharpness_gates import policy
                                    floors = policy(s['collection'])
                                    floors.pop('min_regional_sharpness', None)
                                    evidence['body_sharpness_floors'] = floors
                        if not legacy_detail_gate and detail_gate_version != 1 and s['collection'].get('sharpness_mode') == 'detail':
                            # Before v4 an exact zero counted as a measured score.
                            previous = previous_directional_admission or legacy_kim or kim_admission != kim_policy.ADMISSION
                            current = 3
                            if s['collection'].get('min_directional_sharpness'):
                                current = 2 if previous else 4
                            evidence['detail_admission'] = current if detail_gate_version is None else detail_gate_version
                    elif not legacy_regional and 'min_regional_sharpness' in s['collection']:
                        evidence['regional_detail'] = 'regional-gradient-reblur-v1'
                if not legacy_selective_pose and not legacy_split_profiles:
                    masks = (evidence.get('pose_mask',{}),evidence.get('pose_refiner',{}).get('refinement',{}))
                    if any(mask.get('enabled') and mask.get('pose_second_pass') for mask in masks):
                        evidence['masked_second_pass'] = 'isolated-complete-skeleton-v1'
    if contact_revision.get() and contact_collection(s):
        evidence['contact_collection'] = 'protected-owner-retries-v1'
    if previous_probe and 'foreground_probe' in evidence:
        evidence['foreground_probe'] = ('owner-challenge-v2' if previous_probe == 'v2' else 'unshared-interior-v1', probe)
    return digest(evidence)


def available(db):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='person_evidence'").fetchone() is not None


# Direct face-conditioned evidence has its own admission path. Independent
# body views carry face_status, or just a missing-association marker without
# measurements. The two paths historically shared the encoder contract.
DIRECT_EVIDENCE = """json_type(p.metadata,'$.face_status') IS NULL AND
    (json_type(p.metadata,'$.quality') IS NOT NULL OR
     json_extract(p.metadata,'$.identity_rejection') IS NOT 'person_face_association_unavailable')"""


def has_direct(db, observation, expected):
    return db.execute('SELECT 1 FROM person_evidence p WHERE observation=? AND contract=? AND '
                      + DIRECT_EVIDENCE, (observation, expected)).fetchone() is not None


def read(db, observation, expected):
    if not available(db):
        return None
    from .shared_person_evidence import resolve
    return resolve(db,db.execute('SELECT * FROM person_evidence WHERE observation=? AND contract=?',
                      (observation,expected)).fetchone())


def save(db, observation, expected, metadata, vector=None, crop=None):
    """Caller owns the transaction; unavailable input is distinct from inference failure."""
    from .database import encoded
    from .cold_payloads import put
    if vector is not None:
        from .models import body_embedding
        vector=body_embedding(vector).astype('<f4').tobytes()
    db.execute('INSERT INTO person_evidence VALUES (?,?,?,?,?,?) '
               'ON CONFLICT(observation,contract) DO UPDATE SET status=excluded.status,'
               'metadata=excluded.metadata,embedding=excluded.embedding,crop=excluded.crop',
               (observation,expected,'ready' if vector is not None else 'unavailable',encoded(metadata),vector,put(db,crop)))
    # Older replay schemas need the observation trigger fallback. Current
    # schemas stamp person evidence directly without invalidating face vectors.
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='trigger' AND name='recognition_version_person_evidence_insert'").fetchone():
        db.execute('UPDATE observations SET quality=quality WHERE id=?',(observation,))


def compact_feature_sql(source):
    feature = 'e.embedding'
    if source.execute("SELECT 1 FROM sqlite_master WHERE name='body_observations'").fetchone():
        feature = ("CASE WHEN length(e.embedding)=16384 THEN COALESCE((SELECT CAST('body:'||b.id AS BLOB) "
                   "FROM body_observations b WHERE b.face=e.observation AND b.scan=o.scan AND b.embedding=e.embedding "
                   "ORDER BY b.id LIMIT 1),e.embedding) ELSE e.embedding END")
    return feature


def copy_evidence(source,target,scan, *, compact=False, donor=None):
    """Copy retained evidence and binary silhouettes into trials without RGB crops."""
    from .body_observations import copy_evidence as copy_bodies
    copy_bodies(source,target,scan,donor=donor)
    if not available(source):return
    feature = compact_feature_sql(source) if compact else 'e.embedding'
    target.executemany('INSERT OR REPLACE INTO person_evidence VALUES (?,?,?,?,?,NULL)',source.execute(
        'SELECT e.observation,e.contract,e.status,e.metadata,'+feature+' FROM person_evidence e '
        'JOIN observations o ON o.id=e.observation WHERE o.scan=?',(scan,)))


def coverage(db,config,scans):
    """Offline availability for selected observations; no inference or image reads."""
    from .database import encoded
    from .config import plain
    wanted=encoded(list(scans));expected=contract(config)
    eligible=db.execute('SELECT COUNT(*) FROM observations WHERE rejected IS NULL '
                        'AND scan IN (SELECT value FROM json_each(?))',(wanted,)).fetchone()[0]
    counts={}
    if available(db):
        counts=dict(db.execute('SELECT e.status,COUNT(*) FROM person_evidence e JOIN observations o '
            'ON o.id=e.observation WHERE o.rejected IS NULL AND e.contract=? '
            'AND o.scan IN (SELECT value FROM json_each(?)) GROUP BY e.status',(expected,wanted)))
    return dict(enabled=config.data['sapiensid']['enabled'],contract=expected,
        matching=plain(config.data['sapiensid']['matching']),eligible=eligible,
        ready=counts.get('ready',0),unavailable=counts.get('unavailable',0),
        missing=eligible-sum(counts.values()))


def same_contract(left,right):
    from .body_observations import enabled,contract as body_contract
    if (enabled(left) or enabled(right)) and body_contract(left)!=body_contract(right):return False
    return (not (left.data['sapiensid']['enabled'] or right.data['sapiensid']['enabled'])
            or contract(left)==contract(right))
