"""Stage dependencies exclude downstream quality and identity decisions."""
from .config import plain


def face(config):
    from .models import ASSETS
    from .rotated_faces import enabled, CONTRACT as rotation_contract
    model=config.data['models']['detector']
    settings = {k:config.data['detection'][k] for k in ('score_threshold','nms_threshold','max_faces_per_frame','candidate_score_threshold','alignment_retry_error')}
    if config.data['detection'].get('landmarks_from_facebox', False):
        from .face_landmark_repair import FACEBOX_CONTRACT
        settings['landmarks_from_facebox'] = FACEBOX_CONTRACT
    return ['face-detector-v3-landmark-location',model,ASSETS[model].sha256,
            settings,
            config.data['models']['device'], rotation_contract if enabled(config) else None]


def detector(config):
    from .sapiensid_registry import POSE_SHA256,POSE_INFERENCE
    from .person_detector import contract
    p=config.data['sapiensid']['pose'];model=p['detector']
    if p['backend']=='rtmo':
        from .rtmo_registry import contract as rtmo_contract
        return ['rtmo-detection-v1',rtmo_contract(p),{k:p[k] for k in ('score_threshold','nms_threshold','max_people_per_frame')},config.data['models']['device']]
    reserve = p['backend'] == 'pmpose' and p['deduplication']['enabled']
    from .rf_detector_retry import threshold
    floor = threshold(p)
    return ['person-detector-contact-reserve-v3' if reserve else 'person-detector-v1',contract(model) if model!='yolo' else [p['sha256'] or POSE_SHA256,POSE_INFERENCE],
            dict({k:p[k] for k in ('score_threshold','nms_threshold','max_people_per_frame')},
                 **({'rf_detector_retry_score': floor, 'rf_owner_guard': 2} if floor else {}),
                 **({'contact_retry': True} if floor and p['refinement'].get('rf_contact_recovery') else {}),
                 **({'contact_max_iou':p['deduplication']['contact_max_iou']} if reserve else {})),
            p['backend']=='yolo',config.data['models']['device'],config.data['execution']['rfdetr_precision']]


def pose(config):
    from .inference_precision import contract as precision_contract
    p=config.data['sapiensid']['pose'];backend=p['backend']
    if backend=='rtmo':
        from .rtmo_registry import contract
        model=[contract(p),detector(config)]
    elif backend=='vitpose_plus_large':
        from .vitpose_registry import contract
        model=contract(p)
        if config.data['execution'].get('vitpose_device_decode'):
            model = [model,'compact-dark-v1']
    elif backend=='cigpose_l':
        from .cigpose_registry import configured_contract
        model = configured_contract(config)
    elif backend=='sapiens':
        from .sapiens_pose_registry import configured_contract
        model = configured_contract(config)
    else:
        from .pmpose_registry import contract
        model=contract(p)
        for gate in ('presence_threshold','visibility_threshold'):model.pop(gate,None)
        if p.get('refinement',{}).get('enabled'):
            # Older cached refined poses did not retain a quality mask.
            # Raw PMPose/SAM caches remain valid and can rebuild this output.
            model['quality_mask'] = 'owned-crop-bits-v2'
        precision = precision_contract(config).get('inference_precision', {})
        active={key:value for key,value in precision.items() if key in ('pmpose_precision','sam_precision')}
        if active:model['inference_precision']=active
    if backend != 'pmpose' and p.get('refinement',{}).get('enabled'):
        from .pose_refinement_config import generic_contract
        model = [model, generic_contract(config), 'confidence-proxy-mask-v2']
    if backend!='pmpose' and p.get('deduplication',{}).get('enabled'):
        from .pose_deduplication_config import contract
        model=[model,contract(p['deduplication'])]
    precision_key = {'vitpose_plus_large': 'vitpose_precision', 'cigpose_l': 'cigpose_precision'}.get(backend)
    if p.get('refinement',{}).get('rf_mask_first'):
        from .rf_workflow import isolated_mask_policy
        if p['refinement'].get('rf_recover_pair'):
            model = [model, 'rf-pair-v1', p['max_people_per_frame']]
        if p['refinement'].get('rf_contact_recovery'):
            model = [model, 'rf-contact-v1', p['max_people_per_frame']]
        if retry := isolated_mask_policy(config):
            model = [model,retry]
    return ['pose-estimator-v1', model, config.data['models']['device'],
            config.data['execution'].get(precision_key, 'fp32') if precision_key else 'fp32']


def body_encoder(config):
    from .sapiensid_registry import MODELS
    from .sapiensid_v1 import preprocessing_contract
    p=config.data['sapiensid']['model']
    return ['person-encoder-v1',MODELS[p['variant']]['sha256'],p['model_yaml_sha256'],preprocessing_contract(config.data),config.data['models']['device']]
