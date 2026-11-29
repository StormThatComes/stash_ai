"""Optional SAM-pose2seg refinement settings; importable without ML packages."""


# Omitted keys retain the historical mask and its inference fingerprint.
LEGACY_CLEANUP = dict(min_island_pixels=4, min_island_fraction=.001,
                      max_island_gap_fraction=0., bridge_radius_pixels=0,
                      max_bridge_lobe_fraction=.12, min_limb_path_coverage=.75,
                      min_limb_foreign_distance_pixels=3., min_foreign_island_points=2)


def defaults():
    return dict(enabled=False, backend='sam_pose2seg', directory='', mode='all', overlap_threshold=.2, generic_second_pass=False,
                pose_second_pass=None, mask_sharpness=True, mask_keypoint_filtering=True,
                mask_overlap=True, mask_body_admission=True, mask_contact_confirmation=True,
                max_retry_jobs_per_cue=16, max_retry_jobs_per_scene=4096,
                min_keypoint_score=.5, min_presence=.5, min_visibility=.5,
                max_mask_combinations=256, bidirectional_prompts=False, negative_limb_prompts=False, joint_limb_ownership=False, max_limb_length_ratio=3.,
                max_decoder_attempts=3, limb_peer_distance_fraction=.035, limb_peer_min_pixels=2., limb_contact_reach_ratio=5.,
                min_recovery_mask_score=None, adaptive_decoder_retries=False, recover_prompt_points=False, min_prompt_points=2, max_prompt_points=3, max_negative_prompt_points_per_neighbor=1, min_mask_score=.5,
                min_prompt_coverage=1., max_foreign_coverage=0., **LEGACY_CLEANUP,
                masked_identity_crop=False, expand_boxes=True, max_box_area_ratio=2., max_side_expansion=.5)


def validate(pose):
    from .config import _number
    settings = pose['refinement']
    prefix = 'sapiensid.pose.refinement.'
    if type(settings['enabled']) is not bool:
        raise ValueError(prefix + 'enabled must be boolean.')
    if type(settings.get('mask_contact_confirmation', True)) is not bool:
        raise ValueError(prefix + 'mask_contact_confirmation must be boolean.')
    if not settings['enabled']:
        return
    from .mask_usage import applications, FIELDS
    use = applications(settings, generic=pose['backend'] != 'pmpose')
    for name, value in use.items():
        if type(value) is not bool:
            raise ValueError(prefix + FIELDS[name] + ' must be boolean.')
    from .mask_backends import BACKENDS
    if settings['backend'] not in BACKENDS:
        raise ValueError(prefix + 'backend must be one of: ' + ', '.join(BACKENDS))
    for key in ('expand_boxes', 'masked_identity_crop', 'recover_prompt_points', 'adaptive_decoder_retries', 'negative_limb_prompts', 'joint_limb_ownership', 'bidirectional_prompts'):
        if type(settings[key]) is not bool:
            raise ValueError(prefix + key + ' must be boolean.')
    if pose['backend'] not in ('pmpose', 'sapiens', 'vitpose_plus_large', 'rtmo'):
        raise ValueError(prefix + 'enabled requires a supported COCO17 pose backend.')
    if pose['backend']=='rtmo' and use['pose_refinement']:
        raise ValueError('pose.mask.apply_to.pose_refinement is unsupported for RTMO; use mask-only refinement.')
    if settings['bidirectional_prompts'] and not use['pose_refinement']:
        raise ValueError(prefix+'bidirectional_prompts requires a top-down estimator with an independent second pass.')
    if settings['mode'] not in ('all', 'overlap'):
        raise ValueError(prefix + 'mode must be all or overlap.')
    _number(settings['max_mask_combinations'], prefix+'max_mask_combinations', 1, 4096, integer=True)
    _number(settings['max_retry_jobs_per_cue'],prefix+'max_retry_jobs_per_cue',1,1024,integer=True)
    _number(settings['max_retry_jobs_per_scene'],prefix+'max_retry_jobs_per_scene',1,1000000,integer=True)
    _number(settings['max_limb_length_ratio'], prefix+'max_limb_length_ratio', 1, 10)
    _number(settings['max_decoder_attempts'], prefix+'max_decoder_attempts', 1, 8, integer=True)
    _number(settings['limb_peer_distance_fraction'], prefix+'limb_peer_distance_fraction', .001, .2)
    _number(settings['limb_peer_min_pixels'], prefix+'limb_peer_min_pixels', 0, 32)
    _number(settings['limb_contact_reach_ratio'], prefix+'limb_contact_reach_ratio', 1, 10)
    for key in ('overlap_threshold', 'min_keypoint_score', 'min_presence', 'min_visibility',
                'min_mask_score', 'min_prompt_coverage', 'max_foreign_coverage'):
        _number(settings[key], prefix + key, 0, 1)
    for key in ('min_island_fraction', 'max_island_gap_fraction', 'max_bridge_lobe_fraction', 'min_limb_path_coverage'):
        _number(settings[key], prefix + key, 0, 1)
    _number(settings['min_island_pixels'], prefix + 'min_island_pixels', 0, 1000000, integer=True)
    _number(settings['min_limb_foreign_distance_pixels'], prefix + 'min_limb_foreign_distance_pixels', 0, 1000000)
    _number(settings['min_foreign_island_points'], prefix + 'min_foreign_island_points', 1, 1000, integer=True)
    _number(settings['bridge_radius_pixels'], prefix + 'bridge_radius_pixels', 0, 8, integer=True)
    if settings['min_recovery_mask_score'] is not None:
        _number(settings['min_recovery_mask_score'], prefix+'min_recovery_mask_score', 0, 1)
    for key in ('min_prompt_points', 'max_prompt_points'):
        _number(settings[key], prefix + key, 1, 8, integer=True)
    _number(settings['max_negative_prompt_points_per_neighbor'], prefix + 'max_negative_prompt_points_per_neighbor', 0, 8, integer=True)
    if settings['min_prompt_points'] > settings['max_prompt_points']:
        raise ValueError(prefix + 'min_prompt_points exceeds max_prompt_points.')
    _number(settings['max_box_area_ratio'], prefix + 'max_box_area_ratio', 1, 10)
    _number(settings['max_side_expansion'], prefix + 'max_side_expansion', 0, 2)
    value = settings['directory']
    if not isinstance(value, str) or '\x00' in value or value and not value.strip():
        raise ValueError(prefix + 'directory requires a local path.')


def contract(settings, *, generic=False):
    from . import sam_pose2seg_registry as registry
    active = {k: v for k, v in settings.items() if k != 'directory' and k not in LEGACY_CLEANUP}
    from .mask_usage import applications
    active['pose_second_pass'] = applications(settings, generic=generic)['pose_refinement']
    active.pop('generic_second_pass', None)
    backend = active.pop('backend', 'sam_pose2seg')
    if backend != 'sam_pose2seg':
        from .mask_backends import model_contract
        active['mask_model'] = model_contract(backend)
    for key in LEGACY_CLEANUP.keys() - {'bridge_radius_pixels', 'max_bridge_lobe_fraction'}:
        if settings.get(key, LEGACY_CLEANUP[key]) != LEGACY_CLEANUP[key]:
            active[key] = settings[key]
    if settings.get('bridge_radius_pixels') and settings.get('max_bridge_lobe_fraction'):
        active.update(bridge_radius_pixels=settings['bridge_radius_pixels'],
                      max_bridge_lobe_fraction=settings['max_bridge_lobe_fraction'])
    return dict(version='coco17-sam-pose2seg-refinement-v20',
                source_revision=registry.SOURCE_REVISION, weights_sha256=registry.SHA256,
                mask_background_alpha=.25,
                **active)


def generic_contract(config):
    """Version masked poses and downstream observations with the SAM execution precision."""
    from .inference_precision import contract as precision_contract
    settings = config.data['sapiensid']['pose']['refinement']
    precision = precision_contract(config).get('inference_precision', {})
    return dict(contract(settings, generic=True), sam_precision=precision.get('sam_precision', 'fp32'))
