"""Optional SAM-pose2seg refinement settings; importable without ML packages."""
from contextlib import contextmanager
from contextvars import ContextVar

from .pose_crop_policy import TOP_DOWN


_rf_pipeline = ContextVar('rf_pipeline', default=4)
_ownership = ContextVar('rf_negative_ownership', default='connected-limbs-v3')


_frame_ownership = ContextVar('rf_frame_ownership', default=20)


@contextmanager
def previous_frame_ownership(revision=0):
    """Generate historical collection keys for frozen rivals only."""
    token = _frame_ownership.set(revision)
    try:
        yield
    finally:
        _frame_ownership.reset(token)


@contextmanager
def previous_negative_ownership(version='joint-withdrawal-v2'):
    token = _ownership.set(version)
    try:
        yield
    finally:
        _ownership.reset(token)


@contextmanager
def previous_rf_pipeline(version=1):
    token = _rf_pipeline.set(version)
    try:
        yield
    finally:
        _rf_pipeline.reset(token)


# Omitted keys retain the historical mask and its inference fingerprint.
LEGACY_CLEANUP = dict(min_island_pixels=4, min_island_fraction=.001,
                      max_island_gap_fraction=0., bridge_radius_pixels=0,
                      max_bridge_lobe_fraction=.12, min_limb_path_coverage=.75,
                      min_limb_foreign_distance_pixels=3., min_foreign_island_points=2)


MESH_MODES = ('single', 'adaptive', 'dual')
MESH_TRIGGERS = ('strict', 'sensitive')
MESH_PREVIEWS = ('auto', 'always')
RF_ROTATIONS = ('off', 'targeted', 'quarter', 'adaptive', 'all')

NEGATIVE_DEFAULTS = dict(
    rf_negative_enabled=False, rf_negative_backend='sam_pose2seg',
    rf_negative_mode='adaptive', rf_negative_strategy='exclusive_subtract',
    rf_negative_use_peer_keypoints=True, rf_negative_use_unassigned_faces=True,
    rf_negative_use_unassigned_instances=True, rf_negative_min_mask_score=.8,
    rf_negative_max_removed_fraction=.5, rf_negative_protect_own_keypoints=True,
)
NEGATIVE_CHOICES = dict(backend=('sam_pose2seg',), mode=('adaptive', 'rejected'),
                        strategy=('exclusive_subtract',))

RF_DEFAULTS = dict(
    **NEGATIVE_DEFAULTS,
    rf_contact_recovery=False,
    rf_contact_profile=False,
    rf_contact_rtmo=False,
    rf_contact_roi_retry=False,
    rf_contact_rank=False,
    rf_contact_islands=False,
    rf_contact_parts=False,
    rf_contact_temporal=False,
    rf_contact_mesh=False,
    rf_contact_mesh_trigger='strict',
    rf_contact_mesh_preview='auto',
    rf_contact_reserve_jobs=0,
    rf_contact_parts_candidates=False,
    rf_contact_mesh_mask_conditioning=False,
    rf_contact_mesh_candidates=False,
    rf_contact_mesh_anny=False,
    rf_contact_mesh_pose_ranking=False,
    rf_contact_mesh_mode='single',
    rf_contact_limb_width_check=False,
    rf_contact_mesh_keypoint_prompt=False,
    rf_contact_mesh_rgb_verification=False,
    rf_contact_mesh_joint_ranking=False,
    rf_contact_mesh_multi_candidates=False,
    rf_contact_parts_limb_check=False,
    rf_contact_contour_edge_check=False,
    rf_contact_mesh_temporal=False,
    rf_contact_mesh_fov=False,
    rf_limb_guard=False,
    rf_detector_retry_score=0.0,
    rf_single_box_risk=False,
    rf_unsupported_area=False,
    rf_partial_pair_torso=False,
    rf_separated_probe=False,
    rf_recover_pair=False,
    rf_seg_rotation_retry=False,
    rf_mask_first=False, rf_soft_masks=True, rf_match_margin=.08, rf_min_coverage=.65,
    rf_pixel_margin=.15, rf_background=.75, rf_rival=.15, rf_mask_dedup=True,
    rf_rotation='adaptive', rf_min_joints=6, rf_local_retry=True, rf_roi_padding=.12,
    rf_keypoint_check=False, rf_min_score=.5, rf_sam_fallback=False, rf_sam_score=.7,
    rf_temporal_limbs=False, rf_max_instances=12, rf_rerank_candidates=False,
)


def defaults():
    return dict(enabled=False, backend='sam_pose2seg', directory='', mode='all', overlap_threshold=.2, generic_second_pass=False,
                rf_clip_to_detection_box=False, rf_detection_box_padding=0.,
                pose_second_pass=None, mask_sharpness=True, mask_keypoint_filtering=True,
                mask_overlap=True, mask_body_admission=True, mask_contact_confirmation=True,
                max_retry_jobs_per_cue=16, max_retry_jobs_per_scene=4096,
                min_keypoint_score=.5, min_presence=.5, min_visibility=.5,
                max_mask_combinations=256, bidirectional_prompts=False, negative_limb_prompts=False, joint_limb_ownership=False, max_limb_length_ratio=3.,
                max_decoder_attempts=3, limb_drift_fraction=.08, limb_peer_distance_fraction=.035, limb_peer_min_pixels=2., limb_contact_reach_ratio=5.,
                min_recovery_mask_score=None, adaptive_decoder_retries=False, recover_prompt_points=False, min_prompt_points=2, max_prompt_points=3, max_negative_prompt_points_per_neighbor=1, min_mask_score=.5,
                min_prompt_coverage=1., max_foreign_coverage=0., **LEGACY_CLEANUP, **RF_DEFAULTS,
                masked_identity_crop=False, expand_boxes=True, max_box_area_ratio=2., max_side_expansion=.5)


def additional_instance(s):
    return (s.get('rf_mask_first') and s.get('mode') == 'all' and s.get('rf_local_retry')
            and s.get('rf_soft_masks') and not any(s.get(k) for k in (
                'rf_rerank_candidates', 'rf_negative_enabled', 'rf_contact_recovery',
                'rf_keypoint_check', 'rf_limb_guard', 'rf_temporal_limbs', 'rf_contact_temporal')))


def retained_head_retry(record):
    # Ordinary pose fallback does not own an RF rotation trace.
    trace = record.get('rf_pose') or record.get('rf_mask_first_bypass') or {}
    return trace.get('head_retry') or {}


def head_retry(s):
    return (s.get('rf_mask_first') and s.get('mode') == 'all' and s.get('rf_local_retry')
            and s.get('rf_soft_masks') and (_frame_ownership.get() >= 18 or s.get('rf_contact_recovery'))
            and s.get('mask_contact_confirmation', True)
            and s.get('rf_rotation') in ('adaptive', 'targeted', 'all'))


def mesh_temporal(settings):
    return (settings.get('rf_contact_mesh_temporal') and settings.get('rf_contact_mesh')
            and not settings.get('rf_contact_mesh_anny'))


def validate(pose):
    from .parameter_domains import MASK
    settings = pose['refinement']
    prefix = 'sapiensid.pose.refinement.'
    if type(settings['rf_clip_to_detection_box']) is not bool:
        raise ValueError(prefix + 'rf_clip_to_detection_box must be boolean.')
    if type(settings['enabled']) is not bool:
        raise ValueError(prefix + 'enabled must be boolean.')
    if type(settings.get('mask_contact_confirmation', True)) is not bool:
        raise ValueError(prefix + 'mask_contact_confirmation must be boolean.')
    from .mask_backends import RF_BACKENDS
    for name, value in RF_DEFAULTS.items():
        if isinstance(value, bool) and type(settings[name]) is not bool:
            raise ValueError(prefix + name + ' must be boolean.')
    for key, choices in NEGATIVE_CHOICES.items():
        if settings['rf_negative_' + key] not in choices:
            raise ValueError('pose.mask.rf_negative_mask.' + key + ' must be one of ' + ', '.join(choices))
    for key, values in (('rf_contact_mesh_mode', MESH_MODES), ('rf_contact_mesh_trigger', MESH_TRIGGERS),
                        ('rf_contact_mesh_preview', MESH_PREVIEWS)):
        if settings[key] not in values:
            raise ValueError('pose.mask.' + key + ' must be one of ' + ', '.join(values))
    if settings['rf_rotation'] not in RF_ROTATIONS:
        raise ValueError(prefix + 'rf_rotation must be one of ' + ', '.join(RF_ROTATIONS) + '.')
    if settings['enabled'] and settings['rf_mask_first']:
        if settings['backend'] not in RF_BACKENDS or pose['backend'] not in TOP_DOWN:
            raise ValueError('pose.mask.rf_mask_first requires RF-DETR-Seg and a top-down pose estimator.')
        if settings['rf_rival'] > settings['rf_background']:
            raise ValueError('pose.mask.rf_rival cannot exceed rf_background.')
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
    if pose['backend'] not in (*TOP_DOWN, 'rtmo'):
        raise ValueError(prefix + 'enabled requires a supported COCO17 pose backend.')
    if pose['backend']=='rtmo' and use['pose_refinement']:
        raise ValueError('pose.mask.apply_to.pose_refinement is unsupported for RTMO; use mask-only refinement.')
    if settings['bidirectional_prompts'] and not use['pose_refinement']:
        raise ValueError(prefix+'bidirectional_prompts requires a top-down estimator with an independent second pass.')
    if settings['mode'] not in ('all', 'overlap'):
        raise ValueError(prefix + 'mode must be all or overlap.')
    for key, domain in MASK.items():
        if key == 'min_recovery_mask_score' and settings[key] is None:
            continue
        domain.validate(settings[key], prefix + key)
    if settings['min_prompt_points'] > settings['max_prompt_points']:
        raise ValueError(prefix + 'min_prompt_points exceeds max_prompt_points.')
    value = settings['directory']
    if not isinstance(value, str) or '\x00' in value or value and not value.strip():
        raise ValueError(prefix + 'directory requires a local path.')


def contract(settings, *, generic=False):
    from . import sam_pose2seg_registry as registry
    active = {k: v for k, v in settings.items() if k != 'directory' and k not in LEGACY_CLEANUP}
    from .mask_usage import applications
    if not settings.get('rf_mask_first'):
        for name in RF_DEFAULTS:
            active.pop(name, None)
    else:
        active['rf_pipeline'] = _rf_pipeline.get() if settings.get('rf_local_retry') else 1
        if settings.get('rf_sam_fallback') and _frame_ownership.get() >= 1:
            active['rf_sam_frame_peers'] = 1
        if settings.get('rf_soft_masks') and _frame_ownership.get() >= 2:
            active['rf_incomplete_soft_planes'] = 'abstain-v1'
            if (_frame_ownership.get() >= 3 and settings.get('rf_local_retry')
                    and settings.get('recover_prompt_points') and not settings.get('rf_rerank_candidates')
                    and not settings.get('rf_negative_enabled')):
                active['rf_disputed_torso'] = 1
            if _frame_ownership.get() >= 4 and settings.get('rf_local_retry') and settings.get('mode') == 'all':
                active['rf_overflow_pose'] = 2 if _frame_ownership.get() >= 6 else 1
                if _frame_ownership.get() >= 16 and not generic and head_retry(settings):
                    active['rf_head_retry'] = _frame_ownership.get() - 15
                if _frame_ownership.get() >= 15:
                    active['rf_pose_ownership'] = 1
                if _frame_ownership.get() >= 5 and not (settings.get('rf_rerank_candidates')
                                                         or settings.get('rf_negative_enabled')):
                    active['rf_exclusive_pair'] = 2 if _frame_ownership.get() >= 12 else 1
                    if _frame_ownership.get() >= 7:
                        active['rf_shoulder_pose'] = 1
                    if _frame_ownership.get() >= 8:
                        if additional_instance(settings):
                            active['rf_unassigned'] = 1
                            if _frame_ownership.get() >= 13:
                                active['rf_composite_assignment'] = 1
                            if _frame_ownership.get() >= 10 and settings.get('recover_prompt_points'):
                                active['rf_torso_crop'] = 2 if _frame_ownership.get() >= 11 else 1
                            if _frame_ownership.get() >= 9 and settings.get('rf_rotation') in ('adaptive','targeted'):
                                active['rf_unassigned_head'] = 1
                                if (_frame_ownership.get() >= 14 and settings.get('recover_prompt_points')
                                        and not settings.get('rf_sam_fallback')):
                                    active['rf_wrist_crop'] = 1
        if settings.get('rf_local_retry') or settings.get('rf_contact_rank'):
            active['rf_owner_regions'] = 1
        if not active.get('rf_rerank_candidates'):
            active.pop('rf_rerank_candidates', None)
        if not active.get('rf_seg_rotation_retry'):
            active.pop('rf_seg_rotation_retry', None)
        if not active.get('rf_recover_pair'):
            active.pop('rf_recover_pair', None)
        for key in ('rf_unsupported_area','rf_partial_pair_torso','rf_separated_probe'):
            if not active.get(key):
                active.pop(key,None)
        if not active.get('rf_single_box_risk'):
            active.pop('rf_single_box_risk', None)
        if not active.get('rf_detector_retry_score'):
            active.pop('rf_detector_retry_score', None)
        for key in RF_DEFAULTS:
            if key.startswith('rf_contact_') and not active.get(key):
                active.pop(key, None)
        from . import rf_contact_priority
        # A Tuner-only preview must never invalidate a scan. Strict keeps historical decisions.
        active.pop('rf_contact_mesh_preview', None)
        if not active.get('rf_contact_mesh') or active.get('rf_contact_mesh_trigger') == 'strict':
            active.pop('rf_contact_mesh_trigger', None)
        if rf_contact_priority.enabled(active) and rf_contact_priority.current.get():
            active['contact_priority_version'] = 1
        if not active.get('rf_limb_guard'):
            active.pop('rf_limb_guard', None)
        if not active.get('rf_contact_mesh') or active.get('rf_contact_mesh_anny'):
            active.pop('rf_contact_mesh_mask_conditioning', None)
            active.pop('rf_contact_mesh_pose_ranking', None)
            active.pop('rf_contact_mesh_keypoint_prompt', None)
            active.pop('rf_contact_mesh_rgb_verification', None)
            active.pop('rf_contact_mesh_joint_ranking', None)
            active.pop('rf_contact_mesh_temporal', None)
            active.pop('rf_contact_mesh_multi_candidates', None)
        if not active.get('rf_contact_mesh_candidates') or not active.get('rf_negative_enabled'):
            active.pop('rf_contact_mesh_multi_candidates', None)
        if not active.get('rf_negative_enabled'):
            active.pop('rf_contact_contour_edge_check', None)
        if not active.get('rf_contact_mesh_mask_conditioning') or active.get('rf_contact_mesh_mode') == 'single':
            active.pop('rf_contact_mesh_mode', None)
        if active.get('rf_contact_mesh') and active.get('rf_contact_mesh_anny'):
            from .rf_contact_anny import VERSION
            active['rf_contact_mesh_weights'] = ('anny', VERSION)
        elif active.get('rf_contact_mesh'):
            from .sam_3d_body_assets import FILES, SOURCES
            active['rf_contact_mesh_weights'] = tuple(digest for _, digest in FILES.values())
            active['rf_contact_mesh_sources'] = tuple(rev for rev, _, _ in SOURCES.values())
            if active.get('rf_contact_mesh_fov'):
                from .sam_3d_body_fov import SOURCE, WEIGHTS
                active['rf_contact_mesh_camera'] = (SOURCE, WEIGHTS)
        if 'rf_contact_mesh_camera' not in active:
            active.pop('rf_contact_mesh_fov', None)
        if not active.get('rf_contact_parts'):
            active.pop('rf_contact_parts_limb_check', None)
        if active.get('rf_contact_parts'):
            from .rf_contact_parts import REVISION
            active['rf_contact_parts_revision'] = REVISION
        if active.get('rf_contact_rtmo') or active.get('rf_contact_mesh_rgb_verification'):
            from .rtmo_registry import SHA256 as rtmo_digest
            active['rf_contact_rtmo_weights'] = rtmo_digest
        if settings['rf_keypoint_check']:
            from .rf_keypoints import SHA256
            active['rf_keypoint_weights'] = SHA256
    active['pose_second_pass'] = applications(settings, generic=generic)['pose_refinement']
    if not active.get('rf_negative_enabled'):
        for name in NEGATIVE_DEFAULTS:
            active.pop(name, None)
    else:
        active['rf_negative_ownership'] = _ownership.get()
    active.pop('generic_second_pass', None)
    # Keep old pose and body cache keys when there is no competing view.
    rotations = active.get('rf_mask_first') and active['rf_rotation'] != 'off'
    if not active.get('limb_drift_fraction') or not (rotations or active['pose_second_pass']):
        active.pop('limb_drift_fraction', None)
    else:
        active['limb_selection'] = 'anchored-chains-v1'
    from .mask_backends import RF_BACKENDS
    if not active.get('rf_clip_to_detection_box') or active.get('backend') not in RF_BACKENDS:
        active.pop('rf_clip_to_detection_box', None)
        active.pop('rf_detection_box_padding', None)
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
    pose = config.data['sapiensid']['pose']
    precision = precision_contract(config).get('inference_precision', {})
    result = contract(pose['refinement'], generic=True)
    if result.get('limb_selection') and result['pose_second_pass']:
        result['limb_min_score'] = pose['keypoint_score_threshold']
    return dict(result, sam_precision=precision.get('sam_precision', 'fp32'))
