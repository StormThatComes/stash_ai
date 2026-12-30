"""Public v2 YAML paths and their stable internal recognition settings.

Each row names a public group, its internal group, and leaves. An equals sign
renames a leaf (public=internal). Order also defines the printed document.
"""
from collections.abc import Mapping
import re

from stash_ai.byte_units import bytes_to_mb
from .config_units import BYTE_LIMITS, from_mb

_GROUPS = (
    ('face.detector', 'models', 'backend=detector'),
    ('face.detector', 'detection', 'score_threshold nms_threshold max_faces_per_frame landmarks_from_facebox pose_guided_rotation candidate_score_threshold alignment_retry_error'),
    ('face.quality', 'detection',
     'min_face_pixels small_query_min_pixels mesh_crop_retry mesh_retry_query_only measure_kim_blur max_kim_blur max_kim_motion max_kim_defocus min_sharpness sharpness_mode min_focus_sharpness min_motion_sharpness min_directional_sharpness min_regional_sharpness min_texture_sharpness sharpness_metric profile_min_sharpness quality_diagnostics min_visible_face_fraction faceocc_logit_threshold visibility_region min_face_source_fraction max_pose_deviation require_complete_face'),
    ('face.recognizer', 'models', 'backend=recognizer alignment_filter'),

    ('pose.detector', 'sapiensid.pose',
     'backend=detector score_threshold nms_threshold max_people_per_frame frame_batch_size=batch_size'),
    ('pose.detector.yolo', 'sapiensid.pose', 'path sha256'),
    ('pose.detector.dfine', 'sapiensid.pose', 'directory=dfine_directory'),
    ('pose.detector.rfdetr_xl', 'sapiensid.pose', 'directory=rfdetr_directory'),
    ('pose.estimator', 'sapiensid.pose', 'backend keypoint_score_threshold'),
    ('pose.estimator.first_pass', 'sapiensid.pose', 'resize=first_pass_resize padding=first_pass_padding '
     'upscale=first_pass_upscale downscale=first_pass_downscale'),
    ('pose.estimator.rtmo', 'sapiensid.pose', 'directory=rtmo_directory torso_nms=rtmo_torso_nms'),
    ('pose.estimator.cigpose_l', 'sapiensid.pose', 'directory=cigpose_directory batch_size=cigpose_batch_size'),
    ('pose.estimator.vitpose_plus_large', 'sapiensid.pose', 'directory=vitpose_directory batch_size=vitpose_batch_size'),
    ('pose.estimator.sapiens', 'sapiensid.pose',
     'directory=sapiens_directory variant=sapiens_variant batch_size=sapiens_batch_size'),
    ('pose.estimator.pmpose', 'sapiensid.pose',
     'directory=pmpose_directory variant=pmpose_variant batch_size=pmpose_batch_size '
     'presence_threshold=pmpose_presence_threshold visibility_threshold=pmpose_visibility_threshold'),
    ('pose.mask', 'sapiensid.pose.refinement',
     'enabled backend directory mode overlap_threshold '
     'rf_clip_to_detection_box rf_detection_box_padding '
     'rf_mask_first rf_soft_masks rf_match_margin rf_min_coverage rf_pixel_margin rf_background rf_rival '
     'rf_mask_dedup rf_rotation rf_min_joints rf_local_retry rf_roi_padding rf_keypoint_check rf_min_score '
     'rf_sam_fallback rf_sam_score rf_temporal_limbs rf_max_instances rf_rerank_candidates '
     'rf_seg_rotation_retry '
     'rf_recover_pair '
     'rf_single_box_risk rf_unsupported_area rf_partial_pair_torso rf_separated_probe '
     'rf_detector_retry_score '
     'rf_contact_recovery '
     'rf_contact_profile '
     'rf_contact_rtmo '
     'rf_contact_roi_retry '
     'rf_contact_rank '
     'rf_contact_islands '
     'rf_contact_parts '
     'rf_contact_temporal '
     'rf_contact_mesh '
     'rf_contact_mesh_trigger rf_contact_mesh_preview '
     'rf_contact_reserve_jobs '
     'rf_contact_parts_candidates '
     'rf_contact_mesh_mask_conditioning '
     'rf_contact_mesh_candidates '
     'rf_contact_mesh_anny '
     'rf_contact_mesh_pose_ranking '
     'rf_contact_mesh_mode '
     'rf_contact_limb_width_check '
     'rf_contact_mesh_keypoint_prompt '
     'rf_contact_mesh_rgb_verification '
     'rf_contact_mesh_joint_ranking '
     'rf_contact_mesh_multi_candidates '
     'rf_contact_parts_limb_check '
     'rf_contact_contour_edge_check '
     'rf_contact_mesh_temporal '
     'rf_contact_mesh_fov '
     'rf_limb_guard '
     'max_retry_jobs_per_cue max_retry_jobs_per_scene max_mask_combinations bidirectional_prompts negative_limb_prompts joint_limb_ownership max_limb_length_ratio max_decoder_attempts limb_drift_fraction limb_peer_distance_fraction limb_peer_min_pixels limb_contact_reach_ratio min_keypoint_score min_presence min_visibility '
     'min_recovery_mask_score adaptive_decoder_retries recover_prompt_points min_prompt_points max_prompt_points max_negative_prompt_points_per_neighbor min_mask_score min_prompt_coverage max_foreign_coverage '
     'min_island_pixels min_island_fraction max_island_gap_fraction bridge_radius_pixels max_bridge_lobe_fraction '
     'min_limb_path_coverage min_limb_foreign_distance_pixels min_foreign_island_points '
     'max_box_area_ratio max_side_expansion'),
    ('pose.mask.apply_to', 'sapiensid.pose.refinement',
     'sharpness=mask_sharpness body_encoder_input=masked_identity_crop pose_refinement=pose_second_pass '
     'keypoint_filtering=mask_keypoint_filtering box_expansion=expand_boxes '
     'overlap=mask_overlap body_admission=mask_body_admission contact_confirmation=mask_contact_confirmation'),
    ('pose.mask.rf_negative_mask', 'sapiensid.pose.refinement',
     'enabled=rf_negative_enabled backend=rf_negative_backend mode=rf_negative_mode '
     'strategy=rf_negative_strategy use_peer_keypoints=rf_negative_use_peer_keypoints '
     'use_unassigned_faces=rf_negative_use_unassigned_faces '
     'use_unassigned_instances=rf_negative_use_unassigned_instances '
     'min_mask_score=rf_negative_min_mask_score max_removed_fraction=rf_negative_max_removed_fraction '
     'protect_own_keypoints=rf_negative_protect_own_keypoints'),
    ('pose.deduplication', 'sapiensid.pose.deduplication',
     'enabled box_context_retry box_context_retention partial_pose_recovery partial_min_overlap partial_point_distance partial_min_shared_points max_contact_attempts contact_crop_variants contact_min_iou contact_max_iou min_keypoint_score min_presence min_visibility min_shared_points max_point_distance '
     'min_match_fraction'),

    ('body', 'sapiensid', 'enabled'),
    ('body.encoder', 'sapiensid.model', 'variant upscale downscale source_directory checkpoint_directory model_yaml_sha256'),
    ('body.encoder', 'sapiensid.execution', 'batch_size'),
    ('body.collection', 'sapiensid.collection', 'enabled min_person_pixels measure_kim_blur max_kim_blur max_kim_motion max_kim_defocus min_sharpness sharpness_mode min_focus_sharpness min_motion_sharpness min_directional_sharpness min_regional_sharpness max_edge_width_px min_keypoints max_overlap foreground_probe'),
    ('body.collection', 'sapiensid', 'max_head_landmark_error'),

    ('matching.face', 'recognition', 'metric match_threshold ambiguity_margin'),
    ('matching.face', 'clustering', 'cohesion_threshold deduplicate_detections'),
    ('matching.face.samples.minimum', 'clustering',
     'min_face_pixels=min_auxiliary_face_pixels min_sharpness=min_auxiliary_sharpness sharpness_mode=auxiliary_sharpness_mode min_focus_sharpness=auxiliary_min_focus_sharpness min_motion_sharpness=auxiliary_min_motion_sharpness min_directional_sharpness=auxiliary_min_directional_sharpness min_regional_sharpness=auxiliary_min_regional_sharpness '
     'min_texture_sharpness=auxiliary_min_texture_sharpness min_visible_face_fraction=min_auxiliary_visible_face_fraction'),
    ('matching.face.samples.references', 'clustering',
     'max_samples_per_person max_people_per_lookup'),
    ('matching.face.anchors', 'recognition', 'min_identity_support'),
    ('matching.face.anchors', 'clustering', 'revalidate_face_anchors anchor_review_max_cues'),
    ('matching.face.evidence', 'clustering', 'near_duplicate_pixel_rms near_duplicate_similarity'),
    ('matching.face.anchors.quality', 'clustering',
     'min_face_pixels=min_anchor_face_pixels min_sharpness=min_anchor_sharpness sharpness_mode=anchor_sharpness_mode min_focus_sharpness=anchor_min_focus_sharpness min_motion_sharpness=anchor_min_motion_sharpness min_directional_sharpness=anchor_min_directional_sharpness min_regional_sharpness=anchor_min_regional_sharpness '
     'min_texture_sharpness=anchor_min_texture_sharpness min_visible_face_fraction=min_anchor_visible_face_fraction '
     'max_pose_deviation=max_anchor_pose_deviation small_face_max_pose_deviation=small_anchor_max_pose_deviation'),
    ('matching.face.auxiliary', 'clustering', 'enabled=auxiliary_matching min_support=auxiliary_min_support'),
    ('matching.face.views', 'clustering',
     'prototypes_enabled=view_prototypes_enabled anchor_view_matching strict_appearance_matching '
     'anchor_outlier_quarantine context_view_enrichment corroborated_view_enrichment '
     'adaptive_view_witnesses match_threshold=view_match_threshold '
     'cohesion_threshold=view_cohesion_threshold ambiguity_margin=view_ambiguity_margin '
     'min_support=view_min_support attach_min_support=view_attach_min_support '
     'max_prototypes_per_person=max_view_prototypes_per_person max_witnesses=max_view_witnesses'),
    ('matching.face.same_scene', 'clustering', 'match_bonus=same_scene_match_bonus min_support=same_scene_min_support'),
    ('matching.face.cross_scene', 'recognition',
     'provisional=cross_scene_provisional min_merge_support cooccurrence_merge_threshold'),

    ('matching.body.identities', 'sapiensid.identities',
     'enabled correct_contact_face_links defer_contact_births contact_birth_support mixed_mask_score_penalty contact_max_cues contact_max_hidden contact_max_people tracklet_matching body_first_matching extended_track_graph turn_recovery turn_similarity_discount endpoint_matching match_threshold cohesion_threshold track_similarity_threshold scene_match_bonus scene_bonus_mode ambiguity_margin min_support attach_min_support '
     'min_appearance_distance'),
    ('matching.body.anchors', 'sapiensid.identities',
     'min_keypoints=anchor_min_keypoints min_person_pixels=anchor_min_person_pixels '
     'min_sharpness=anchor_min_sharpness sharpness_mode=anchor_sharpness_mode min_focus_sharpness=anchor_min_focus_sharpness min_motion_sharpness=anchor_min_motion_sharpness min_directional_sharpness=anchor_min_directional_sharpness min_regional_sharpness=anchor_min_regional_sharpness max_edge_width_px=anchor_max_edge_width_px'),
    ('matching.body.anchors.keypoint_rules', 'sapiensid.identities.anchor_keypoint_rules', 'all any'),
    ('matching.body.anchors.face_landmark_fallback', 'sapiensid.identities.anchor_face_landmark_fallback',
     'enabled points min_face_score max_eye_pose_deviation'),
    ('matching.body.global', 'sapiensid.global_matching',
     'enabled match_threshold cohesion_threshold ambiguity_margin min_support max_references'),
    ('matching.hybrid', 'sapiensid.matching', 'face_floor person_threshold ambiguity_margin min_support'),
    ('matching.consolidation', 'sapiensid.consolidation', 'scope scene_ids max_scenes'),

    ('portraits', 'portraits', 'enabled'),
    ('portraits.selection', 'portraits', 'kind auto_precedence anchor_only max_candidates'),
    ('portraits.quality', 'portraits',
     'min_face_pixels min_sharpness min_visible_face_fraction max_pose_deviation min_exposure '
     'max_exposure max_clipped_fraction'),
    ('portraits.crop', 'portraits', 'aspect_ratio margin'),
    ('portraits.weights', 'portraits.weights',
     'visibility face_isolation frontal resolution sharpness exposure neutral_expression open_eyes closed_mouth '
     'open_mouth'),
    ('portraits.source', 'portraits', 'kind=source ffmpeg time_offsets timeout_seconds max_video_mb=max_video_bytes'),
    ('portraits.output', 'portraits', 'jpeg_quality'),

    ('execution', 'execution', 'host_memory_mb=host_memory_bytes'),
    ('execution.models', 'models', 'directory download_missing'),
    ('execution.models', 'execution', 'verified_cache_mb=model_bytes_cache_bytes'),
    ('execution.gpu', 'models', 'device'),
    ('execution.gpu', 'execution', 'model_policy=gpu_model_policy log_vram cpu_residency_mb=cpu_residency_bytes sequential_scene_batch_size deferred_body_mb=deferred_body_bytes sam_frame_batch_size sam_prompt_batch_size refinement_queue_mb=refinement_queue_bytes pmpose_fused_flip pmpose_precision sam_precision profile_every_n_batches=profile_cuda_every rfdetr_precision cigpose_precision vitpose_precision vitpose_device_decode sapiens_precision sapiens_device_decode sapiens_coco17_head'),
    ('execution.scan', 'execution',
     'retained_memory_mb=retained_memory_bytes max_cues checkpoint_cues timeout_seconds cpu_workers=scan_cpu_workers queue_mb=scan_queue_bytes '
     'detector_batch_size recognizer_batch_size kim_batch_size prefetch_frames prefetch_scenes prefetch_scene_depth media_cache_mb=media_cache_bytes '
     'sprite_cache_mb=sprite_cache_bytes inference_cache_mb=inference_cache_bytes rf_detector_prepass'),
    ('execution.rebuild', 'execution',
     'disk_total_mb=disk_total_bytes disk_free_mb=disk_free_bytes sqlite_cache_mb=rebuild_sqlite_cache_bytes scratch_mb=rebuild_scratch_bytes scratch_directory=rebuild_scratch_directory '
     'parallel_scenes=rebuild_parallel_scenes storage=rebuild_storage workers=rebuild_workers native_threads=rebuild_native_threads '
     'cohort_backend=rebuild_cohort_backend nomination_device=rebuild_nomination_device '
     'prefetch_scenes=rebuild_prefetch_scenes profile=profile_rebuild memory_mb=rebuild_memory_bytes '
     'cache_mb=rebuild_cache_bytes matrix_cache_mb=rebuild_matrix_cache_bytes '
     'queue_mb=rebuild_queue_bytes checkpoint_mode=rebuild_checkpoint_mode checkpoint_scenes=rebuild_checkpoint_scenes '
     'checkpoint_mb=rebuild_checkpoint_bytes replay_snapshot_mb=replay_snapshot_bytes pixel_index_mb=pixel_index_bytes derived_cache_mb=derived_cache_bytes'),
    ('execution.rebuild.face', 'clustering', 'reference_mb=max_reference_bytes'),
    ('execution.rebuild.body', 'sapiensid.execution',
     'max_candidate_pairs max_witness_comparisons reference_mb=reference_bytes witness_cache_mb=witness_cache_bytes plan_mb=plan_bytes'),
    ('execution.solver', 'execution', 'initial_scenes=solver_initial_scenes maximum_scenes=solver_maximum_scenes '
     'defer_window=solver_defer_window strict=solver_strict stop_on_stagnation=solver_stop_on_stagnation compare_scene_strategies=solver_compare_scene_strategies'),
    ('execution.portraits', 'execution',
     'cpu_threads=portrait_cpu_threads faceocc_batch_size=portrait_faceocc_batch_size '
     'ranking_cache_mb=portrait_ranking_cache_bytes prefetch=prefetch_portraits'),

    ('storage', 'storage', 'output_directory database max_crop_mb=max_crop_bytes crop_policy'),
    ('storage', 'sapiensid.storage', 'retain_person_crops retain_body_masks'),
    ('storage.retention', 'storage.retention',
     'auto_prune keep_previous_scans keep_previous_person_contracts prune_obsolete_crops'),
    ('names', 'names', 'file'),
)


def _paths():
    result = {}
    for public, internal, leaves in _GROUPS:
        for field in leaves.split():
            key, _, renamed = field.partition('=')
            result[f'{public}.{key}'] = f'{internal}.{renamed or key}'
    return result


PUBLIC_PATHS = _paths()
INTERNAL_PATHS = {value: key for key, value in PUBLIC_PATHS.items()}
LEGACY_BYTE_PATHS = {key[:-3] + '_bytes': value for key, value in PUBLIC_PATHS.items()
                     if value.endswith('_bytes')}
LEGACY_BYTE_PATHS['matching.face.samples.references.max_reference_bytes'] = 'clustering.max_reference_bytes'
LEGACY_REFERENCE_MB = 'matching.face.samples.references.max_reference_mb'
LEGACY_MASK_PATHS = {key.replace('pose.mask.', 'pose.refinement.', 1): value
                     for key, value in PUBLIC_PATHS.items()
                     if key.startswith('pose.mask.') and not key.startswith('pose.mask.apply_to.')}
LEGACY_MASK_PATHS.update({
    'pose.refinement.masked_identity_crop': 'sapiensid.pose.refinement.masked_identity_crop',
    'pose.refinement.expand_boxes': 'sapiensid.pose.refinement.expand_boxes',
    'pose.refinement.generic_second_pass': 'sapiensid.pose.refinement.generic_second_pass',
})


def canonical_path(path):
    if path == LEGACY_REFERENCE_MB:
        return 'execution.rebuild.face.reference_mb'
    internal = LEGACY_MASK_PATHS.get(path)
    if path == 'sapiensid.pose.refinement.generic_second_pass':
        internal = path
    if internal is None:
        return path
    if internal.endswith('.generic_second_pass'):
        return 'pose.mask.apply_to.pose_refinement'
    return INTERNAL_PATHS[internal]


VITPOSE_BATCH = 'pose.estimator.vitpose_plus_large.batch_size'


def put(document, path, value):
    parts = path.split('.')
    for key in parts[:-1]:
        document = document.setdefault(key, {})
    document[parts[-1]] = value


def get(document, path):
    for key in path.split('.'):
        document = document[key]
    return document


def leaf_items(document, prefix=''):
    for key, value in document.items():
        if '.' in key:
            raise ValueError(f'Use nested YAML mappings for {prefix}{key}.')
        name = prefix + key
        if isinstance(value, Mapping) and value:
            yield from leaf_items(value, name + '.')
        else:
            yield name, value


POINT_FIELDS = ('min_keypoint_score', 'min_presence', 'min_visibility')
POINT_STAGES = ('mask', 'deduplication')


def apply_v2(data, supplied):
    """Apply external overrides to a fresh internal defaults tree."""
    from .config import _number
    body = data['sapiensid']
    body['enabled'] = True
    body['pose'].update(detector='rfdetr_xl', backend='pmpose')
    from .parameter_domains import BATCH, PROBABILITY
    shared = dict.fromkeys(POINT_FIELDS, .5)
    shared_paths = {f'pose.point_quality.{field}': field for field in POINT_FIELDS}
    seen = set()
    for key, value in leaf_items(supplied):
        if key == LEGACY_REFERENCE_MB:
            key = 'execution.rebuild.face.reference_mb'
        if key == 'version':
            continue
        if key in shared_paths:
            PROBABILITY.validate(value, key)
            shared[shared_paths[key]] = value
            continue
        internal = PUBLIC_PATHS.get(key, LEGACY_BYTE_PATHS.get(key, LEGACY_MASK_PATHS.get(key)))
        if internal is None:
            if value == {} and (key == 'pose.point_quality' or any(p.startswith(key + '.') for p in (*PUBLIC_PATHS, *LEGACY_MASK_PATHS))):
                continue
            raise ValueError(f'{key}: unknown v2 setting or expected a mapping.')
        if internal in seen:
            raise ValueError(f'{key}: do not combine legacy and canonical settings for the same parameter.')
        if key.startswith('pose.mask.apply_to.') and type(value) is not bool:
            raise ValueError(f'{key}: expected true or false.')
        seen.add(internal)
        if key in PUBLIC_PATHS and internal.endswith('_bytes'):
            value = from_mb(internal, value, name=key)
        elif key in LEGACY_BYTE_PATHS:
            low, high = BYTE_LIMITS[internal]
            _number(value, key + ' (legacy bytes)', low,
                    float('inf') if high is None else high, integer=True)
        put(data, internal, value)
    if ('sapiensid.pose.refinement.generic_second_pass' in seen
            and 'sapiensid.pose.refinement.pose_second_pass' in seen):
        raise ValueError('Do not combine generic_second_pass and pose.mask.apply_to.pose_refinement.')
    source_body = supplied.get('body', {})
    if 'enabled' not in source_body.get('collection', {}):
        body['collection']['enabled'] = body['enabled']
    source_matching = supplied.get('matching', {}).get('body', {})
    if 'enabled' not in source_matching.get('identities', {}):
        body['identities']['enabled'] = body['collection']['enabled']
    if 'enabled' not in source_matching.get('global', {}):
        body['global_matching']['enabled'] = body['identities']['enabled']
    source_pose = supplied.get('pose', {})
    if 'sapiensid.pose.refinement.enabled' not in seen:
        body['pose']['refinement']['enabled'] = body['pose']['backend'] == 'pmpose'
    for stage in POINT_STAGES:
        internal_stage = 'refinement' if stage == 'mask' else stage
        source = dict(source_pose.get('refinement', {}), **source_pose.get('mask', {})) if stage == 'mask' else source_pose.get(stage, {})
        for field in POINT_FIELDS:
            if source.get(field) is None:
                body['pose'][internal_stage][field] = shared[field]
    # V1 used one batch for frames and ViTPose crops. Canonicalize equal
    # values so equivalent configurations keep historical hashes and snapshots.
    pose = data['sapiensid']['pose']
    batch = pose.get('vitpose_batch_size', 4)
    BATCH.validate(batch, VITPOSE_BATCH)
    if batch == pose['batch_size']:
        pose.pop('vitpose_batch_size', None)
    else:
        pose['vitpose_batch_size'] = batch


def v2_document(data, *, source=b''):
    """Return a complete external document from effective internal settings."""
    from .config import parse_yaml, plain
    result = {'version': 2}
    for public, internal in PUBLIC_PATHS.items():
        if public == 'pose.mask.apply_to.pose_refinement':
            from .mask_usage import applications
            pose = data['sapiensid']['pose']
            value = applications(pose['refinement'], generic=pose['backend'] != 'pmpose')['pose_refinement']
        elif public == VITPOSE_BATCH:
            pose = data['sapiensid']['pose']
            value = pose.get('vitpose_batch_size', pose['batch_size'])
        else:
            value = get(data, internal)
        put(result, public, public_value(internal, plain(value)))
    # Preserve an explicit override even if it currently equals its inherited
    # value. A later edit to the shared threshold must still respect it.
    original = parse_yaml(source) if source else {}
    source_pose = original.get('pose', {}) if original.get('version') == 2 else {}
    pose = result['pose']
    shared = {}
    for field in POINT_FIELDS:
        first, second = (pose[stage][field] for stage in POINT_STAGES)
        default = source_pose.get('point_quality', {}).get(field, .5)
        if original.get('version') != 2 and first == second:
            default = first
        shared[field] = default
        for stage in POINT_STAGES:
            source = dict(source_pose.get('refinement', {}), **source_pose.get('mask', {})) if stage == 'mask' else source_pose.get(stage, {})
            explicit = source.get(field) is not None
            if not explicit and pose[stage][field] == default:
                pose[stage][field] = None
    result['pose'] = {'detector': pose['detector'], 'estimator': pose['estimator'],
                      'point_quality': shared, 'mask': pose['mask'],
                      'deduplication': pose['deduplication']}
    return result


def internal_path(path):
    """Resolve a v2 field, including an indexed regional-rule minimum."""
    if path == LEGACY_REFERENCE_MB:
        return 'clustering.max_reference_bytes'
    if path in LEGACY_MASK_PATHS:
        return LEGACY_MASK_PATHS[path]
    if path in PUBLIC_PATHS:
        return PUBLIC_PATHS[path]
    if path in LEGACY_BYTE_PATHS:
        return LEGACY_BYTE_PATHS[path]
    rules = 'matching.body.anchors.keypoint_rules'
    if path == rules or path.startswith(rules + '.'):
        return 'sapiensid.identities.anchor_keypoint_rules' + path[len(rules):]
    return path


def public_path(path):
    rules = 'sapiensid.identities.anchor_keypoint_rules'
    if path == rules or path.startswith(rules + '.'):
        return 'matching.body.anchors.keypoint_rules' + path[len(rules):]
    if path == 'sapiensid.pose.refinement.generic_second_pass':
        return 'pose.mask.apply_to.pose_refinement'
    return INTERNAL_PATHS[path]


def internal_setting(path, value):
    """Resolve a public edit and convert MB; internal/legacy byte edits stay bytes."""
    resolved = internal_path(path)
    if (path in PUBLIC_PATHS or path == LEGACY_REFERENCE_MB) and resolved.endswith('_bytes'):
        value = from_mb(resolved, value, name=path)
    return resolved, value


def public_value(path, value):
    return bytes_to_mb(value) if path.endswith('_bytes') else value


def v2_patch(internal_patch):
    # Proposals arrive sorted by internal parameter names. Emit their public
    # paths in the same pipeline order as full exports and the shipped YAML.
    values = {INTERNAL_PATHS[path]: public_value(path, value)
              for path, value in leaf_items(internal_patch)}
    result = {}
    for path in PUBLIC_PATHS:
        if path in values:
            put(result, path, values[path])
    return result


def v2_error(error):
    """Name invalid values using the paths the operator can edit in v2."""
    def replace_path(match):
        path = match.group()
        if path.startswith('sapiensid.identities.anchor_keypoint_rules'):
            return public_path(path)
        return INTERNAL_PATHS.get(path, path)
    return re.sub(r'[a-z_]+(?:\.[a-z_0-9]+)+', replace_path, str(error))
