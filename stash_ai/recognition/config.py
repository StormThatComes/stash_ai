"""Versioned, immutable face-only configuration and semantic stage identities."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from types import MappingProxyType


DEFAULT_SMALL_ANCHOR_POSE = .50
DEFAULT_MIN_FACE_SOURCE_FRACTION = 0.85
DEFAULT_FACEOCC_LOGIT_THRESHOLD = 0.0
MAX_FLOAT32 = float.fromhex('0x1.fffffep127')


def defaults():
    # Conservative starting policies; these are not calibrated probabilities or
    # claims about accuracy on an operator's VTT thumbnails.
    from .kim_policy import DEFAULTS as kim_defaults
    from .sharpness_gates import defaults as sharpness_defaults
    from .person_signal import defaults as person_defaults
    return {
        'sapiensid': person_defaults(),
        'version': 1,
        'models': {'detector': 'scrfd_10g', 'recognizer': 'sface', 'alignment_filter': 'bilinear', 'device': 'cuda',
                   'directory': 'recognition_models', 'download_missing': True},
        'detection': {**sharpness_defaults(face=True), **kim_defaults, 'score_threshold': .9, 'nms_threshold': .3, 'pose_guided_rotation': False, 'candidate_score_threshold': None, 'alignment_retry_error': 0.,
                      'landmarks_from_facebox': False,
                      'sharpness_metric': 'raw', 'profile_min_sharpness': None, 'quality_diagnostics': False,
                      'min_face_pixels': 32, 'small_query_min_pixels': None, 'mesh_crop_retry': False, 'mesh_retry_query_only': False, 'min_sharpness': 10., 'max_faces_per_frame': 100,
                      'max_pose_deviation': .5, 'min_visible_face_fraction': .8,
                      'min_face_source_fraction': DEFAULT_MIN_FACE_SOURCE_FRACTION,
                      'faceocc_logit_threshold': DEFAULT_FACEOCC_LOGIT_THRESHOLD,
                      'visibility_region': 'mesh',
                      'require_complete_face': True},
        'recognition': {'metric': 'cosine', 'match_threshold': .65,
                        'ambiguity_margin': .1, 'min_identity_support': 1, 'min_merge_support': 3,
                        'cross_scene_provisional': False,
                        'cooccurrence_merge_threshold': .90},
        'clustering': {**sharpness_defaults('anchor_', face=True), **sharpness_defaults('auxiliary_', face=True), 'cohesion_threshold': .60, 'same_scene_match_bonus': .03,
                       'same_scene_min_support': 3, 'max_anchor_pose_deviation': None,
                       'small_anchor_max_pose_deviation': DEFAULT_SMALL_ANCHOR_POSE,
                       'min_anchor_visible_face_fraction': None, 'min_auxiliary_visible_face_fraction': None,
                       'auxiliary_matching': True, 'auxiliary_min_support': 1,
                       'view_prototypes_enabled': False, 'anchor_view_matching': False,
                       'context_view_enrichment': False, 'strict_appearance_matching': False,
                       'corroborated_view_enrichment': True,
                       'anchor_outlier_quarantine': False, 'adaptive_view_witnesses': False,
                       'revalidate_face_anchors': False, 'anchor_review_max_cues': 3,
                       'near_duplicate_pixel_rms': 0., 'near_duplicate_similarity': .995,
                       'deduplicate_detections': False, 'max_view_witnesses': 32,
                       'min_anchor_face_pixels': None, 'min_anchor_sharpness': None,
                       'min_auxiliary_face_pixels': None, 'min_auxiliary_sharpness': None,
                       'view_min_support': 3,
                       'view_cohesion_threshold': .80, 'view_match_threshold': .82,
                       'view_ambiguity_margin': .12, 'view_attach_min_support': 2,
                       'max_view_prototypes_per_person': 4,
                       'max_samples_per_person': 32,
                       'max_people_per_lookup': 20000, 'max_reference_bytes': 134217728},
        'portraits': {'enabled': True, 'kind': 'auto', 'auto_precedence': ['face+pose', 'face', 'pose'],
                     'source': 'vtt', 'anchor_only': False, 'min_face_pixels': 96, 'min_sharpness': 25.,
                     'max_pose_deviation': .35, 'min_exposure': 30., 'max_exposure': 225.,
                     'max_clipped_fraction': .15, 'margin': .35, 'aspect_ratio': None,
                     'jpeg_quality': 90, 'min_visible_face_fraction': .8, 'max_candidates': 8,
                     'time_offsets': [0., -.5, .5], 'timeout_seconds': 30.,
                     'max_video_bytes': 67108864, 'ffmpeg': 'ffmpeg',
                     'weights': {'frontal': 3., 'sharpness': 2., 'resolution': 1., 'exposure': 1., 'visibility': 3.,
                                 'face_isolation': 5., 'neutral_expression': 0., 'closed_mouth': 0., 'open_mouth': 0., 'open_eyes': 0.}},
        'execution': {'deferred_body_bytes': 0,
                      'host_memory_bytes': 0, 'pmpose_precision': 'fp32', 'sam_precision': 'fp32', 'profile_cuda_every': 0, 'sam_frame_batch_size': 4, 'sam_prompt_batch_size': 8, 'refinement_queue_bytes': 134217728, 'pmpose_fused_flip': True, 'retained_memory_bytes': 17179869184, 'model_bytes_cache_bytes': 536870912, 'solver_compare_scene_strategies': False, 'solver_strict': True, 'solver_stop_on_stagnation': False, 'cpu_residency_bytes': 0, 'disk_total_bytes': 0, 'disk_free_bytes': 0, 'rebuild_storage': 'disk', 'rebuild_sqlite_cache_bytes': 67108864, 'rebuild_scratch_bytes': 274877906944, 'rebuild_scratch_directory': None, 'rfdetr_precision': 'fp32', 'vitpose_precision': 'fp32', 'cigpose_precision': 'fp32', 'vitpose_device_decode': False, 'sapiens_precision': 'fp32', 'sapiens_device_decode': False, 'sapiens_coco17_head': False, 'sequential_scene_batch_size': 1, 'gpu_model_policy': 'phase', 'log_vram': True,
                      'rebuild_parallel_scenes': True, 'rebuild_nomination_device': 'cpu', 'rebuild_cohort_backend': 'threads', 'rebuild_workers': 1, 'rebuild_native_threads': 1,
                      'solver_initial_scenes': 4, 'solver_maximum_scenes': 8, 'solver_defer_window': 4,
                      'rebuild_queue_bytes': 67108864,
                      'detector_batch_size': 1, 'scan_cpu_workers': 4, 'scan_queue_bytes': 268435456, 'recognizer_batch_size': 1, 'kim_batch_size': 1,
                      'inference_cache_bytes': 0, 'sprite_cache_bytes': 1073741824, 'media_cache_bytes': 1073741824, 'portrait_ranking_cache_bytes': 16777216, 'prefetch_scene_depth': 3,
                      'derived_cache_bytes': 4294967296, 'pixel_index_bytes': 4294967296, 'rebuild_cache_bytes': 1073741824, 'rebuild_matrix_cache_bytes': 536870912,
                      'max_cues': 0, 'checkpoint_cues': 32, 'timeout_seconds': 120.,
                      'rf_detector_prepass': False,
                      'prefetch_frames': 4, 'prefetch_scenes': True, 'profile_rebuild': False, 'rebuild_prefetch_scenes': False, 'rebuild_checkpoint_mode': 'snapshot', 'rebuild_checkpoint_scenes': 0, 'rebuild_checkpoint_bytes': 536870912, 'prefetch_portraits': True, 'portrait_cpu_threads': 0, 'portrait_faceocc_batch_size': 4, 'rebuild_memory_bytes': 8589934592, 'replay_snapshot_bytes': 68719476736},
        'storage': {'output_directory': None, 'crop_policy': 'all', 'database': 'faces_state.sqlite3', 'max_crop_bytes': 1048576,
                    'retention': {'auto_prune': False, 'keep_previous_scans': 1,
                                  'keep_previous_person_contracts': 1, 'prune_obsolete_crops': True}},
        'names': {'file': None},
    }


def plain(value):
    if isinstance(value, (dict, MappingProxyType)):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(item) for item in value]
    return value


def _json_proxy(value):
    # JSON handles lists, tuples and dicts directly. Only unwrap the current
    # read-only mapping, leaving its children for the encoder to visit once.
    if isinstance(value, MappingProxyType):
        return dict(value)
    raise TypeError(f'Object of type {type(value).__name__} is not JSON serializable')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    default=_json_proxy, allow_nan=False).encode()).hexdigest()


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    return tuple(_freeze(item) for item in value) if isinstance(value, list) else value


def parse_yaml(raw, *, context='Facial recognition', max_bytes=131072):
    import yaml
    if len(raw) > max_bytes:
        raise ValueError(f'{context} YAML exceeds the byte limit.')
    text = raw.decode('utf-8-sig')
    depth = count = 0
    for event in yaml.parse(text):
        count += 1
        if isinstance(event, yaml.AliasEvent):
            raise ValueError(f'{context} YAML aliases are not supported.')
        if isinstance(event, (yaml.MappingStartEvent, yaml.SequenceStartEvent)):
            depth += 1
        if isinstance(event, (yaml.MappingEndEvent, yaml.SequenceEndEvent)):
            depth -= 1
        if count > 20000 or depth > 16:
            raise ValueError(f'{context} YAML exceeds the structure limit.')

    class Loader(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            result = {}
            for key_node, value_node in node.value:
                key = self.construct_object(key_node, deep=deep)
                if not isinstance(key, str) or key in result:
                    raise ValueError(f'{context}: duplicate/non-string YAML key; quote IDs.')
                result[key] = self.construct_object(value_node, deep=deep)
            return result

    return yaml.load(text, Loader=Loader)


def _merge(base, supplied, path=''):
    if path=='sapiensid.identities' and isinstance(supplied,dict) and 'min_seconds' in supplied:
        raise ValueError('sapiensid.identities.min_seconds was removed; delete this key. '
                         'Independent body support now counts distinct cues, without a time-gap threshold.')
    if not isinstance(supplied, dict) or set(supplied) - set(base):
        raise ValueError(f'{path or "configuration"}: unknown keys or expected mapping.')
    for key, value in supplied.items():
        name = f'{path}.{key}' if path else key
        if isinstance(base[key], dict):
            _merge(base[key], value, name)
        else:
            base[key] = value


def _number(value, name, low, high, *, integer=False):
    valid = type(value) is int if integer else type(value) in (int, float)
    if not valid or not low <= value <= high or (type(value) is float and not math.isfinite(value)):
        raise ValueError(f'{name}: expected {"integer" if integer else "finite number"} in [{low}, {high}].')


def validate(data, *, detection_preview=False):
    from .person_signal import validate as validate_person
    from .parameter_domains import FACE_SHARPNESS, MAX_FACES, PROBABILITY
    validate_person(data['sapiensid'], detection_preview=detection_preview)
    output_directory = data['storage']['output_directory']
    if output_directory is not None and (not isinstance(output_directory, str) or not output_directory.strip()):
        raise ValueError('storage.output_directory must be a path or null.')
    if data['storage']['crop_policy'] not in ('all','selected'):
        raise ValueError('storage.crop_policy must be all or selected.')
    retention = data['storage']['retention']
    for key in ('auto_prune', 'prune_obsolete_crops'):
        if type(retention[key]) is not bool:
            raise ValueError('storage.retention.' + key + ' must be boolean.')
    for key in ('keep_previous_scans', 'keep_previous_person_contracts'):
        _number(retention[key], 'storage.retention.' + key, 0, 100, integer=True)
    if type(data['version']) is not int or data['version'] != 1:
        raise ValueError('facial_recognition.yml version must be 1.')
    models = data['models']
    if models['detector'] not in ('yunet', 'scrfd_10g', 'scrfd_2_5g', 'retinaface_r50') or models['recognizer'] not in (
            'sface', 'auraface', 'lvface_b', 'adaface_ir50'):
        raise ValueError('Supported detectors: scrfd_10g, scrfd_2_5g, yunet, retinaface_r50; '
                         'recognizers: sface, auraface, lvface_b, adaface_ir50.')
    from .encoder_resize import FACE_FILTERS
    if models['alignment_filter'] not in FACE_FILTERS:
        raise ValueError(f'face.recognizer.alignment_filter must be one of {FACE_FILTERS}.')
    if models['device'] not in ('auto', 'cpu', 'cuda') or type(models['download_missing']) is not bool:
        raise ValueError('Invalid face device/download policy.')
    for section, names in {
        'detection': ('score_threshold', 'nms_threshold', 'min_visible_face_fraction', 'min_face_source_fraction'),
        'recognition': ('match_threshold', 'ambiguity_margin', 'cooccurrence_merge_threshold'),
        'clustering': ('cohesion_threshold',),
        'portraits': ('max_pose_deviation', 'max_clipped_fraction', 'margin', 'min_visible_face_fraction'),
    }.items():
        for key in names:
            PROBABILITY.validate(data[section][key], f'{section}.{key}')
    if data['detection']['visibility_region'] not in ('mesh', 'mesh_3ddfa_fallback', 'ellipse'):
        raise ValueError('detection.visibility_region must be mesh, mesh_3ddfa_fallback or ellipse.')
    _number(data['detection']['faceocc_logit_threshold'], 'detection.faceocc_logit_threshold', -MAX_FLOAT32, MAX_FLOAT32)
    data['detection']['faceocc_logit_threshold'] = float(data['detection']['faceocc_logit_threshold'])
    if data['detection']['candidate_score_threshold'] is not None:
        _number(data['detection']['candidate_score_threshold'],'detection.candidate_score_threshold',0,data['detection']['score_threshold'])
    PROBABILITY.validate(data['detection']['alignment_retry_error'], 'detection.alignment_retry_error')
    from .sharpness_gates import SPLIT_MODES, validate as validate_split
    from .kim_policy import validate as validate_kim
    validate_kim(data['detection'], 'detection')
    validate_kim(data['sapiensid']['collection'], 'sapiensid.collection')
    validate_split(data['detection'], 'detection', face=True)
    validate_split(data['sapiensid']['collection'], 'sapiensid.collection')
    validate_split(data['sapiensid']['identities'], 'sapiensid.identities', 'anchor_')
    for role in ('anchor', 'auxiliary'):
        validate_split(data['clustering'], 'clustering', role+'_', face=True)
    if data['detection']['sharpness_metric'] not in ('raw','normalized'):
        raise ValueError('detection.sharpness_metric must be raw or normalized.')
    if data['detection']['profile_min_sharpness'] is not None:
        _number(data['detection']['profile_min_sharpness'],'detection.profile_min_sharpness',0,MAX_FLOAT32)
    if type(data['detection'].get('mesh_crop_retry',False)) is not bool:
        raise ValueError('detection.mesh_crop_retry must be boolean.')
    if type(data['detection'].get('mesh_retry_query_only',False)) is not bool:
        raise ValueError('detection.mesh_retry_query_only must be boolean.')
    small = data['detection'].get('small_query_min_pixels')
    if small is not None:
        _number(small,'detection.small_query_min_pixels',8,data['detection']['min_face_pixels']-1,integer=True)
        if not data['detection'].get('measure_kim_blur') or not data['detection']['min_visible_face_fraction']:
            raise ValueError('detection.small_query_min_pixels requires Kim and a positive visibility floor.')
    if type(data['detection']['quality_diagnostics']) is not bool:
        raise ValueError('detection.quality_diagnostics must be boolean.')
    if type(data['detection']['pose_guided_rotation']) is not bool:
        raise ValueError('detection.pose_guided_rotation must be boolean.')
    if type(data['detection']['landmarks_from_facebox']) is not bool:
        raise ValueError('detection.landmarks_from_facebox must be boolean.')
    if data['detection']['max_pose_deviation'] is not None:
        _number(data['detection']['max_pose_deviation'], 'detection.max_pose_deviation', 0, 1)
    anchor = data['clustering']['max_anchor_pose_deviation']
    if anchor is not None:
        _number(anchor, 'clustering.max_anchor_pose_deviation', 0, 1)
    small_pose = data['clustering']['small_anchor_max_pose_deviation']
    if small_pose is not None:
        _number(small_pose, 'clustering.small_anchor_max_pose_deviation', 0, 1)
    detection_pose = data['detection']['max_pose_deviation']
    if anchor is not None and detection_pose is not None and anchor > detection_pose:
        raise ValueError('clustering.max_anchor_pose_deviation must not exceed detection.max_pose_deviation.')
    for key in ('min_anchor_visible_face_fraction','min_auxiliary_visible_face_fraction'):
        value=data['clustering'][key]
        if value is not None:
            _number(value,'clustering.'+key,0,1)
            if value<data['detection']['min_visible_face_fraction']:
                raise ValueError('clustering.'+key+' must not be below detection.min_visible_face_fraction; lower the scan floor first.')
    a=data['clustering']['min_anchor_visible_face_fraction']
    b=data['clustering']['min_auxiliary_visible_face_fraction']
    if a is not None and b is not None and b>a:
        raise ValueError('min_auxiliary_visible_face_fraction must not exceed min_anchor_visible_face_fraction.')
    _number(data['clustering']['anchor_review_max_cues'],'clustering.anchor_review_max_cues',1,12,integer=True)
    _number(data['clustering']['near_duplicate_pixel_rms'],'clustering.near_duplicate_pixel_rms',0,16)
    _number(data['clustering']['near_duplicate_similarity'],'clustering.near_duplicate_similarity',.9,1)
    for key in ('revalidate_face_anchors','anchor_outlier_quarantine','adaptive_view_witnesses','deduplicate_detections'):
        if type(data['clustering'][key]) is not bool:
            raise ValueError('clustering.'+key+' must be boolean.')
    if data['clustering']['anchor_outlier_quarantine'] and not data['clustering']['anchor_view_matching']:
        raise ValueError('anchor_outlier_quarantine requires anchor_view_matching.')
    for suffix,hard,upper in (('face_pixels','min_face_pixels',4096),('sharpness','min_sharpness',100000)):
        anchor=data['clustering']['min_anchor_'+suffix]
        auxiliary=data['clustering']['min_auxiliary_'+suffix]
        for role,value in (('anchor',anchor),('auxiliary',auxiliary)):
            if value is not None:
                low = data['detection'][hard]
                if suffix=='face_pixels' and role=='auxiliary' and small is not None:
                    low = small
                if suffix == 'sharpness' and (data['detection']['sharpness_mode'] != data['clustering'][role+'_sharpness_mode'] or data['detection']['sharpness_mode'] in (*SPLIT_MODES, 'detail')):
                    low = 0
                _number(value,'clustering.min_'+role+'_'+suffix,low,upper)
        comparable = suffix != 'sharpness' or (data['clustering']['anchor_sharpness_mode'] == data['clustering']['auxiliary_sharpness_mode'] != 'detail')
        if comparable and anchor is not None and auxiliary is not None and anchor<auxiliary:
            raise ValueError('Anchor quality floors must not be lower than auxiliary floors.')
    if type(data['recognition']['cross_scene_provisional']) is not bool:
        raise ValueError('recognition.cross_scene_provisional must be boolean.')
    if type(data['clustering']['context_view_enrichment']) is not bool:
        raise ValueError('clustering.context_view_enrichment must be boolean.')
    if type(data['clustering']['strict_appearance_matching']) is not bool:
        raise ValueError('clustering.strict_appearance_matching must be boolean.')
    if data['clustering']['strict_appearance_matching'] and not data['clustering']['anchor_view_matching']:
        raise ValueError('clustering.strict_appearance_matching requires anchor_view_matching.')
    if type(data['clustering']['corroborated_view_enrichment']) is not bool:
        raise ValueError('clustering.corroborated_view_enrichment must be boolean.')
    if data['clustering']['context_view_enrichment'] and not data['clustering']['anchor_view_matching']:
        raise ValueError('clustering.context_view_enrichment requires anchor_view_matching.')
    if type(data['clustering']['anchor_view_matching']) is not bool:
        raise ValueError('clustering.anchor_view_matching must be boolean.')
    from .pose_policy import restricted
    if data['clustering']['anchor_view_matching'] and not restricted(data['clustering']):
        raise ValueError('clustering.anchor_view_matching requires max_anchor_pose_deviation or an anchor visibility limit.')
    if type(data['clustering']['view_prototypes_enabled']) is not bool:
        raise ValueError('clustering.view_prototypes_enabled must be boolean.')
    if (data['clustering']['view_prototypes_enabled'] and
            (not restricted(data['clustering']) or not data['clustering']['auxiliary_matching'])):
        raise ValueError('clustering.view_prototypes_enabled requires an anchor pose limit and auxiliary_matching.')
    for name in ('view_cohesion_threshold', 'view_match_threshold', 'view_ambiguity_margin'):
        _number(data['clustering'][name], 'clustering.' + name, 0, 1)
    if type(data['clustering']['auxiliary_matching']) is not bool:
        raise ValueError('clustering.auxiliary_matching must be boolean.')
    for key in ('solver_initial_scenes', 'solver_maximum_scenes', 'solver_defer_window'):
        value = data['execution'][key]
        if type(value) is not int or not 1 <= value <= 256:
            raise ValueError(f'execution.{key} must be an integer in 1..256.')
    if data['execution']['solver_initial_scenes'] > data['execution']['solver_maximum_scenes']:
        raise ValueError('execution.solver_initial_scenes exceeds execution.solver_maximum_scenes.')
    if type(data['execution']['solver_strict']) is not bool:
        raise ValueError('execution.solver_strict must be boolean.')
    if type(data['execution']['solver_stop_on_stagnation']) is not bool:
        raise ValueError('execution.solver_stop_on_stagnation must be boolean.')
    if type(data['execution']['solver_compare_scene_strategies']) is not bool:
        raise ValueError('execution.solver_compare_scene_strategies must be boolean.')
    if type(data['execution']['profile_rebuild']) is not bool:
        raise ValueError('execution.profile_rebuild must be boolean.')
    if data['execution']['rebuild_nomination_device'] not in ('cpu','auto'):
        raise ValueError('execution.rebuild_nomination_device must be cpu or auto.')
    for key in ('vitpose_device_decode', 'sapiens_device_decode', 'sapiens_coco17_head'):
        if type(data['execution'][key]) is not bool:
            raise ValueError(f'execution.{key} must be boolean.')
    directory=data['execution']['rebuild_scratch_directory']
    if directory is not None and (not isinstance(directory,str) or not directory.strip() or '\x00' in directory):
        raise ValueError('execution.rebuild_scratch_directory must be a path or null.')
    if type(data['execution']['rebuild_parallel_scenes']) is not bool:
        raise ValueError('execution.rebuild_parallel_scenes must be boolean.')
    if data['execution']['rebuild_checkpoint_mode'] not in ('snapshot','incremental'):
        raise ValueError('execution.rebuild_checkpoint_mode must be snapshot or incremental.')
    if data['execution']['rebuild_storage'] not in ('disk','memory'):
        raise ValueError('execution.rebuild_storage must be disk or memory.')
    for name,active in (('rfdetr_precision',data['sapiensid']['pose']['detector']=='rfdetr_xl'),
                        ('cigpose_precision', data['sapiensid']['pose']['backend'] == 'cigpose_l'),
                        ('sapiens_precision', data['sapiensid']['pose']['backend'] == 'sapiens'),
                        ('vitpose_precision',data['sapiensid']['pose']['backend']=='vitpose_plus_large'),
                        ('pmpose_precision',data['sapiensid']['pose']['backend']=='pmpose'),
                        ('sam_precision',data['sapiensid']['pose']['refinement']['enabled'])):
        if detection_preview and not active:
            continue
        value=data['execution'][name]
        if value not in ('fp32','fp16','bf16'):
            raise ValueError('execution.'+name+' must be fp32, fp16 or bf16.')
        if value!='fp32' and not active:
            raise ValueError('execution.'+name+' requires its corresponding active model backend.')
        if value!='fp32' and data['models']['device']=='cpu':
            raise ValueError('execution.'+name+' requires CUDA; use fp32 with CPU.')
    if type(data['execution']['pmpose_fused_flip']) is not bool:
        raise ValueError('execution.pmpose_fused_flip must be boolean.')
    if data['execution']['gpu_model_policy'] not in ('phase', 'sequential', 'retain'):
        raise ValueError('execution.gpu_model_policy must be phase, sequential or retain.')
    if type(data['execution']['log_vram']) is not bool:
        raise ValueError('execution.log_vram must be boolean.')
    if type(data['detection']['require_complete_face']) is not bool:
        raise ValueError('detection.require_complete_face must be boolean.')
    if data['recognition']['metric'] != 'cosine':
        raise ValueError('Face recognition uses cosine similarity (higher means more similar).')
    if data['clustering']['cohesion_threshold'] > data['recognition']['match_threshold']:
        raise ValueError('clustering.cohesion_threshold must not exceed recognition.match_threshold.')
    _number(data['clustering']['same_scene_match_bonus'], 'clustering.same_scene_match_bonus', 0, .1)
    if data['execution']['rebuild_cohort_backend'] not in ('threads','processes'):
        raise ValueError('execution.rebuild_cohort_backend must be threads or processes.')
    integers = {
        'detection': {'min_face_pixels': (8, 4096), 'max_faces_per_frame': (MAX_FACES.low, MAX_FACES.high)},
        'recognition': {'min_identity_support': (1, 1000), 'min_merge_support': (1, 1000)},
        'clustering': {'same_scene_min_support': (1, 1000), 'auxiliary_min_support': (1, 1000),
                       'view_min_support': (2, 1000), 'view_attach_min_support': (1, 1000),
                       'max_view_prototypes_per_person': (1, 8), 'max_view_witnesses': (8,128),
                       'max_samples_per_person': (2, 128), 'max_people_per_lookup': (1, 100000)},
        'portraits': {'min_face_pixels': (0, 4096), 'max_candidates': (1, 64), 'jpeg_quality': (1, 100)},
        'execution': {'profile_cuda_every': (0,10000), 'sam_frame_batch_size': (1,16), 'sam_prompt_batch_size': (1,64), 'rebuild_workers': (0,256), 'rebuild_native_threads': (1,16),
                      'sequential_scene_batch_size': (1,16), 'scan_cpu_workers': (1,32), 'detector_batch_size': (1,16), 'recognizer_batch_size': (1,32), 'kim_batch_size': (1,16),
                      'prefetch_scene_depth': (1,16),
                      'rebuild_checkpoint_scenes': (0,1000000), 'portrait_cpu_threads': (0,16), 'portrait_faceocc_batch_size': (1,8), 'max_cues': (0, 10000), 'checkpoint_cues': (1, 1000), 'prefetch_frames': (0, 128)},
    }
    from .config_units import BYTE_LIMITS
    from .config_layout import get
    for path, (low, high) in BYTE_LIMITS.items():
        _number(get(data, path), path, low, float('inf') if high is None else high, integer=True)
    for section, fields in integers.items():
        for key, bounds in fields.items():
            _number(data[section][key], f'{section}.{key}', *bounds, integer=True)
    for section in ('detection', 'portraits'):
        FACE_SHARPNESS.validate(data[section]['min_sharpness'], f'{section}.min_sharpness')
    for section in ('execution', 'portraits'):
        _number(data[section]['timeout_seconds'], f'{section}.timeout_seconds', 1, 600)
    if type(data['execution']['prefetch_portraits']) is not bool:
        raise ValueError('execution.prefetch_portraits must be boolean.')
    if type(data['execution']['rebuild_prefetch_scenes']) is not bool:
        raise ValueError('execution.rebuild_prefetch_scenes must be boolean.')
    if type(data['execution']['rf_detector_prepass']) is not bool:
        raise ValueError('execution.rf_detector_prepass must be boolean.')
    if type(data['execution']['prefetch_scenes']) is not bool:
        raise ValueError('execution.prefetch_scenes must be boolean.')
    portrait = data['portraits']
    if portrait['kind'] not in ('auto', 'face', 'person'):
        raise ValueError('portraits.kind must be auto, face or person.')
    from .portrait_precedence import AUTO_PRECEDENCE
    precedence = portrait['auto_precedence']
    if (not isinstance(precedence, list) or len(precedence) != len(AUTO_PRECEDENCE)
            or any(not isinstance(value, str) for value in precedence)
            or set(precedence) != set(AUTO_PRECEDENCE)):
        raise ValueError('portraits.auto_precedence must list face+pose, face and pose exactly once, in priority order.')
    if type(portrait['enabled']) is not bool:
        raise ValueError('portraits.enabled must be boolean.')
    if type(portrait['anchor_only']) is not bool:
        raise ValueError('portraits.anchor_only must be boolean.')
    if portrait['source'] not in ('video', 'vtt'):
        raise ValueError('portraits.source must be video or vtt.')
    if portrait['aspect_ratio'] is not None:
        _number(portrait['aspect_ratio'], 'portraits.aspect_ratio', .1, 10)
    for key in ('min_exposure', 'max_exposure'):
        _number(portrait[key], f'portraits.{key}', 0, 255)
    if portrait['min_exposure'] >= portrait['max_exposure']:
        raise ValueError('Portrait exposure range is empty.')
    offsets = portrait['time_offsets']
    if not isinstance(offsets, list) or not 1 <= len(offsets) <= 9:
        raise ValueError('portraits.time_offsets requires 1..9 offsets in seconds.')
    for offset in offsets:
        _number(offset, 'portraits.time_offsets', -5, 5)
    for key, value in portrait['weights'].items():
        _number(value, f'portraits.weights.{key}', 0, 100)
    for section, key in (('models', 'directory'), ('storage', 'database'), ('portraits', 'ffmpeg')):
        value = data[section][key]
        if not isinstance(value, str) or not value.strip() or '\x00' in value:
            raise ValueError(f'{section}.{key} must be a nonempty path.')
    if data['names']['file'] is not None and (not isinstance(data['names']['file'], str)
                                             or not data['names']['file'].strip()):
        raise ValueError('names.file must be a path or null.')
    if not detection_preview:
        # Detection previews draw candidates before collection, anchor and portrait admission.
        from .sharpness_policy import validate as validate_sharpness
        validate_sharpness(data)


def _resolve_pose_pass(pose):
    if pose['refinement']['pose_second_pass'] is None:
        from .mask_usage import applications
        pose['refinement']['pose_second_pass'] = applications(
            pose['refinement'], generic=pose['backend'] != 'pmpose')['pose_refinement']
    legacy_second = pose['refinement'].pop('generic_second_pass', False)
    if type(legacy_second) is not bool:
        raise ValueError('pose.refinement.generic_second_pass must be boolean.')


def policy_changes(data):
    """Report changed policy paths without serializing local paths or device choices."""
    # Callers can supply either defaults() or a loaded and frozen document.
    # Resolve inherited pose settings on private copies for both forms.
    baseline = defaults()
    _resolve_pose_pass(baseline['sapiensid']['pose'])
    current = {name:plain(data[name]) for name in ('detection','recognition','clustering','portraits','sapiensid')}
    _resolve_pose_pass(current['sapiensid']['pose'])
    def differences(current, default, prefix):
        for key in sorted(current):
            path = prefix + '.' + key
            if key.endswith('_directory') or key in ('path','directory','device','batch_size') or key.endswith('_batch_size'):
                continue
            if path == 'sapiensid.execution':
                continue
            actual, expected = current[key], default.get(key)
            if isinstance(actual, dict) and isinstance(expected, dict):
                yield from differences(actual,expected,path)
            elif actual != expected:
                yield path
        for key in sorted(default.keys()-current.keys()):
            yield prefix + '.' + key
    return [p for section, values in current.items()
            for p in differences(values,baseline[section],section)]


@dataclass(frozen=True)
class FaceConfig:
    data: object
    source: bytes
    source_path: Path | None
    database: Path
    model_dir: Path
    names_path: Path | None
    document_version: int = 1
    overrides: tuple = ()
    solver_sharpness_floors: tuple = ()

    def reload(self):
        """Reload the selected YAML while preserving explicit CLI overrides."""
        return load(self.source_path, **dict(self.overrides)) if self.source_path is not None else self

    def snapshot(self):
        baseline = defaults()
        changes = policy_changes(self.data)
        custom = bool(changes)
        execution_changed = plain(self.data['execution']) != baseline['execution'] or (
            self.data['models']['device'] != baseline['models']['device'] or
            plain(self.data['sapiensid']['execution']) != baseline['sapiensid']['execution'] or
            any(value != baseline['sapiensid']['pose'].get(key)
                for key,value in self.data['sapiensid']['pose'].items()
                if key == 'batch_size' or key.endswith('_batch_size')))
        return {'version': 1, 'document_version': self.document_version, 'source_sha256': hashlib.sha256(self.source).hexdigest(),
                'source': self.source.decode('utf-8-sig'), 'effective': plain(self.data),
                'paths': {'database': str(self.database), 'models': str(self.model_dir),
                          'names': str(self.names_path) if self.names_path else None},
                'execution_origin': 'custom' if execution_changed else 'bundled-default',
                'changed_policy_paths': changes,
                'policy_origin': 'custom' if custom else 'bundled-default',
                'default_policy': ('custom-operator-policy-not-domain-calibrated' if custom
                                   else 'conservative-v1-not-domain-calibrated')}

    def identity(self, *sections):
        return digest({name: self.data[name] for name in sections})


def effective_data(supplied, *, device=None, detection_preview=False):
    version = supplied.get('version', 1)
    if type(version) is not int or version not in (1, 2):
        raise ValueError('facial_recognition.yml version must be 1 or 2.')
    data = defaults()
    if version == 2:
        from .config_layout import apply_v2
        apply_v2(data, supplied)
    else:
        # Keep older local YAML configurations valid without silently weakening
        # their existing identity/merge policies.
        old = supplied.get('recognition', {})
        if isinstance(old, dict) and 'min_support' in old:
            if 'min_identity_support' in old or 'min_merge_support' in old:
                raise ValueError('recognition.min_support cannot be combined with split support settings.')
            supplied = dict(supplied)
            supplied['recognition'] = dict(old)
            support = supplied['recognition'].pop('min_support')
            supplied['recognition'].update(min_identity_support=support, min_merge_support=support)
        _merge(data, supplied)
    _resolve_pose_pass(data['sapiensid']['pose'])
    if device is not None:
        data['models']['device'] = device
    try:
        validate(data, detection_preview=detection_preview)
    except ValueError as error:
        if version == 2:
            from .config_layout import v2_error
            raise ValueError(v2_error(error)) from error
        raise
    return version, data


def _document(path):
    with path.open('rb') as stream:
        raw = stream.read(131073)
    supplied = parse_yaml(raw)
    if not isinstance(supplied, dict) or 'version' not in supplied:
        raise ValueError(f'{path.name} requires a versioned mapping.')
    return raw, supplied


def _execution_profile(path):
    _, document = _document(path)
    if set(document) != {'version','execution'} or document['version'] != 2 or not isinstance(document['execution'],dict):
        raise ValueError(f'{path.name} must contain only version 2 and an execution mapping.')
    return document['execution']


def _overlay(base, overrides):
    for key,value in overrides.items():
        if isinstance(value,dict) and isinstance(base.get(key),dict):
            _overlay(base[key],value)
        else:
            base[key] = value


def load(path=None, *, database=None, device=None, root=None, detection_preview=False, solver_profile=False):
    root = Path.cwd() if root is None else Path(root)
    selected = Path(path).expanduser().resolve() if path is not None else root / 'facial_recognition.yml'
    if path is not None or selected.is_file():
        raw, supplied = _document(selected)
        base = selected.parent
        solver_file = base / 'facial_recognition_solver.yml'
        if selected.name == solver_file.name and supplied['version'] == 2 and set(supplied) == {'version','execution'}:
            policy_path = base / 'facial_recognition.yml'
            if not policy_path.is_file():
                raise ValueError(f'{solver_file.name} requires its sibling facial_recognition.yml.')
            overrides = _execution_profile(solver_file)
            solver_profile = True
            raw, supplied = _document(policy_path)
            if 'execution_file' not in supplied:
                if supplied['version'] != 2:
                    raise ValueError('An execution-only solver profile requires a v2 recognition policy.')
                import yaml
                _overlay(supplied.setdefault('execution',{}),overrides)
                raw = yaml.safe_dump(supplied,sort_keys=False).encode()
        if 'execution_file' in supplied:
            import yaml
            filename = supplied.pop('execution_file')
            if not isinstance(filename,str) or not filename or 'execution' in supplied or supplied['version'] != 2:
                raise ValueError('execution_file requires a v2 policy with a separate execution profile.')
            shared = _execution_profile(base / filename)
            if solver_profile:
                _overlay(shared, _execution_profile(solver_file))
            supplied['execution'] = shared
            raw = yaml.safe_dump(supplied,sort_keys=False).encode()
    else:
        raw, supplied, base, selected = b'', {}, root.resolve(), None
    version, data = effective_data(supplied, device=device, detection_preview=detection_preview)
    def resolve(value):
        p = Path(value).expanduser()
        return (base / p).resolve() if not p.is_absolute() else p.resolve()
    return FaceConfig(_freeze(data), raw, selected,
                      Path(database).expanduser().resolve() if database is not None else resolve(data['storage']['database']),
                      resolve(data['models']['directory']),
                      resolve(data['names']['file']) if data['names']['file'] else None, version,
                      tuple((key, value) for key, value in (
                          ('database', Path(database).expanduser().resolve() if database is not None else None),
                          ('device', device), ('solver_profile', solver_profile or None), ('detection_preview', detection_preview or None)) if value is not None))
