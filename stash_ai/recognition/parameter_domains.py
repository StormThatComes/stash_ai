"""Numeric domains shared by the recognition YAML and the detection editor."""
from dataclasses import dataclass
from math import inf, isfinite


@dataclass(frozen=True)
class NumericDomain:
    low: float
    high: float
    number_type: type = float
    slider_max: float | None = None

    def validate(self, value, name):
        from .config import _number
        _number(value, name, self.low, self.high, integer=self.number_type is int)

    @property
    def slider(self):
        high = self.high if self.slider_max is None else self.slider_max
        return (self.low, high) if isfinite(high) else None


PROBABILITY = NumericDomain(0, 1)
BATCH = NumericDomain(1, 16, int)
EDGE_WIDTH = NumericDomain(0, 16)
SHARPNESS = NumericDomain(0, 100)
FACE_SHARPNESS = NumericDomain(0, 100000, slider_max=100)
BODY_SHARPNESS = NumericDomain(0, 1000000, slider_max=100)
POINTS = dict.fromkeys(('min_keypoint_score', 'min_presence', 'min_visibility'), PROBABILITY)
MASK = {
    'rf_detector_retry_score': PROBABILITY,
    'rf_detection_box_padding': PROBABILITY,
    **POINTS,
    **dict.fromkeys(('rf_match_margin', 'rf_min_coverage', 'rf_pixel_margin', 'rf_background',
                     'rf_rival', 'rf_roi_padding', 'rf_min_score', 'rf_sam_score'), PROBABILITY),
    'rf_contact_reserve_jobs': NumericDomain(0, 1024, int),
    'rf_min_joints': NumericDomain(1, 17, int),
    'rf_max_instances': NumericDomain(2, 64, int),
    'rf_negative_min_mask_score': PROBABILITY,
    'rf_negative_max_removed_fraction': PROBABILITY,
    **dict.fromkeys(('overlap_threshold', 'min_mask_score', 'min_recovery_mask_score',
                     'min_prompt_coverage', 'max_foreign_coverage', 'min_island_fraction',
                     'max_island_gap_fraction', 'max_bridge_lobe_fraction', 'min_limb_path_coverage'), PROBABILITY),
    'max_mask_combinations': NumericDomain(1, 4096, int),
    'max_retry_jobs_per_cue': NumericDomain(1, 1024, int),
    'max_retry_jobs_per_scene': NumericDomain(1, 1000000, int),
    'max_limb_length_ratio': NumericDomain(1, 10),
    'limb_drift_fraction': PROBABILITY,
    'max_decoder_attempts': NumericDomain(1, 8, int),
    'limb_peer_distance_fraction': NumericDomain(.001, .2),
    'limb_peer_min_pixels': NumericDomain(0, 32),
    'limb_contact_reach_ratio': NumericDomain(1, 10),
    'min_island_pixels': NumericDomain(0, 1000000, int),
    'min_limb_foreign_distance_pixels': NumericDomain(0, 1000000),
    'min_foreign_island_points': NumericDomain(1, 1000, int),
    'bridge_radius_pixels': NumericDomain(0, 8, int),
    'min_prompt_points': NumericDomain(1, 8, int),
    'max_prompt_points': NumericDomain(1, 8, int),
    'max_negative_prompt_points_per_neighbor': NumericDomain(0, 8, int),
    'max_box_area_ratio': NumericDomain(1, 10),
    'max_side_expansion': NumericDomain(0, 2),
}
DEDUPLICATION = {
    **POINTS,
    **dict.fromkeys(('box_context_retention', 'partial_min_overlap', 'contact_min_iou', 'contact_max_iou'), PROBABILITY),
    'partial_point_distance': NumericDomain(.001, .1),
    'partial_min_shared_points': NumericDomain(3, 4, int),
    'max_contact_attempts': NumericDomain(0, 16, int),
    'min_shared_points': NumericDomain(4, 9, int),
    'max_point_distance': NumericDomain(.001, .1),
    'min_match_fraction': NumericDomain(.5, 1),
}

MAX_FACES = NumericDomain(1, 1000, int)
MAX_PEOPLE = NumericDomain(1, inf, int)
DETECTION_FIELDS = {
    'face.detector.score_threshold': PROBABILITY,
    'face.detector.nms_threshold': PROBABILITY,
    'face.detector.candidate_score_threshold': PROBABILITY,
    'face.detector.alignment_retry_error': PROBABILITY,
    'face.detector.max_faces_per_frame': MAX_FACES,
    'pose.detector.score_threshold': PROBABILITY,
    'pose.detector.nms_threshold': PROBABILITY,
    'pose.detector.max_people_per_frame': MAX_PEOPLE,
    'pose.detector.frame_batch_size': BATCH,
    'pose.estimator.keypoint_score_threshold': PROBABILITY,
    'pose.estimator.cigpose_l.batch_size': BATCH,
    'pose.estimator.vitpose_plus_large.batch_size': BATCH,
    'pose.estimator.sapiens.batch_size': BATCH,
    'pose.estimator.pmpose.batch_size': BATCH,
    'pose.estimator.pmpose.presence_threshold': PROBABILITY,
    'pose.estimator.pmpose.visibility_threshold': PROBABILITY,
    'face.quality.min_sharpness': FACE_SHARPNESS,
    'face.quality.min_texture_sharpness': SHARPNESS,
    **{f'{group}.{field}': PROBABILITY for group in ('face.quality', 'body.collection')
       for field in ('max_kim_blur', 'max_kim_motion', 'max_kim_defocus')},
    'body.collection.max_head_landmark_error': PROBABILITY,
    'body.collection.min_sharpness': BODY_SHARPNESS,
    'body.collection.max_edge_width_px': EDGE_WIDTH,
    **{f'{group}.{field}': SHARPNESS for group in ('face.quality', 'body.collection')
       for field in ('min_focus_sharpness', 'min_motion_sharpness', 'min_directional_sharpness', 'min_regional_sharpness')},
    **{f'pose.point_quality.{name}': domain for name, domain in POINTS.items()},
    **{'pose.mask.' + name.replace('rf_negative_', 'rf_negative_mask.', 1): domain
       for name, domain in MASK.items()},
    **{f'pose.deduplication.{name}': domain for name, domain in DEDUPLICATION.items()},
}
