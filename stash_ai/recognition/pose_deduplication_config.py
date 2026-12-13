"""Opt-in, orientation-independent top-down pose duplicate suppression policy."""
from .pose_crop_policy import TOP_DOWN


def defaults():
    return dict(box_context_retry=False, box_context_retention=.25, partial_pose_recovery=False,
                partial_min_overlap=.1, partial_point_distance=.035, partial_min_shared_points=3, enabled=False, max_contact_attempts=4, contact_crop_variants=False, contact_min_iou=.70, contact_max_iou=.94, min_keypoint_score=.5, min_presence=.5, min_visibility=.5,
                min_shared_points=4, max_point_distance=.05, min_match_fraction=.8)


def validate(pose):
    from .parameter_domains import DEDUPLICATION
    settings = pose['deduplication']
    prefix = 'sapiensid.pose.deduplication.'
    if type(settings['enabled']) is not bool:
        raise ValueError(prefix + 'enabled must be boolean.')
    if settings['enabled'] and pose['backend'] not in TOP_DOWN:
        raise ValueError(prefix + 'enabled requires a top-down COCO17 pose backend.')
    for key in ('box_context_retry', 'partial_pose_recovery'):
        if type(settings[key]) is not bool:
            raise ValueError(prefix + key + ' must be boolean.')
        if settings[key] and not settings['enabled']:
            raise ValueError(prefix + key + ' requires deduplication.enabled.')
    for key, domain in DEDUPLICATION.items():
        domain.validate(settings[key], prefix + key)
    if settings['contact_min_iou']>=settings['contact_max_iou']:
        raise ValueError(prefix+'contact_min_iou must be below contact_max_iou.')
    if type(settings['contact_crop_variants']) is not bool:
        raise ValueError(prefix+'contact_crop_variants must be boolean.')


def contract(settings):
    values = dict(settings)
    if not values.get('box_context_retry') and not values.get('partial_pose_recovery'):
        for key in ('box_context_retry', 'box_context_retention', 'partial_pose_recovery',
                    'partial_min_overlap', 'partial_point_distance', 'partial_min_shared_points'):
            values.pop(key, None)
    version = ('coco17-core-deduplication-v3' if values.get('partial_pose_recovery')
               and values.get('partial_min_shared_points') == 3 else 'coco17-core-deduplication-v2')
    return dict(version=version, **values)
