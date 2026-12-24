"""Cross-frame CPU lookahead independent of detector and segmentation GPU limits."""


def frames(config, minimum):
    if config is None:
        return minimum
    pose = config.data['sapiensid']['pose']
    if pose.get('backend') != 'pmpose':
        return minimum
    settings = pose.get('refinement', {})
    if settings.get('enabled') and settings.get('bidirectional_prompts'):
        return minimum
    # Sparse cues often contribute only one usable crop. Gather at most one
    # such crop batch, subject to the existing scan and refinement byte caps.
    return max(minimum, min(16, pose.get('pmpose_batch_size', minimum)))
