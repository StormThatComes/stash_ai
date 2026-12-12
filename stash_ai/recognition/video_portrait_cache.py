"""Reuse historical frame evidence/JPEGs when quality preferences change."""
import json

from .config import DEFAULT_FACEOCC_LOGIT_THRESHOLD, DEFAULT_MIN_FACE_SOURCE_FRACTION, plain
from .database import encoded
from .diagnostics import metadata as safe_metadata


def reuse(database, config, scope, target, observation, scene, seconds, namespace, identifier, policy_sha, selection):
    policy, db = config.data['portraits'], database.connection
    candidates = db.execute('''SELECT * FROM portraits WHERE scope=? AND person=? AND scene=? AND image IS NOT NULL
      AND CASE WHEN json_valid(metadata) THEN json_extract(metadata,'$.source_type')='video' AND json_extract(metadata,'$.namespace')=?
      AND json_extract(metadata,'$.scan')=? AND json_extract(metadata,'$.observation')=?
      AND json_extract(metadata,'$.requested_seconds')=?
      AND json_extract(metadata,'$.policy.margin') IS ?
      AND json_extract(metadata,'$.policy.aspect_ratio') IS ?
      AND json_extract(metadata,'$.policy.jpeg_quality') IS ? ELSE 0 END ORDER BY rowid DESC LIMIT 8''',
      (scope, target['person'], scene, namespace, observation['scan'], observation['id'], seconds,
       policy['margin'], policy['aspect_ratio'], policy['jpeg_quality']))
    for old in candidates:
        try:
            result = _reuse_candidate(old, db, policy, config, target, policy_sha, selection, identifier, scope, scene)
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
        if result is not None:
            return result
    return None


def _reuse_candidate(old, db, policy, config, target, policy_sha, selection, identifier, scope, scene):
    metadata = safe_metadata(json.loads(old['metadata']))
    if metadata.get('faceocc_logit_threshold', DEFAULT_FACEOCC_LOGIT_THRESHOLD) != config.data['detection']['faceocc_logit_threshold']:
        return None
    previous_floor = metadata.get('min_face_source_fraction', DEFAULT_MIN_FACE_SOURCE_FRACTION)
    if previous_floor != config.data['detection']['min_face_source_fraction']:
        return None
    previous_policy = dict(metadata.get('policy', {}))
    current_policy = plain(policy)
    weight = policy['weights'].get('face_isolation', 0)
    if weight and 'face_isolation' not in metadata.get('quality', {}):
        return None  # The old JPEG has no record of the other detections in its frame.
    if (previous_policy.get('weights', {}).get('face_isolation', 0) != weight
            and metadata.get('eligible_frame_faces', 1) > 1):
        return None  # Changing this weight can select a different face in the same frame.
    for field in ('weights', 'min_face_pixels', 'min_sharpness', 'max_pose_deviation',
                  'min_exposure', 'max_exposure', 'max_clipped_fraction', 'min_visible_face_fraction','anchor_only',
                  'auto_precedence'):
        previous_policy.pop(field, None)
        current_policy.pop(field, None)
    if previous_policy != current_policy:
        return None
    if 'identity_embedding' not in metadata:
        return None
    metadata.update(policy_sha=policy_sha, policy=plain(policy), shortlist=selection,
                    performer=target['performer'], reused_from=old['id'],selection_category='face')
    from .portrait_availability import fit_cached_bytes
    try:
        data, sha = fit_cached_bytes(old['image'], old['digest'], config, metadata)
    except (OSError, ValueError):
        return None
    # Current identity eligibility and soft scores are checked before reuse
    # can authorize publication. The historical record itself is never relabeled.
    with db:
        db.execute('INSERT INTO portraits VALUES (?,?,?,?,?,?,?,?)',
                   (identifier, scope, target['person'], scene, encoded(metadata), data, sha, 'candidate'))
    return db.execute('SELECT * FROM portraits WHERE id=?', (identifier,)).fetchone()
