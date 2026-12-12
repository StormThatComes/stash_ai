"""Replay scene qualification from sparse frame evidence and exact aggregates."""
from stash_ai.runtime.reasons import EvidenceError, Reason, PendingPublication

from stash_ai.storage.thresholds import effective


def scene_threshold(segment):
    return effective(segment)


def validate_scene(app, segment, threshold, *, has_frames=None):
    from stash_ai.evidence.thresholds import _score
    meta = segment['meta']
    from stash_ai.evidence.formats import validate_current
    validate_current(segment if has_frames is None else {**segment, 'has_frames': has_frames})
    needed = threshold * app.TEMPORAL_POLICY.scene_support_ratio
    floor = meta['scene_score_floor']
    has_frames = 'frames' in segment if has_frames is None else has_frames
    if segment['mode'] != 'scene' or not has_frames:
        raise EvidenceError(Reason.MISSING_SCENE_FRAMES, 'scene frame evidence is missing; run inference once to populate the cache.')
    if not _score(floor) or floor > needed:
        raise EvidenceError(Reason.SCENE_FLOOR, f'scene cache floor {floor!r} exceeds required {needed:g}; run inference.')


def project(app, segment):
    """A transient view; original scores, statistics and provenance stay immutable."""
    from stash_ai.domain import Cue
    from stash_ai.evidence.identity import marker_segment_signature
    from stash_ai.storage.segments import StoredSegment
    from stash_ai.evidence.temporal.statistics import SceneAccumulator
    if getattr(segment, '_scene_projected', False):
        return segment
    signature = marker_segment_signature(segment)
    meta = segment['meta']
    from stash_ai.evidence.formats import validate_current
    validate_current(segment)
    threshold = scene_threshold(segment)
    support_changed = meta['scene_support_floor'] != threshold * app.TEMPORAL_POLICY.scene_support_ratio
    if threshold == meta['scene_threshold'] and not support_changed:
        return segment
    validate_scene(app, segment, threshold)
    items = segment['items']
    meta = {**meta, 'scene_threshold': threshold}
    labels = [item['tag'] for item in items]
    indexes = {tag: i for i, tag in enumerate(labels)}
    accumulator = SceneAccumulator(threshold, app.TEMPORAL_POLICY)
    for row in segment['frames']:
        accumulator.add_sparse(((indexes[tag], score) for tag, score in row['tags']),
                               Cue(row['start'], row['end'], '', (0, 0, 1, 1)))
    statistics = accumulator.statistics(labels)
    items = [{**item, 'statistics': statistics.get(item['tag'])} for item in items]
    meta['scene_support_floor'] = threshold * app.TEMPORAL_POLICY.scene_support_ratio
    result = StoredSegment({**segment, 'meta': meta, 'items': items})
    result._evidence_digest, result._scene_projected = signature, True
    return result


def _label_view(app, source, segment):
    limits = app.TEMPORAL_POLICY.limits(source, 'scene')
    if not limits:
        return project(app, segment)
    # Independent statistics per overridden label. Keep the aggregate score
    # and the immutable evidence signature of the original segment.
    from stash_ai.storage.thresholds import overlay
    from stash_ai.storage.segments import StoredSegment
    from stash_ai.evidence.identity import marker_segment_signature
    baseline = project(app, segment)
    items = {item['tag']: item for item in baseline['items']}
    for threshold in sorted(set(limits.values())):
        validate_scene(app, segment, threshold)
        changed = project(app, overlay(dict(segment), 'scene', threshold))
        for item in changed['items']:
            if limits.get(item['tag']) == threshold:
                items[item['tag']] = item
    result = StoredSegment({**baseline, 'items': list(items.values())})
    result._evidence_digest = marker_segment_signature(segment)
    result._scene_projected = True
    return result


def views(app, records):
    from stash_ai.evidence.identity import marker_segment_signature
    return app, {source: _label_view(app, source, record) for source, record in records.items()}


def as_frames(segment):
    from stash_ai.evidence.identity import marker_segment_signature
    from stash_ai.storage.segments import StoredSegment
    if segment['mode'] != 'scene':
        return segment
    value = StoredSegment(mode='frames', items=segment['frames'], meta={**segment['meta'],
                          'marker_score_floor': segment['meta']['scene_score_floor']})
    value._evidence_digest = marker_segment_signature(segment)
    return value


def frame_records(scenes):
    """Scene qualification and occurrences use their own complete observations."""
    return {source: as_frames(record) for source, record in scenes.items()}
