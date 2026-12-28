"""Resolve a provisional face's cue competitor using two disjoint mutual matches."""
import math

from .clustering import vector
from .independent_evidence import unit
from .pose_policy import anchor_sql
from .run_cache import metadata


def _separate(a, b):
    boxes = []
    for row in (a, b):
        raw = metadata(row['geometry'])
        if (not isinstance(raw, (tuple, list)) or len(raw) != 15 or
                not all(type(v) in (float, int) and math.isfinite(v) for v in raw)):
            return False
        x, y, w, h = raw[:4]
        if w <= 0 or h <= 0:
            return False
        boxes.append((x, y, x + w, y + h))
    (x, y, u, v), (l, t, r, d) = boxes
    return u <= l or v <= t or r <= x or d <= y


def resolve(db, row, group, config):
    """Explain one veto. Do not assign the other pair or import its votes."""
    if group.known or len(group.samples) != 1 or len(group.sample_ids) != 1:
        return
    settings, grouping = config.data['recognition'], config.data['clustering']
    if not grouping.get('strict_appearance_matching'):
        return
    anchor = anchor_sql('o', grouping)
    seed = db.execute('SELECT cue FROM observations WHERE id=? AND scan=? AND rejected IS NULL',
                      (group.sample_ids[0], row['scan'])).fetchone()
    if seed is None or seed[0] == row['cue']:
        return
    floor = max(.70, settings['match_threshold'] + 2 * settings['ambiguity_margin'],
                grouping['cohesion_threshold'])
    if float(vector(row) @ group.samples[0]) < floor:
        return
    frames = []
    for cue, key in ((row['cue'], row['id']), (seed[0], group.sample_ids[0])):
        faces = db.execute('SELECT o.id,o.scan,o.seconds,o.quality,o.geometry,o.dimensions,o.embedding,'
                           + anchor + ' AS eligible FROM observations o WHERE scan=? AND cue=? '
                           'AND rejected IS NULL ORDER BY id LIMIT 33', (row['scan'], cue)).fetchall()
        if not 2 <= len(faces) <= 32:
            return
        ordered = sorted(faces, key=lambda x: x['id'] != key)
        if ordered[0]['id'] != key or not ordered[0]['eligible']:
            return
        frames.append(ordered)
    left, right = frames
    import numpy as np
    # Compare every viable face, including auxiliary vetoes. No position
    # correspondence or interpolated motion across VTT cues is assumed.
    a, b = [np.stack([vector(x) for x in frame]) for frame in frames]
    scores = a @ b.T
    cutoff = max(settings['match_threshold'], grouping['cohesion_threshold'])
    peers = np.flatnonzero(scores[1:, 0] >= cutoff) + 1
    if len(peers) != 1:
        return
    i = int(peers[0])
    j = int(scores[i, :].argmax())
    if not j or not left[i]['eligible'] or not right[j]['eligible']:
        return
    if not _separate(left[0], left[i]) or not _separate(right[0], right[j]):
        return
    four = (left[0], right[0], left[i], right[j])
    if len({unit(x) for x in four}) != 4 or left[0]['seconds'] == right[0]['seconds']:
        return
    for key in ('evidence_pixel_sha256', 'evidence_crop_sha256'):
        digests = [metadata(x['quality']).get(key) for x in four]
        if not all(isinstance(d, str) and len(d) == 64 for d in digests) or len(set(digests)) != 4:
            return
    margin = max(.15, 2 * settings['ambiguity_margin'])
    gaps = []
    for x, y in ((0, 0), (i, j)):
        score = float(scores[x, y])
        rival = max(float(np.delete(scores[x], y).max()), float(np.delete(scores[:, y], x).max()))
        if score < floor or score - rival < margin:
            return
        gaps.append(score - rival)
    # A third cross-claim or two nearly identical simultaneous faces
    # preclude a unique explanation (including mirrors and duplicate boxes).
    if (any(k != j and s >= cutoff for k, s in enumerate(scores[0]) if k)
            or max(float(a[0] @ a[i]), float(b[0] @ b[j]), float(scores[i, 0]),
                   float(scores[0, j])) >= floor - margin):
        return
    # Two distinct cue numbers may point at one original sprite tile.
    # A recrop cannot prove that the same competing pair occurred twice.
    from .frame_controls import source_frames
    tiles = source_frames(db, {'id': row['scan']}, content_only=True)
    if row['cue'] in tiles and tiles[row['cue']] == tiles.get(seed[0]):
        return
    return dict(peer_observation=left[i]['id'], peer_reference=right[j]['id'],
                peer_score=float(scores[i, j]), peer_margin=min(gaps), peer_threshold=floor)
