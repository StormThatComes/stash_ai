"""Reconstruct cue diagrams from retained measurements, never from source pixels."""
from collections import Counter, defaultdict
from heapq import merge
from itertools import groupby
import json
import math
from operator import itemgetter
import zlib

from .fragmentation_records import code, obs, person
from .inspection_runtime import check_cancelled
from .reference_roles import latest_candidate_rowid
from .retained_body_masks import mask_pixels


def _number(value):
    return type(value) in (float, int) and -1e9 <= value <= 1e9


def _list(value):
    return value if isinstance(value, list) else []


def _point(pair):
    if len(_list(pair)) == 2 and all(_number(v) and v >= 0 for v in pair):
        return pair


def _box(values):
    if (len(_list(values)) == 4 and all(map(_number, values))
            and values[0] < values[2] and values[1] < values[3]):
        return values


def _size(rect):
    # VTT sprites specify x,y,width,height. Only the tile dimensions may leave the DB.
    if len(_list(rect)) == 4 and all(type(v) is int and 0 < v <= 65536 for v in rect[2:]):
        return rect[2:]


def _face(values):
    values = _list(values)
    result = {}
    if len(values) >= 4 and all(map(_number, values[:4])):
        x, y, w, h = values[:4]
        result['box'] = _box([x, y, x+w, y+h])
    if len(values) >= 14:
        result['landmarks'] = [_point(values[i:i+2]) for i in range(4, 14, 2)]
    if len(values) == 15 and _number(values[14]):
        result['score'] = values[14]
    return result


def _mask(payload, box, refinement, replay):
    """Emit new alternating background/foreground counts, with no opaque payloads."""
    if refinement.get('mask_conflict') or refinement.get('mask_valid') is False:
        return dict(status='invalid_or_contested')
    if payload is None:
        return dict(status='measurement_mismatch' if replay == 'measurement_mismatch' else 'not_retained')
    if (not box or not all(type(v) is int and 0 <= v <= 65536 for v in box)
            or refinement.get('bounds', box) != box):
        return dict(status='invalid_crop')
    import numpy as np
    width, height = box[2]-box[0], box[3]-box[1]
    try:
        bits = mask_pixels(payload, width, height).ravel()
    except (ValueError, TypeError, OverflowError, zlib.error):
        return dict(status='unreadable')
    area = int(np.count_nonzero(bits))
    if not area:
        return dict(status='empty')
    # A rejected expansion can retain just the detector crop of a larger mask.
    # Report the actual silhouette area separately from the original measurement.
    changes = bits[1:] != bits[:-1]
    if np.count_nonzero(changes) > 1_000_000:
        return dict(status='too_many_runs')
    runs = np.diff(np.flatnonzero(changes)+1, prepend=0, append=bits.size).tolist()
    if bits[0]:
        runs.insert(0, 0)
    return dict(status='replayed' if replay == 'verified' else 'recorded', pixels=area, runs=runs)


def _body(data, payload=None, replay=None):
    ref = data.get('pose_refinement')
    ref = ref if isinstance(ref, dict) else {}
    box = _box(data.get('bounds'))
    result = dict(box=box, mask=_mask(payload, box, ref, replay))
    if detector := _box(ref.get('detector_bounds')):
        result['detector_box'] = detector
    if _number(data.get('score')):
        result['score'] = data['score']
    for name in ('mask_score', 'mask_pixels'):
        if _number(ref.get(name)):
            result[name] = ref[name]
    if reason := code(ref.get('reason')):
        result['refinement_reason'] = reason
    if data.get('keypoint_score_kind') in ('confidence', 'simcc_confidence', 'expected_oks'):
        result['score_kind'] = data['keypoint_score_kind']
    for name in ('scores', 'visibility', 'presence'):
        values = _list(data.get('keypoint_'+name))
        if len(values) == 17:
            result[name] = [v if _number(v) else None for v in values]
    states = _list(data.get('keypoint_states'))
    if len(states) == 17:
        known = ('measured', 'masked', 'recovered', 'conflicted', 'occluded', 'unavailable')
        result['states'] = [v if v in known else None for v in states]
    for name, points in [('keypoints', data.get('keypoints')), ('first_pass', ref.get('first_pass_pixels'))]:
        if len(_list(points)) == 17:
            result[name] = list(map(_point, points))
    for name in ('prompt_points', 'negative_points'):
        if points := [p for p in _list(ref.get(name))[:64] if _point(p)]:
            result[name] = points
    trace = ref.get('rf_pose')
    ownership = trace.get('pose_ownership') if isinstance(trace, dict) else None
    if isinstance(ownership, dict):
        withheld = [[k, p] for k, p in zip(_list(ownership.get('withheld'))[:17], _list(ownership.get('pixels')))
                    if type(k) is int and 0 <= k < 17 and _point(p)]
        if withheld:
            result['withheld'] = withheld
    return result


def _rows(records, scan, has_masks, tiles):
    """One ordered stream per evidence kind. No thumbnails, crops, embeddings or source locators."""
    extra, join, bindings = 'NULL', '', []
    if records.associated:
        extra = "CASE WHEN json_type(e.metadata,'$.person')='object' THEN json_extract(e.metadata,'$.person') END"
        join = ' LEFT JOIN person_evidence e ON e.observation=o.id AND e.contract=?'
        bindings.append(records.associated)
    faces = records.db.execute(
        f"SELECT o.cue,o.seconds,o.id,o.geometry,o.rejected,o.rect,m.person,c.status,{extra} AS associated,"
        "json_extract(c.payload,'$.reason') AS reason FROM observations o "
        "LEFT JOIN members m ON m.observation=o.id LEFT JOIN candidates c ON c.rowid="
        + latest_candidate_rowid('o.id') + ' AND c.scan=o.scan' + join +
        ' WHERE o.scan=? ORDER BY o.cue,o.id', (*bindings, scan['id']))
    bodies = ()
    if records.has_body:
        payload = 'q.mask' if has_masks else 'NULL'
        join = 'LEFT JOIN body_quality_masks q ON q.observation=b.id' if has_masks else ''
        bodies = records.db.execute(
            f"SELECT b.cue,b.seconds,b.id,b.geometry,b.rejected,b.face,b.contract,{payload} AS mask,"
            "json_extract(b.quality,'$.quality.collection_failures','$.quality.keypoints',"
            "'$.quality.kim_blur.status') AS checks,"
            "json_extract(b.quality,'$.mask_replay') AS replay,m.status,json_extract(m.proof,'$.reason') AS reason,"
            "CASE WHEN m.status='accepted' THEN m.person END AS person FROM body_observations b "
            f"LEFT JOIN body_members m ON m.observation=b.id {join} WHERE b.scan=? ORDER BY b.cue,b.id",
            (scan['id'],))
    return merge(faces, bodies, tiles, key=itemgetter('cue'))


def _manifest(db, scan):
    raw = db.execute('SELECT manifest FROM scans WHERE id=?', (scan['id'],)).fetchone()[0]
    try:
        value = json.loads(raw or '{}')
    except (ValueError, TypeError):
        return [], []
    if not isinstance(value, dict):
        return [], []
    return _list(value.get('cues')), _list(value.get('source_cues'))


def _diagnosis(rejected, raw):
    """Match Inspect using the recorded gates only. Never copy arbitrary metadata."""
    from .body_diagnostics import classify, RAW
    if rejected not in RAW or not raw:
        return {}
    failures, points, status = json.loads(raw)
    primary, flags = classify(rejected, failures, points, status)
    result = dict(diagnosis=code(primary))
    if flags:
        result['evidence_gaps'] = flags
    if status == 'mask_unavailable':
        result['kim_missing_mask'] = True
    return result


def _frame(cue, seconds, rows, entry, source, contract, memberships, excluded):
    frame = dict(cue=cue, seconds=seconds, faces=[], bodies=[])
    if type(source) is int and 0 <= source <= 2**53-1:
        frame['source_cue'] = source
    size = None
    if len(entry) == 4 and entry[0] == seconds:
        size = _size(entry[3])
        if _number(entry[1]) and entry[1] >= seconds:
            frame['end'] = entry[1]
    associated = {}
    for row in rows:
        check_cancelled()
        oid = obs(row['id'])
        item = dict(id=oid, member=person(row['person']), status=code(row['status']),
                    reason=code(row['reason']), rejection=code(row['rejected']))
        if goal := memberships.get(oid):
            item['group'] = goal['group']
        if oid in excluded:
            item['excluded'] = sorted(excluded[oid])
        data = json.loads(row['geometry'] or 'null')
        if 'rect' in row.keys():
            if size is None:
                try:
                    size = _size(json.loads(row['rect']))
                except (ValueError, TypeError):
                    pass
            frame['faces'].append(dict(item, **_face(data)))
            if row['associated']:
                associated[oid] = row['associated']
        else:
            body = _body(data if isinstance(data, dict) else {}, row['mask'], row['replay'])
            if 'checks' in row.keys():
                item.update(_diagnosis(row['rejected'], row['checks']))
            frame['bodies'].append(dict(item, **body, face=obs(row['face']), historical=row['contract'] != contract))
    # A hybrid-only run can retain a pose with the face and no independent body.
    # A historical pose must not hide a different, current associated pose.
    for body in frame['bodies']:
        if not body['historical']:
            associated.pop(body['face'], None)
    for face, raw in associated.items():
        data = json.loads(raw)
        pose = _body(data)
        if pose['box'] or pose.get('keypoints'):
            frame['bodies'].append(dict(pose, face=face, associated=True))
    if not size:
        # Legacy rows can predate the manifest. Preserve the cue origin and scale.
        edges = [(1, 1)]
        for shape in frame['faces'] + frame['bodies']:
            for name in ('box', 'detector_box'):
                if box := shape.get(name):
                    edges.append(box[2:])
            edges.extend((x+1, y+1) for _, (x, y) in shape.get('withheld', ()))
            for name in ('landmarks', 'keypoints', 'first_pass', 'prompt_points', 'negative_points'):
                edges.extend((x+1, y+1) for x, y in filter(None, shape.get(name, ())))
        size = [math.ceil(max(axis)) for axis in zip(*edges)] if len(edges) > 1 else None
        frame['estimated'] = True
    frame['size'] = size
    return frame


def frames(records, scan, memberships, excluded, has_masks):
    cues, sources = _manifest(records.db, scan)
    # Include processed empty tiles, never the unvisited tail of a partial scan.
    tiles = (dict(cue=i, seconds=None) for i in range(min(scan['cursor'], len(cues))))
    for cue, items in groupby(_rows(records, scan, has_masks, tiles), key=itemgetter('cue')):
        check_cancelled()
        entry = _list(cues[cue]) if 0 <= cue < len(cues) else []
        source = sources[cue] if 0 <= cue < len(sources) else None
        # A stale link at a different timestamp must never join two silhouettes.
        at_time = defaultdict(list)
        for row in items:
            if row['seconds'] is not None:
                at_time[row['seconds']].append(row)
        if not at_time and len(entry) == 4 and _number(entry[0]):
            at_time[entry[0]] = []
        for seconds, samples_at_time in sorted(at_time.items()):
            yield _frame(cue, seconds, samples_at_time, entry, source, records.contract, memberships, excluded)


def write(archive, records, scans, scenes, memberships, excluded):
    from . import fragmentation_vtt_view as view

    has_masks = records.db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='body_quality_masks'").fetchone() is not None
    totals = Counter(cues=0, faces=0, bodies=0, masks=0)
    for scene in scenes:
        check_cancelled()
        if scene.get('superseded_since_run'):
            continue
        scan = scans[scene['scene']]
        name = f"vtt/scene-{scan['scene']}.html"
        counts = Counter(cues=0, faces=0, bodies=0, masks=0)
        with archive.open(name, 'w', force_zip64=True) as page:
            page.write(view.header(scan['scene']))
            for frame in frames(records, scan, memberships, excluded, has_masks):
                if counts['cues']:
                    page.write(b',\n')
                page.write(view.encode(frame))
                counts['cues'] += 1
                counts['faces'] += len(frame['faces'])
                counts['bodies'] += len(frame['bodies'])
                counts['masks'] += sum('runs' in body['mask'] for body in frame['bodies'])
                if not frame['faces'] and not frame['bodies']:
                    counts['empty'] += 1
                if frame.get('estimated'):
                    counts['unknown_dimensions'] += 1
            page.write(view.FOOTER)
        scene['vtt'] = dict(file=name, **counts)
        totals.update(counts)
    archive.writestr('vtt.html', view.index(scenes))
    return dict(index='vtt.html', format=1, **totals)
