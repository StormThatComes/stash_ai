"""Anonymous source locators, independent of downstream pose and mask changes."""
import json
import math

from .fragmentation_records import key


def box(values):
    if (isinstance(values, (tuple, list)) and len(values) == 4
            and all(type(v) in (float, int) and math.isfinite(v) for v in values)
            and values[2] > values[0] and values[3] > values[1]):
        return [float(v) for v in values]


def control(scan, row, person, quality):
    refinement = person.get('pose_refinement') or {}
    detector = box(refinement.get('detector_bounds') if refinement else person.get('bounds'))
    points = person.get('keypoints')
    pose = key('j', json.dumps(points, separators=(',', ':'))) if points else None
    crop = box(person.get('bounds'))
    # A changed silhouette can move the input without changing its area.
    signature = quality.get('pixel_digest')
    return dict(detector=detector, pose=pose, crop=key('c', crop) if crop else None,
                pixels=key('x', signature), frame=frame(scan, row))


def frame(scan, row):
    return key('f', (scan['scene'], scan['input_sha'], row['cue'], float(row['seconds'])))


def source_frames(db, scan, *, content_only=False):
    """One bounded manifest read per scan. Never export sheet URLs or rectangles."""
    if 'manifest' in scan.keys():
        raw = scan['manifest']
    else:
        row = db.execute('SELECT manifest FROM scans WHERE id=?',(scan['id'],)).fetchone()
        raw = row[0] if row else None
    manifest = json.loads(raw) if raw else {}
    if not isinstance(manifest,dict):
        return {}
    sheets, by_cue, cues = (manifest.get(k) or [] for k in ('sheets','cue_sheets','cues'))
    if not all(isinstance(items,list) for items in (sheets,by_cue,cues)):
        return {}
    # Sanitized URLs can collide. An ambiguous legacy sheet cannot serve as
    # a fallback address unless the manifest has a per-cue digest.
    digests = {}
    for item in sheets:
        if isinstance(item,list) and len(item)==2 and all(isinstance(s,str) for s in item):
            name, value = item
            digests[name] = value if digests.get(name,value)==value else None
    result = {}
    for i,entry in enumerate(cues):
        if not isinstance(entry,list) or len(entry)!=4:
            continue
        start, end, sheet, rect = entry
        if not isinstance(sheet,str) or not all(type(v) in (float,int) and math.isfinite(v) for v in (start,end)):
            continue
        digest = by_cue[i] if i<len(by_cue) else digests.get(sheet)
        if (isinstance(digest,str) and digest and isinstance(rect,list) and len(rect)==4
                and all(type(v) is int for v in rect)):
            if content_only:
                # The same tile under another name, scene ID or clock is still
                # one exposure. Different rectangles on a sheet are distinct.
                if (len(digest) == 64 and all(c in '0123456789abcdef' for c in digest)
                        and min(rect[:2]) >= 0 and min(rect[2:]) > 0):
                    result[i] = (digest, tuple(rect))
            else:
                result[i] = key('v',(scan['scene'],start,end,digest,tuple(rect)))
    return result


class BodyTiles:
    """Bind body votes to the source before workers or disk pages drop the manifest.

    The same image may yield different crops, masks and pixel digests on a
    repeat import. One scan is retained at a time, independent of gallery size.
    """
    def __init__(self, db):
        self.db = db
        self.scan = None
        self.frames = {}

    def mark(self, row, scan=None):
        if self.scan != row['scan']:
            self.scan = row['scan']
            self.frames = source_frames(self.db, scan if scan is not None else {'id': self.scan},
                                        content_only=True)
        tile = self.frames.get(row['cue'])
        if tile is not None:
            # A string round-trips through JSON pages and process hand-offs.
            digest, rect = tile
            row['_source_tile'] = digest + ':' + ','.join(map(str, rect))
        return row
