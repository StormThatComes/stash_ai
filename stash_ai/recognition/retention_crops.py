"""Rehydrate archived face pixels from verified VTT input, without inference."""
import hashlib
from io import BytesIO
import json

from PIL import Image

from stash_ai.inference.image_io import open_image
from stash_ai.runtime.cleanup import closing
from . import cold_payloads
from .database import encoded
from .media import verify_portrait_cue
from .models import checked_detection
from .quality import crop_bytes


class StaleFaceCrop(ValueError):
    """The retained JPEG needs reconstruction from the original VTT."""


def jpeg_digest(quality):
    # Older writers used this evidence fingerprint for both the original JPEG
    # and vote independence. Never replace it with a re-encoding's digest.
    return (quality.get('crop_encoding') or {}).get('sha256') or quality.get('evidence_crop_sha256')


def _quantization(quality):
    # Pillow does not store a numeric JPEG quality tag. Compare the tables
    # emitted by the same RGB encoder, without reading any source pixels.
    with Image.new('RGB', (1, 1)) as sample, BytesIO() as data:
        sample.save(data, format='JPEG', quality=quality)
        with open_image(data) as jpeg:
            return jpeg.quantization


def matches_legacy_encoding(image, encoding):
    quality = encoding.get('jpeg_quality')
    return (list(image.size) == encoding.get('pixels') and
            (quality is None or type(quality) is int and 1 <= quality <= 100 and
             getattr(image, 'quantization', None) == _quantization(quality)))


def reconstruct(row, image, quality, limit):
    details = {}
    crop, bounds = crop_bytes(image, checked_detection(json.loads(row['geometry'])),
                              limit=limit, details=details)
    previous_bounds = quality.get('crop_bounds')
    if previous_bounds is not None and previous_bounds != bounds:
        raise ValueError('Reconstructed face bounds changed.')
    raw_digest = quality.get('evidence_pixel_sha256')
    if raw_digest is not None and raw_digest != details['evidence_pixel_sha256']:
        raise ValueError('Reconstructed face pixels differ from retained evidence.')
    encoding = {k: v for k, v in details.items() if not k.startswith('evidence_')}
    current_sha = hashlib.sha256(crop).hexdigest()
    if current_sha != quality.get('evidence_crop_sha256'):
        encoding['sha256'] = current_sha
    updated = dict(quality, crop_encoding=encoding, crop_bounds=bounds)
    if quality.get('crop_status') == 'on_demand':
        updated['crop_status'] = 'retained'
    return crop, updated


def store(db, row, crop, quality, updated):
    """The caller owns the transaction covering the payload and observation."""
    value = cold_payloads.put(db, crop)
    if updated == quality:
        # A crop-only write leaves the raw-observation dependency clocks intact.
        db.execute('UPDATE observations SET crop=? WHERE id=?', (value, row['id']))
    else:
        db.execute('UPDATE observations SET crop=?,quality=? WHERE id=?', (value, encoded(updated), row['id']))


def _restore_face(db, row, image, quality, limit):
    crop, updated = reconstruct(row, image, quality, limit)
    store(db, row, crop, quality, updated)


def _frames(source, cues):
    wanted = set(cues)
    stream = source.frames_indices(cues) if hasattr(source, 'frames_indices') else source.frames(min(cues))
    with closing(stream, name='close retained face crop input') as frames:
        for index, _, image in frames:
            with image:
                if index in wanted:
                    yield index, image
                    wanted.remove(index)
                    if not wanted:
                        return
    raise ValueError('VTT input ended before archived face crops were restored.')


def stale(db, value, quality):
    if value is None:
        return False
    expected = jpeg_digest(quality)
    if expected:
        # Current databases already address JPEGs by SHA. A healthy scan
        # does not need to fetch its payloads or decode its VTT thumbnails.
        return cold_payloads.digest(value) != expected
    # Before encoding metadata, retained JPEGs used the source dimensions.
    encoding = quality.get('crop_encoding')
    if not encoding:
        bounds = quality.get('crop_bounds')
        if not isinstance(bounds, list) or len(bounds) != 4 or any(type(v) is not int for v in bounds):
            return False
        encoding = {'pixels': [bounds[2]-bounds[0], bounds[3]-bounds[1]]}
    blob = cold_payloads.get(db, value)
    try:
        with open_image(BytesIO(blob)) as image:
            return not matches_legacy_encoding(image, encoding)
    except OSError:
        return True


def repair_existing(db, row, quality, source, limit):
    """Check the selected scan while its geometry certificate is being renewed."""
    if not stale(db, row['crop'], quality):
        return
    verify_portrait_cue(source, row)
    with closing(_frames(source, [row['cue']])) as frames:
        for _, image in frames:
            _restore_face(db, row, image, quality, limit)


def restore(db, scan, source, config):
    if config.data['storage']['crop_policy'] == 'selected':
        return
    from .db_retention import FACE_CROPS
    marker = FACE_CROPS + scan
    if (not db.execute('SELECT 1 FROM metadata WHERE key=?', (marker,)).fetchone() and
            not db.execute("SELECT 1 FROM observations WHERE scan=? AND crop IS NULL AND json_extract(quality,'$.crop_status')='on_demand' LIMIT 1",(scan,)).fetchone()):
        return
    cues = [r[0] for r in db.execute('SELECT DISTINCT cue FROM observations WHERE scan=? '
                                   'AND crop IS NULL AND rejected IS NULL ORDER BY cue', (scan,))]
    if cues:
        with closing(_frames(source, cues)) as frames:
            for index, image in frames:
                with db:
                    for row in db.execute('SELECT o.id,o.cue,o.seconds,o.source,o.rect,o.geometry,o.quality,s.input_sha '
                                          'FROM observations o JOIN scans s ON s.id=o.scan WHERE o.scan=? AND cue=? '
                                          'AND crop IS NULL AND rejected IS NULL', (scan, index)):
                        verify_portrait_cue(source, row)
                        _restore_face(db, row, image, json.loads(row['quality']), config.data['storage']['max_crop_bytes'])
    with db:
        db.execute('DELETE FROM metadata WHERE key=?', (marker,))
