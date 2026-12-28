"""Preserve one vote per observed VTT tile across face crops and imports."""
from collections.abc import Mapping

from .frame_controls import source_frames
from .independent_evidence import stamp
from .run_cache import metadata


class FaceTiles:
    """Filter repeated source tiles before matching timestamps and crop fingerprints.

    Keep alternatives at the original timestamp together for the existing
    maximum matching. Never retain entire manifests for the whole gallery.
    """
    def __init__(self, db):
        self.db = db
        self.scan = None
        self.frames = {}
        self.owners = {}

    def first(self, row, *, owner=None):
        # Legacy embedding-only rows have no pixel provenance. They continue
        # through the ordinary independent timestamp and crop checks.
        try:
            quality = metadata(row['quality'])
        except (ValueError, TypeError):
            return True
        if not isinstance(quality, Mapping):
            return True
        if not (quality.get('evidence_pixel_sha256') or quality.get('evidence_crop_sha256')):
            return True
        if row['scan'] != self.scan:
            self.scan = row['scan']
            self.frames = source_frames(self.db, {'id': self.scan}, content_only=True)
        key = self.frames.get(row['cue'])
        if key is None:
            return True
        time = stamp(row)
        return self.owners.setdefault((owner, key), time) == time
