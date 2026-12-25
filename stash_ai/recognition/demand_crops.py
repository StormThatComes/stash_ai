"""Reconstruct requested image artifacts from verified VTT, never from inference."""
from io import BytesIO
import hashlib
import json

from .cold_payloads import get
from .media import SpriteInput,verify_portrait_cue


def _observation(db, observation):
    return db.execute('SELECT o.id,o.cue,o.seconds,o.source,o.rect,o.geometry,o.quality,o.crop,'
        's.scene,s.scope,s.input_sha FROM observations o JOIN scans s ON s.id=o.scan WHERE o.id=?',
        (observation,)).fetchone()


class Crops:
    def __init__(self,db,config,client=None,factory=SpriteInput, *, maintenance_writer=False):
        self.db,self.config,self.client,self.factory=db,config,client,factory
        from .dependency_schema import AuditedConnection
        # The application writer and explicit maintenance command own the DB
        # writer lock. Other callers (including URI mode=ro) only reconstruct.
        self.can_repair = maintenance_writer or isinstance(db, AuditedConnection)
        self.scene=self.source=None

    def close(self):
        if self.source is not None:self.source.close()
        self.source=self.scene=None

    def _image(self,row,*,face):
        if self.client is None:return None
        from .run import instance_scope
        if instance_scope(self.client.url)!=row['scope']:
            raise ValueError('Crop reconstruction Stash instance does not match retained evidence.')
        if self.scene!=row['scene']:
            self.close()
            self.source=self.factory(self.client,self.client.scene(row['scene']),self.config).__enter__()
            self.scene=row['scene']
        if face:verify_portrait_cue(self.source,row)
        elif (self.source.fingerprint!=row['input_sha'] or not 0<=row['cue']<len(self.source.cues)
              or self.source.cues[row['cue']].start!=row['seconds']):
            raise ValueError('VTT source changed after body recognition.')
        return self.source.thumbnail(row['cue'])

    def face(self, observation):
        row = _observation(self.db, observation)
        if row is None:
            return None
        return self.face_row(row, json.loads(row['quality']))[0]

    def face_row(self, row, quality):
        """Return JPEG and optional reconstructed metadata for this exact historical row."""
        from .retention_crops import stale
        value = row['crop']
        if value is not None and not stale(self.db, value, quality):
            return get(self.db, value), None
        return self._from_source(row, quality)

    def _from_source(self, row, quality):
        from .retention_crops import StaleFaceCrop, reconstruct, store
        value = row['crop']
        image = self._image(row, face=True)
        if image is None:
            if value is not None:
                raise StaleFaceCrop('Retained face crop requires its verified VTT source.')
            return None, None
        with image:
            if value is None and not quality.get('evidence_pixel_sha256'):
                raise ValueError('Omitted face crop has no recorded source pixel signature.')
            crop, updated = reconstruct(row, image, quality, self.config.data['storage']['max_crop_bytes'])
        if self.can_repair and value is not None and not self.db.execute('PRAGMA query_only').fetchone()[0]:
            from .dependencies import snapshot
            with snapshot(self.db):
                store(self.db, row, crop, quality, updated)
        return crop, updated

    def body(self,observation):
        row=self.db.execute('SELECT b.*,s.scene,s.scope,s.input_sha FROM body_observations b '
            'JOIN scans s ON s.id=b.scan WHERE b.id=?',(observation,)).fetchone()
        if row is None:return None
        blob=get(self.db,row['crop'])
        if blob is not None:return blob
        image=self._image(row,face=False)
        if image is None:return None
        geometry=json.loads(row['geometry']);quality=json.loads(row['quality']).get('quality',{})
        with image,image.crop(geometry['bounds']) as crop,crop.convert('RGB') as rgb:
            digest=hashlib.sha256(str(rgb.size).encode('ascii')+rgb.tobytes()).hexdigest()
            if quality.get('source_pixel_digest', quality.get('pixel_digest'))!=digest:
                raise ValueError('Reconstructed person pixels differ from retained evidence.')
            output=BytesIO();rgb.save(output,format='PNG')
            return output.getvalue() if output.tell()<=self.config.data['storage']['max_crop_bytes'] else None


def repair_observation(config, observation, services=None):
    """Maintain one JPEG in an existing database; do not activate or migrate scans."""
    from contextlib import closing
    import os
    import sqlite3
    from stash_ai.storage.writer_lock import writer_lock
    from .database import SCHEMA_VERSION, SCHEMA, TABLES, validate_tables
    from .db_maintenance import _path, _connect, _header
    from .dependency_schema import validate_triggers
    from .run import Services
    from .retention_crops import stale

    path = _path(config.database)
    services = services or Services()
    with writer_lock(path), _connect(path, readonly=False) as db, db:
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('BEGIN IMMEDIATE')
        if _header(db) != SCHEMA_VERSION:
            raise ValueError('Upgrade the recognition database with the regular recognition command before repairing a crop.')
        validate_tables(db, SCHEMA, TABLES, {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")})
        validate_triggers(db, required=True)
        # Only the application's verified JSON triggers/indexes may run on write.
        db.execute('PRAGMA trusted_schema=ON')
        row = _observation(db, observation)
        if row is None or row['crop'] is None:
            raise ValueError('No retained face JPEG for this observation ID.')
        quality = json.loads(row['quality'])
        # A matching address proves nothing about the referenced bytes.
        try:
            get(db, row['crop'])
            needs_repair = stale(db, row['crop'], quality)
        except ValueError:
            needs_repair = True
        if needs_repair:
            with closing(services.client(url=os.getenv('STASH_URL','http://localhost:9999'),
                         api_key=os.getenv('STASH_API_KEY',''), timeout=config.data['execution']['timeout_seconds'])) as client:
                with closing(Crops(db, config, client, services.source, maintenance_writer=True)) as crops:
                    crop, _ = crops._from_source(row, quality)
                    # INSERT OR IGNORE cannot heal a damaged shared payload.
                    # Only restore the original address from verified, identical bytes.
                    from .cold_payloads import PREFIX
                    if row['crop'] == PREFIX + hashlib.sha256(crop).hexdigest().encode('ascii'):
                        db.execute('UPDATE crop_payloads SET data=? WHERE id=?', (crop, row['crop']))
                    if get(db, _observation(db, observation)['crop']) != crop:
                        raise ValueError('Restored JPEG failed read-back verification.')
    print(('Repaired' if needs_repair else 'Kept existing') + f' retained JPEG for observation {observation}.')
    return 0
