"""Opt-in private, measurement-only seed. No SQLite pages, crops or source records."""
from base64 import b64encode
from hashlib import sha256
import json
import re
import zlib

from .fragmentation_records import key, obs, code
from .inspection_runtime import check_cancelled


def measurements(value, field=''):
    """Keep numeric measurements, small controlled categories and equality tokens."""
    if type(value) in (float,int,bool):
        return value
    if isinstance(value,list):
        return [measurements(v,field) for v in value]
    if isinstance(value,dict):
        result = {}
        for k,v in value.items():
            if (not re.fullmatch('[a-zA-Z0-9_]{1,80}',k) or
                    any(part in k.lower() for part in ('thumbnail','base64','url','jpeg','filename',
                        'password','credential','secret','image_data','bytes','_path','_blob','encoded_crop'))):
                continue
            measured = measurements(v,k)
            if measured is not None or v is None:
                result[k] = measured
        return result
    if isinstance(value,str):
        if field in ('pixel_digest','appearance_hash','evidence_pixel_sha256','evidence_crop_sha256',
                     'evidence_independence_unit','mask_digest','digest'):
            if re.fullmatch('[0-9a-f]{8,64}',value):
                return value
            return sha256(value.encode()).hexdigest()
        if field in ('status','reason','identity_rejection','mode','keypoint_states','keypoint_score_kind',
                     'embedding_foreground','embedding_mask_reason','alternate','contract','region_requested',
                     'method','collection_failures','flags','sharpness_split_reason','orientation','backend',
                     'pose','pose_source','domain','query_only_reason','method_id','landmark_source',
                     'visible','keypoint_visibility_kind','retry_skip_reason','state','region','view'):
            if re.fullmatch('[a-zA-Z0-9_+.:=-]{1,96}',value):
                return value


def feature(blob, dims):
    if blob is None:
        return None
    import numpy as np
    from .models import normalized_embedding
    normalized_embedding(np.frombuffer(blob,'<f4'),dims)
    return b64encode(blob).decode('ascii')


def faces(db,scan,records):
    from .evidence_pixels import canonical_pixel
    from .pose_policy import compact_quality
    from .portable_contacts import face_context
    for row in db.execute('SELECT id,cue,seconds,geometry,quality,rejected,dimensions,embedding '
                          'FROM observations WHERE scan=? ORDER BY cue,id',(scan,)):
        quality = measurements(json.loads(compact_quality(row['quality'])))
        face_context(json.loads(row['quality']),quality,obs)
        if pixel := quality.get('evidence_pixel_sha256'):
            quality['evidence_pixel_sha256'] = canonical_pixel(pixel)
        yield dict(kind='face',id=obs(row['id']),cue=row['cue'],seconds=row['seconds'],
                   geometry=measurements(json.loads(row['geometry'])),quality=quality,
                   rejected=code(row['rejected']),dims=row['dimensions'],
                   feature=feature(row['embedding'],row['dimensions']))
        if records.associated:
            r = db.execute('SELECT status,metadata,embedding FROM person_evidence WHERE observation=? '
                           'AND contract=?',(row['id'],records.associated)).fetchone()
            if r:
                blob = r['embedding']
                if blob and len(blob)<256 and blob.startswith(b'body:'):
                    blob = db.execute('SELECT embedding FROM body_observations WHERE id=? AND face=? AND scan=?',
                                      (blob[5:].decode(),row['id'],scan)).fetchone()[0]
                yield dict(kind='associated',id=obs(row['id']),status=r['status'],
                           metadata=measurements(json.loads(r['metadata'])),feature=feature(blob,4096))


def bodies(db,scan,records,counts):
    import numpy as np
    from .portable_contacts import translate
    from .retained_body_masks import mask_pixels
    if not records.has_body:
        return
    for cue, in db.execute('SELECT cue FROM body_cues WHERE scan=? AND contract=? ORDER BY cue',
                           (scan,records.contract)):
        yield dict(kind='body_cue',cue=cue)
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for row in db.execute('SELECT id,cue,seconds,face,geometry,quality,rejected,embedding FROM body_observations '
                          'WHERE scan=? AND contract=? ORDER BY cue,id',(scan,records.contract)):
        oid = row['id']
        raw = row['embedding']
        geometry = measurements(json.loads(row['geometry']))
        original = json.loads(row['quality'])
        quality = measurements(original)
        translate(original, quality, obs)
        entry = dict(kind='body',id=obs(oid),face=obs(row['face']),cue=row['cue'],seconds=row['seconds'],
                     geometry=geometry,quality=quality,
                     rejected=code(row['rejected']),feature=feature(raw,4096))
        if 'body_input_pairs' in tables:
            pair=db.execute('SELECT original,alternate FROM body_input_pairs WHERE observation=?',(oid,)).fetchone()
            if pair and raw and pair[0]==sha256(raw).digest():
                entry['alternate']=feature(pair[1],4096)
                counts['alternate']+=1
            elif pair:
                counts['stale_alternate']+=1
        if 'body_quality_masks' in tables:
            mask=db.execute('SELECT mask FROM body_quality_masks WHERE observation=?',(oid,)).fetchone()
            if mask:
                try:
                    l,t,r,b=geometry['bounds']
                    bits=mask_pixels(mask[0],r-l,b-t)
                except (KeyError,ValueError,TypeError,zlib.error,OverflowError):
                    counts['invalid_mask']+=1
                else:
                    entry['silhouette']=b64encode(zlib.compress(np.packbits(bits).tobytes())).decode('ascii')
                    counts['mask']+=1
        yield entry


def write(archive,records,scans):
    from . import portable_continuity
    from collections import Counter
    from itertools import chain
    from .fragmentation_review import line
    from .resource_errors import ResourceLimit
    db = records.db
    used = 0
    counts = Counter()
    digest = sha256()
    with archive.open('replay/measurements.jsonl','w',force_zip64=True) as out:
        for scene,s in scans.items():
            if (not s.get('complete') or s.get('superseded_since_run') or not s['policy_matches_current']):
                raise ValueError('Replay needs complete, current scans matching the loaded collection policy.')
            scan=s['id']
            header=dict(kind='scan',id=key('s',scan),scene=scene,total=s['total'])
            portable_continuity.export(db,scan,header)
            for row in chain([header], faces(db,scan,records), bodies(db,scan,records,counts)):
                check_cancelled()
                data=line(row)
                used+=len(data)
                if used>records.config.data['execution']['replay_snapshot_bytes']:
                    raise ResourceLimit('Replay measurements exceed the configured snapshot budget.')
                counts[row['kind']]+=1
                digest.update(data)
                out.write(data)
    return dict(format=1,contact_links=1,head_sources=1,private=True, scope='selected cold rebuild', counts=counts, bytes=used,
                sha256=digest.hexdigest(), excludes=['source media','thumbnails','published identities',
                'external reference catalogue','pre-existing labels and aliases'])
