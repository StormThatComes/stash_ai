"""Build a disposable recognition database from a private Replay export."""
from base64 import b64decode
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import json
import tempfile
from uuid import uuid5, NAMESPACE_OID
from zipfile import ZipFile

from .database import FaceDatabase, encoded
from .inspection_runtime import check_cancelled


def address(token):
    return str(uuid5(NAMESPACE_OID,token)) if token else None


def settings(data,root):
    from .config import FaceConfig, effective_data
    from .extended_review import effective
    # Never accept resource paths, scripts or external model locations from an archive.
    selected=effective(data)
    selected['version']=1
    selected.setdefault('execution',{}).update(rebuild_nomination_device='cpu',rebuild_checkpoint_scenes=0,
                                                rebuild_workers=1,rebuild_cohort_backend='threads')
    split_batch=selected.get('sapiensid',{}).get('pose',{}).pop('vitpose_batch_size',None)
    version, policy=effective_data(selected)
    if split_batch is not None:
        from .parameter_domains import BATCH
        BATCH.validate(split_batch,'vitpose_batch_size')
        policy['sapiensid']['pose']['vitpose_batch_size']=split_batch
    policy['execution']['rebuild_scratch_directory']=str(root)
    return FaceConfig(policy,b'',None,root/'private.sqlite3',root/'models',None,version)


def decode(value, dims):
    if value is None:
        return None
    import numpy as np
    from .models import normalized_embedding
    blob=b64decode(value,validate=True)
    normalized_embedding(np.frombuffer(blob,'<f4'),dims)
    return blob


def populate(z,db,config):
    from . import body_observations, person_signal, portable_continuity
    from .portable_contacts import translate, recover_legacy, face_context, legacy_head_checks
    from .models import namespace
    from .scanning import scan_identity
    from .paired_vtt import save
    from .retained_body_masks import mask_pixels
    ns=namespace(config)
    policy=scan_identity(config,ns)
    contract=body_observations.contract(config)
    associated=person_signal.contract(config) if config.data['sapiensid']['enabled'] else None
    selected, tokens=[], {}
    scan=None
    digest=sha256()
    meta=json.loads(z.read('summary.json')).get('replay') or {}
    if meta.get('format')!=1:
        raise ValueError('A private Replay export is required.')
    path='replay/measurements.jsonl'
    if z.getinfo(path).file_size!=meta['bytes'] or meta['bytes']>config.data['execution']['replay_snapshot_bytes']:
        raise ValueError('Invalid Replay size or insufficient snapshot budget.')
    with z.open(path) as stream:
        for line in stream:
            check_cancelled()
            digest.update(line)
            row=json.loads(line)
            kind=row['kind']
            oid=address(row.get('id'))
            if kind=='scan':
                if scan:
                    portable_continuity.restore(db,scan,header,votes)
                header,votes=row,{}
                scan=oid
                scene=row['scene']
                if not scene.isascii() or not scene.isdecimal() or not scan:
                    raise ValueError('Invalid scene in Replay.')
                selected.append(dict(scan=scan,scene=scene))
                total=row['total']
                if type(total) is not int or total<0:
                    raise ValueError('Invalid Replay cue count.')
                db.execute("INSERT INTO scans VALUES (?,?,?,?,?,?,?,?,?,?,'complete')",
                           (scan,'offline',scene,ns,scan,policy,'{}','{}',total,total))
                continue
            if not scan:
                raise ValueError('Missing Replay scan.')
            if kind=='body_cue':
                db.execute('INSERT INTO body_cues VALUES (?,?,?)',(scan,contract,row['cue']))
                continue
            if kind=='associated':
                db.execute('INSERT INTO person_evidence VALUES (?,?,?,?,?,NULL)',
                           (oid,associated,row['status'],encoded(row['metadata']),decode(row['feature'],4096)))
                continue
            if oid in tokens or not oid:
                raise ValueError('Duplicate or missing Replay address.')
            tokens[oid]=row['id']
            args=(oid,scan,row['cue'],row['seconds'])
            quality=row['quality']
            if type(row['cue']) is not int or not 0<=row['cue']<total:
                raise ValueError('Invalid Replay observation cue.')
            portable_continuity.record(votes,row['cue'],quality.get('quality',{}) if kind=='body' else quality)
            if kind=='body' and meta.get('contact_links') == 1:
                translate(row['quality'],row['quality'],address)
            if kind=='face' and meta.get('head_sources') == 1:
                face_context(quality,quality,address)
            extra=(encoded(row['geometry']),encoded(row['quality']),row['rejected'])
            if kind=='face':
                db.execute("INSERT INTO observations VALUES (?,?,?,?,'vtt','[]',?,?,?,?,?,NULL)",
                           (*args,*extra,row['dims'],decode(row['feature'],row['dims'])))
            elif kind=='body':
                feature=decode(row['feature'],4096)
                db.execute('INSERT INTO body_observations VALUES (?,?,?,?,?,?,?,?,?,?,NULL)',
                           (*args,contract,address(row['face']),*extra,feature))
                if row.get('alternate'):
                    save(db,oid,feature,decode(row['alternate'],4096))
                if row.get('silhouette'):
                    mask=b64decode(row['silhouette'],validate=True)
                    l,t,r,b=row['geometry']['bounds']
                    mask_pixels(mask,r-l,b-t)
                    db.execute('INSERT INTO body_quality_masks VALUES (?,?)',(oid,mask))
            else:
                raise ValueError('Unknown Replay measurement.')
    if digest.hexdigest()!=meta['sha256'] or not selected:
        raise ValueError('Incomplete Replay input.')
    portable_continuity.restore(db,scan,header,votes)
    if 'contact_links' not in meta:
        recover_legacy(db, config)
    if 'head_sources' not in meta:
        legacy_head_checks(db)
    return selected,tokens


@contextmanager
def sandbox(path):
    """Only import measurement rows into the application-owned schema."""
    with tempfile.TemporaryDirectory(prefix='stash-replay-') as name, ZipFile(path) as z:
        if 'replay/measurements.jsonl' not in z.namelist():
            raise ValueError('A private Replay export is required.')
        config=settings(json.loads(z.read('effective.json'))['current'],Path(name))
        with FaceDatabase(config.database) as state:
            with state.connection as db:
                selected,tokens=populate(z,db,config)
            yield state,selected,tokens,config
