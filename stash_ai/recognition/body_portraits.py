"""Portraits from retained, currently accepted person crops; no model inference."""
from io import BytesIO
import hashlib
import json
import uuid

from .body_identity import available, enabled, policy as identity_policy
from .body_observations import contract
from .database import encoded
from .portrait_isolation import body_measure, source_bounds


_BODY_FACE = "CASE WHEN json_extract(m.proof,'$.contact_correction') IS NULL THEN b.face END AS own_face"


def eligible(db, config, person, observation):
    if not enabled(config) or not available(db):return False
    from .scan_heads import predicate as current_scan
    return db.execute("SELECT 1 FROM body_members m JOIN body_observations b ON b.id=m.observation "
        "JOIN scans s ON s.id=b.scan JOIN people p ON p.id=m.person WHERE m.person=? AND b.id=? "
        "AND m.status='accepted' AND m.policy=? AND b.contract=? AND b.rejected IS NULL "
        "AND s.status='complete' AND s.scope=p.scope AND s.namespace=p.namespace "
        "AND (?=0 OR m.role='anchor') AND "+current_scan(),(person,observation,identity_policy(config),contract(config),
        int(config.data['portraits']['anchor_only']))).fetchone() is not None


def score(quality, isolation_weight=0):
    # Prefer a complete, unobstructed, sharp view before applying portrait framing.
    composition = ((1 - quality.get('overlap', 0)) + isolation_weight * quality.get('face_isolation', 1) * quality.get('body_isolation', 1)) / (1 + isolation_weight)
    return (composition,-quality.get('border_edges',0),
            min(quality.get('portrait_sharpness',quality.get('sharpness',0)),100),quality.get('keypoints',0),
            min(quality.get('width',0),quality.get('height',0)))


def choose(database, config, scope, target, *, crops=None):
    from PIL import Image
    from .portraits import policy_identity
    from .quality import encode_portrait
    from .portrait_framing import person_bounds, head_framing
    db=database.connection
    isolation_weight = config.data['portraits']['weights'].get('face_isolation', 0)
    if not enabled(config) or not available(db):return None
    stamp=policy_identity(config);winner=None;best=None
    for item in sorted(target['scans'],key=lambda s:(s['scene'],s['scan'])):
        rows=db.execute("SELECT b.id,b.quality,b.geometry,b.seconds,b.scan,b.cue,m.role,"
            f"{_BODY_FACE} FROM body_observations b "
            "JOIN body_members m ON m.observation=b.id WHERE b.scan=? AND m.person=? "
            "AND (b.crop IS NOT NULL OR ?=1) ORDER BY b.seconds,b.id",(item['scan'],target['person'],int(crops is not None)))
        for row in rows:
            if not eligible(db,config,target['person'],row['id']):continue
            quality=json.loads(row['quality']).get('quality',{})
            quality_key=(*score(quality, isolation_weight),-row['seconds'],row['id'])
            if best is not None and best[0] and quality_key<=best[1:]:continue
            # The crop can be scaled in retained storage, so evaluate framing
            # from its actual dimensions before comparing composition/quality.
            blob=db.execute('SELECT crop FROM body_observations WHERE id=?',(row['id'],)).fetchone()[0]
            from .cold_payloads import get
            blob=get(db,blob)
            if blob is None and crops is not None:
                try:blob=crops.body(row['id'])
                except (ValueError,OSError):continue
            if blob is None:continue
            details={}
            try:
                with Image.open(BytesIO(blob)) as source:
                    geometry=json.loads(row['geometry'])
                    bounds=person_bounds(source.size,geometry,config.data['portraits']['aspect_ratio'])
                    composition=head_framing(source.size,geometry,bounds)
                    if isolation_weight and geometry.get('bounds'):
                        crop = source_bounds(bounds, source.size, geometry['bounds'])
                        quality.update(body_measure(db, row, target['person'], crop), face_isolation_bounds=crop)
                        quality_key = (*score(quality, isolation_weight), -row['seconds'], row['id'])
                    key=(not composition['fallback'],*quality_key)
                    if best is not None and key<=best:continue
                    with source.convert('RGB') as rgb,rgb.crop(bounds) as crop:
                        data=encode_portrait(crop,config.data['portraits'],limit=config.data['storage']['max_crop_bytes'],details=details)
            except (OSError,ValueError,Image.DecompressionBombError):continue
            identifier=str(uuid.uuid5(uuid.NAMESPACE_URL,encoded(['body-portrait',scope,target['person'],row['id'],stamp])))
            metadata=dict(portrait_kind='person',selection_category='pose',source_type='person_crop',observation=row['id'],
                person=target['person'],policy_sha=stamp,quality=quality,encoding=details,
                head_framing=composition,framing=dict(kind='pose',version=2,geometry=geometry),
                crop=bounds,crop_coordinate_system='retained_person_crop',pixels=details['pixels'],
                identity_policy=identity_policy(config),role=row['role'],score=list(score(quality, isolation_weight)))
            with db:
                db.execute('INSERT OR REPLACE INTO portraits VALUES (?,?,?,?,?,?,?,?)',
                    (identifier,scope,target['person'],item['scene'],encoded(metadata),data,
                     hashlib.sha256(data).hexdigest(),'selected'))
            winner=db.execute('SELECT * FROM portraits WHERE id=?',(identifier,)).fetchone();best=key
    return winner


def current_prior(database, prior, config, target):
    from .portrait_availability import fit_cached_bytes
    metadata=json.loads(prior['metadata'])
    if config.data['portraits']['kind']=='face' or not eligible(database.connection,config,target['person'],metadata.get('observation')):
        return None
    db = database.connection
    row = db.execute(f'SELECT b.id,b.geometry,b.scan,b.cue,{_BODY_FACE} FROM body_observations b '
                     'JOIN body_members m ON m.observation=b.id WHERE b.id=? AND m.person=?',
                     (metadata['observation'], target['person'])).fetchone()
    if metadata.get('framing') != dict(kind='pose',version=2,geometry=json.loads(row['geometry'])):
        return None
    try:fit_cached_bytes(prior['image'],prior['digest'],config,dict(metadata))
    except (OSError,ValueError,KeyError,TypeError):return None
    weight = config.data['portraits']['weights'].get('face_isolation', 0)
    quality = metadata['quality']
    if weight and (crop := quality.get('face_isolation_bounds')):
        quality.update(body_measure(db, row, target['person'], crop))
        metadata['score'] = list(score(quality, weight))
        return dict(prior, metadata=encoded(metadata))
    return prior


def choose_kind(database,client,config,scope,target,paths,backend_factory,decoder_factory,source_factory,**kwargs):
    from .portraits import choose as face_choose
    kind=config.data['portraits']['kind']
    from .demand_crops import Crops
    from stash_ai.runtime.cleanup import closing
    def body_choose():
        if config.data['storage']['crop_policy']!='selected' or not config.data['sapiensid']['storage']['retain_person_crops']:
            return choose(database,config,scope,target)
        with closing(Crops(database.connection,config,client,source_factory)) as crops:
            return choose(database,config,scope,target,crops=crops)
    if kind=='person':return body_choose()
    if kind=='face':
        return face_choose(database,client,config,scope,target,paths,
                           backend_factory,decoder_factory,source_factory,**kwargs)
    from .portrait_framing import fallback
    reserve=None
    for category in config.data['portraits']['auto_precedence']:
        if category=='pose':
            winner=body_choose()
        else:
            winner=face_choose(database,client,config,scope,target,paths,
                backend_factory,decoder_factory,source_factory,category=category,**kwargs)
        if winner is not None:
            if not fallback(json.loads(winner['metadata'])):return winner
            if reserve is None:reserve=winner
    return reserve


def rank(metadata,config):
    from .quality import portrait_score,portrait_tiebreak
    from .portrait_framing import fallback
    quality=metadata.get('quality',{})
    category=metadata.get('selection_category','pose' if metadata.get('portrait_kind')=='person' else 'face')
    preference=config.data['portraits']['auto_precedence'].index(category) if config.data['portraits']['kind']=='auto' else 0
    if metadata.get('portrait_kind') == 'person':
        weight = config.data['portraits']['weights'].get('face_isolation', 0)
        return (fallback(metadata), preference, *[-v for v in score(quality, weight)])
    ranks={'video':0,'vtt':1,'recognition_crop':2}
    return (fallback(metadata),preference,-portrait_score(quality,config.data['portraits']),
            -portrait_tiebreak(quality,config.data['portraits']),ranks.get(metadata.get('source_type'),3))
