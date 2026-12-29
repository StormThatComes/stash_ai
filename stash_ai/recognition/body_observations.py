"""Independent, optional-face person observations; no model imports at read time."""
import uuid

from . import kim_policy
from .config import digest, plain

RETIRED_CONTRACT = 'recognition-retired-body-contract:'

SCHEMA = '''
CREATE TABLE body_observations (
 id TEXT PRIMARY KEY, scan TEXT NOT NULL REFERENCES scans(id), cue INTEGER NOT NULL,
 seconds REAL NOT NULL, contract TEXT NOT NULL, face TEXT REFERENCES observations(id),
 geometry TEXT NOT NULL, quality TEXT NOT NULL, rejected TEXT, embedding BLOB, crop BLOB,
 CHECK(embedding IS NULL OR length(embedding)=16384));
CREATE INDEX body_observations_scan ON body_observations(scan,contract,cue,id);
CREATE INDEX body_observations_face ON body_observations(face,contract);
CREATE TABLE body_cues (
 scan TEXT NOT NULL REFERENCES scans(id), contract TEXT NOT NULL, cue INTEGER NOT NULL,
 PRIMARY KEY(scan,contract,cue));
'''


def defaults():
    from .sharpness_gates import defaults as sharpness_defaults
    from .kim_policy import DEFAULTS as kim_defaults
    return dict(**sharpness_defaults(), **kim_defaults, enabled=False, min_person_pixels=64, min_sharpness=10., max_edge_width_px=0.,
                min_keypoints=4, max_overlap=.65, foreground_probe='off')


def enabled(config):
    return config.data['sapiensid']['enabled'] and config.data['sapiensid']['collection']['enabled']


def available(db):
    return db.execute("SELECT 1 FROM sqlite_master WHERE name='body_observations' AND type='table'").fetchone() is not None


def _contract(config,version,*,legacy_boundaries=False,legacy_association=False,legacy_mask_quality=False,
              legacy_mask_overlap=True,legacy_foreground_sharpness=True,legacy_drift_mask=True,legacy_mask_prompts=True,
              legacy_pair_fallback=False,legacy_contact_masks=True,legacy_sharpness=True,legacy_input_sharpness=True,
              legacy_split_sharpness=True,legacy_split_profiles=False,legacy_selective_pose=True,legacy_mask_precision=True,legacy_tile_fit=False,legacy_directional=True,legacy_regional=True,legacy_edge_width=True,detail_gate_version=1,legacy_kim=True,
              kim_admission=kim_policy.ADMISSION, previous_directional_admission=False,
              previous_isolated_retry=False, previous_probe=False):
    from .person_signal import contract as person_contract
    settings=plain(config.data['sapiensid']['collection']);settings.pop('enabled')
    if settings.get('foreground_probe')=='off':
        settings.pop('foreground_probe')
    if legacy_kim or not settings.get('measure_kim_blur'):
        from .kim_policy import DEFAULTS as kim_settings
        for key in kim_settings:
            settings.pop(key, None)
    if legacy_edge_width:
        settings.pop('max_edge_width_px', None)
    if legacy_regional or not legacy_edge_width:
        settings.pop('min_regional_sharpness', None)
    if legacy_directional:
        settings.pop('min_directional_sharpness', None)
    if legacy_split_sharpness:
        from .sharpness_gates import FIELDS
        for key in FIELDS:settings.pop(key, None)
    return digest([version,person_contract(config,legacy_boundaries=legacy_boundaries,
                                          legacy_association=legacy_association,legacy_mask_quality=legacy_mask_quality,
                                          legacy_mask_overlap=legacy_mask_overlap,
                                          legacy_foreground_sharpness=legacy_foreground_sharpness,
                                          legacy_drift_mask=legacy_drift_mask, legacy_mask_prompts=legacy_mask_prompts,
                                          legacy_pair_fallback=legacy_pair_fallback,
                                          legacy_contact_masks=legacy_contact_masks,
                                          legacy_sharpness=legacy_sharpness,legacy_input_sharpness=legacy_input_sharpness,
                                          legacy_split_sharpness=legacy_split_sharpness,legacy_split_profiles=legacy_split_profiles,
                                          legacy_selective_pose=legacy_selective_pose,
                                          legacy_mask_precision=legacy_mask_precision,legacy_tile_fit=legacy_tile_fit,
                                          legacy_directional=legacy_directional,legacy_regional=legacy_regional,
                                          legacy_edge_width=legacy_edge_width,detail_gate_version=detail_gate_version,legacy_kim=legacy_kim,
                                          kim_admission=kim_admission,
                                          previous_isolated_retry=previous_isolated_retry, previous_probe=previous_probe,
                                          previous_directional_admission=previous_directional_admission),settings])


def contract(config, *, legacy_mask_precision=False, legacy_tile_fit=False, legacy_directional=False, legacy_regional=False, legacy_edge_width=False, legacy_detail_gate=False, detail_gate_version=None, legacy_kim=False,
             previous_kim_admission=False, kim_admission=kim_policy.ADMISSION, previous_directional_admission=False,
             previous_isolated_retry=False, previous_probe=False):
    legacy_directional = legacy_directional or legacy_tile_fit or legacy_mask_precision
    legacy_regional = legacy_regional or legacy_directional
    return _contract(config,'independent-person-v12-equal-span-sharpness',legacy_selective_pose=False,legacy_split_sharpness=False,legacy_mask_overlap=False,
                     legacy_foreground_sharpness=False,legacy_drift_mask=False,legacy_mask_prompts=False,
                     legacy_contact_masks=False,legacy_sharpness=False,legacy_input_sharpness=False,
                     legacy_mask_precision=legacy_mask_precision, legacy_tile_fit=legacy_tile_fit,
                     legacy_directional=legacy_directional, legacy_regional=legacy_regional,
                     kim_admission=None if previous_kim_admission else kim_admission,
                     previous_isolated_retry=previous_isolated_retry, previous_probe=previous_probe,
                     previous_directional_admission=previous_directional_admission,
                     legacy_kim=(legacy_kim or legacy_regional or legacy_edge_width or legacy_detail_gate or detail_gate_version is not None
                                 or 'max_edge_width_px' not in config.data['sapiensid']['collection']),
                     detail_gate_version=1 if legacy_detail_gate else detail_gate_version,
                     legacy_edge_width=legacy_edge_width or legacy_regional or 'max_edge_width_px' not in config.data['sapiensid']['collection'])


def compatible_contracts(config, *, db=None):
    """Policies usable as frozen rivals, optionally restricted to this database."""
    if db is not None:
        # Every retained reference joins scans (including original merge cores).
        # Seek to either side of the current stamp in the (scan, contract, ...)
        # index. A single <> test would walk every observation of every scan.
        expected = contract(config)
        historical = db.execute(
            "SELECT 1 FROM scans s WHERE "
            "EXISTS (SELECT 1 FROM body_observations b WHERE b.scan=s.id AND b.contract<?) OR "
            "EXISTS (SELECT 1 FROM body_observations b WHERE b.scan=s.id AND b.contract>?) LIMIT 1",
            (expected, expected),
        ).fetchone()
        if historical is None:
            return [expected]
    # One different stamp requires the complete history, including veto-only
    # references. Do not retain this decision across changes to the database.
    from .pose_refinement_config import previous_frame_ownership
    current = _contact_contracts(config)
    mask = config.data['sapiensid']['pose'].get('refinement', {})
    if not (mask.get('enabled') and mask.get('rf_mask_first')
            and (mask.get('rf_soft_masks') or mask.get('rf_sam_fallback'))):
        return current
    with previous_frame_ownership():
        prior = _contact_contracts(config)
    if mask.get('rf_soft_masks') and mask.get('rf_local_retry') and mask.get('recover_prompt_points'):
        with previous_frame_ownership(2):
            prior.extend(_contact_contracts(config))
    if mask.get('rf_soft_masks') and mask.get('rf_local_retry') and mask.get('mode') == 'all':
        for revision in range(3, 18):
            with previous_frame_ownership(revision):
                prior.extend(_contact_contracts(config))
    if mask.get('rf_soft_masks') and mask.get('rf_sam_fallback'):
        with previous_frame_ownership(1):
            prior.append(contract(config))
    return list(dict.fromkeys([*current, *prior]))


def _contact_contracts(config):
    # Old observations may veto a new match but must not be used as if their
    # retry policy or the paired encoder input were collected today.
    from .person_signal import contact_revision, contact_collection
    current = _compatible_contracts(config)
    if not contact_revision.get() or not contact_collection(config.data['sapiensid']):
        return current
    token = contact_revision.set(False)
    try:
        prior = _compatible_contracts(config)
    finally:
        contact_revision.reset(token)
    return list(dict.fromkeys([*current, *prior]))


def _compatible_contracts(config):
    from .person_association import VERSION, previous_version
    from .rf_workflow import isolated_mask_policy
    # Contact, foreground auditing and RF retries can be rolled out separately.
    # Preserve each real combination as a rival without making it a cache hit.
    current = [contract(config)]
    if config.data['sapiensid']['pose'].get('refinement', {}).get('rf_local_retry'):
        from .pose_refinement_config import previous_rf_pipeline
        with previous_rf_pipeline(3):
            current.append(contract(config))
    audit = config.data['sapiensid']['collection'].get('foreground_probe') == 'audit'
    retry = isolated_mask_policy(config)
    prior_retry = bool(retry and retry[0] == 'face-crop-kim-v8')
    for version in (VERSION, 'contact-head-ownership-v21', 'contact-head-ownership-v20', 'contact-head-ownership-v19'):
        with previous_version(version):
            for old_probe in ((False, 'v2', True) if audit else (False,)):
                if old_probe or version != VERSION:
                    current.append(contract(config, previous_probe=old_probe))
                if prior_retry:
                    current.append(contract(config, previous_probe=old_probe, previous_isolated_retry='v8'))
                    current.append(contract(config, previous_probe=old_probe, previous_isolated_retry='v7'))
                    current.append(contract(config, previous_probe=old_probe, previous_isolated_retry='v6'))
                    current.append(contract(config, previous_probe=old_probe, previous_isolated_retry='v5'))
    # Frozen rivals predate per-limb selection. Keep the new collection hash
    # first and reconstruct old hashes without changing the live config.
    body = config.data['sapiensid']
    pose = body['pose']
    mask = pose.get('refinement', {})
    from . import rf_contact_priority
    if rf_contact_priority.enabled(mask):
        from .pose_refinement_config import _rf_pipeline
        token = rf_contact_priority.current.set(False)
        try:
            current.append(contract(config))
            if _rf_pipeline.get()==4:
                previous = _rf_pipeline.set(3)
                try:
                    current.append(contract(config))
                finally:
                    _rf_pipeline.reset(previous)
        finally:
            rf_contact_priority.current.reset(token)
    if mask.get('rf_mask_first') and mask.get('rf_negative_enabled'):
        from .pose_refinement_config import previous_negative_ownership
        # Older prompt selection and peer arbitration remain veto evidence only.
        for version in ('joint-withdrawal-v2', 'validated-original-v1'):
            with previous_negative_ownership(version):
                current.append(contract(config))
                if retry:
                    current.append(contract(config, previous_isolated_retry='v6'))
                    if retry[0] != 'isolated-foreign-core-kim-v7':
                        current.append(contract(config, previous_isolated_retry='v7'))
    # Restore the actual previous encoder contract as well as the retry policy.
    # These hashes may veto a match but cannot train a new identity.
    if mask.get('enabled') and mask.get('rf_mask_first') and mask.get('rf_local_retry'):
        from .pose_refinement_config import previous_rf_pipeline
        with previous_rf_pipeline():
            current.append(contract(config))
            current.append(contract(config,previous_isolated_retry='v4'))
            with previous_version('contact-head-ownership-v19'):
                current.append(contract(config, previous_isolated_retry='v4', previous_probe=True))
            with previous_version('contact-head-ownership-v18'):
                current.append(contract(config,previous_isolated_retry=True))
    # Keep prior RF evidence eligible as a frozen competitor only.
    if mask.get('rf_mask_first'):
        from .rf_workflow import isolated_mask_policy
        if isolated_mask_policy(config):
            current.append(contract(config, previous_isolated_retry='v5'))
            current.append(contract(config, previous_isolated_retry='v4'))
            current.append(contract(config, previous_isolated_retry=True))
            with previous_version('contact-head-ownership-v18'):
                current.append(contract(config, previous_isolated_retry=True))
    if mask.get('enabled') and mask.get('limb_drift_fraction'):
        from types import SimpleNamespace
        previous = dict(pose, refinement=dict(mask, limb_drift_fraction=0))
        old = SimpleNamespace(data=dict(config.data, sapiensid=dict(body, pose=previous)))
        prior = contract(old)
        if prior != current[0]:
            # The direct per-limb predecessor takes precedence over older RF and contact variants.
            current.insert(1, prior)
            current.extend(_previous_contracts(config))
            config = old
    current.extend(_previous_contracts(config))
    for version in ('contact-head-ownership-v18', 'contact-head-ownership-v17', 'contact-head-ownership-v16', 'contact-head-ownership-v15', 'contact-head-ownership-v14', 'contact-head-ownership-v13', 'contact-head-ownership-v12', 'contact-head-ownership-v11', 'contact-head-ownership-v10', 'contact-head-ownership-v9', 'contact-head-ownership-v8'):
        with previous_version(version):
            current.extend((contract(config), *_previous_contracts(config)))
    return list(dict.fromkeys(current))


def _previous_contracts(config):
    # Old association/crop policies and grayscale digests cannot train current
    # cores; retain their frozen banks only as conservative competitors.
    old_mask = _contract(config,'independent-person-v3-perspective',legacy_mask_quality=True)
    recent = _contract(config, 'independent-person-v3-perspective', legacy_association='joint')
    previous = _contract(config, 'independent-person-v3-perspective', legacy_association='v3')
    pose = config.data['sapiensid']['pose']
    old_precision = []
    if pose.get('backend') != 'pmpose' and pose.get('refinement', {}).get('enabled'):
        for old_fit in (False, True):
            old_precision.append(contract(config, legacy_mask_precision=True, legacy_tile_fit=old_fit))
    collection = config.data['sapiensid']['collection']
    old_admission = []
    if collection.get('measure_kim_blur'):
        # Before required Kim, the stamp had no admission version or body floors.
        old_admission.extend(contract(config, kim_admission=stamp) for stamp in (kim_policy.PREVIOUS_ADMISSION, None))
    if collection.get('sharpness_mode') == 'detail':
        if collection.get('min_directional_sharpness'):
            old_admission.append(contract(config, previous_directional_admission=True))
        else:
            old_admission.append(contract(config, detail_gate_version=2))
        old_admission.append(contract(config, legacy_detail_gate=True))
    return [contract(config, legacy_kim=True), *old_admission, contract(config, legacy_edge_width=True), contract(config, legacy_regional=True), contract(config, legacy_directional=True), contract(config, legacy_tile_fit=True), *old_precision, _contract(config,'independent-person-v12-equal-span-sharpness',legacy_split_sharpness=False,
                      legacy_mask_overlap=False,legacy_foreground_sharpness=False,legacy_drift_mask=False,
                      legacy_mask_prompts=False,legacy_contact_masks=False,legacy_sharpness=False,legacy_input_sharpness=False),
            _contract(config,'independent-person-v11-split-sharpness',legacy_split_profiles=True,
                      legacy_split_sharpness=False,legacy_mask_overlap=False,legacy_foreground_sharpness=False,
                      legacy_drift_mask=False,legacy_mask_prompts=False,legacy_contact_masks=False,
                      legacy_sharpness=False,legacy_input_sharpness=False),
            _contract(config,'independent-person-v10-model-input-sharpness',legacy_mask_overlap=False,
                      legacy_foreground_sharpness=False,legacy_drift_mask=False,legacy_mask_prompts=False,
                      legacy_contact_masks=False,legacy_sharpness=False,legacy_input_sharpness=False),
            _contract(config,'independent-person-v9-directional-sharpness',legacy_mask_overlap=False,
                      legacy_foreground_sharpness=False,legacy_drift_mask=False,legacy_mask_prompts=False,
                      legacy_contact_masks=False,legacy_sharpness=False),
            _contract(config,'independent-person-v8-contact-mask-policy',legacy_mask_overlap=False,
                      legacy_foreground_sharpness=False,legacy_drift_mask=False,legacy_mask_prompts=False,
                      legacy_contact_masks=False),
            _contract(config,'independent-person-v7-single-shoulder-contact',legacy_mask_overlap=False,
                      legacy_foreground_sharpness=False,legacy_drift_mask=False,legacy_mask_prompts=False),
            _contract(config,'independent-person-v6-upper-body-contact',legacy_mask_overlap=False,
                      legacy_foreground_sharpness=False,legacy_drift_mask=False,legacy_mask_prompts=False),
            _contract(config,'independent-person-v5-contact-evidence',legacy_mask_overlap=False,
                      legacy_foreground_sharpness=False,legacy_drift_mask=False,legacy_mask_prompts=False),
            _contract(config,'independent-person-v4-independent-torso',legacy_mask_overlap=False,
                      legacy_foreground_sharpness=False,legacy_drift_mask=False,legacy_mask_prompts=False),
            _contract(config,'independent-person-v4-independent-torso',legacy_mask_overlap=False,
                      legacy_foreground_sharpness=False,legacy_drift_mask=False,
                      legacy_mask_prompts=False,legacy_pair_fallback=True),
            _contract(config,'independent-person-v4-independent-torso',legacy_mask_overlap=False,
                      legacy_foreground_sharpness=False,legacy_drift_mask=False),
            _contract(config,'independent-person-v4-independent-torso',legacy_mask_overlap=False,legacy_foreground_sharpness=False),
            _contract(config,'independent-person-v4-independent-torso',legacy_mask_overlap=False),
            _contract(config,'independent-person-v4-independent-torso'),
            _contract(config,'independent-person-v3-perspective'),
            _contract(config,'independent-person-v3-perspective',legacy_association='v7'),
            _contract(config,'independent-person-v3-perspective',legacy_association='v6'),
            _contract(config,'independent-person-v3-perspective',legacy_association='v5'),
            _contract(config,'independent-person-v3-perspective',legacy_association='v4'), previous, recent, old_mask, *dict.fromkeys(_contract(config,version,legacy_boundaries=boundaries,legacy_association=association)
        for association,boundaries in ((False,False),('v4',False),('joint',False),('partial',False),(True,False),(True,True))
        for version in ('independent-person-v2-rgb-pixels','independent-person-v1'))]


def identifier(scan, cue, person, expected):
    return str(uuid.uuid5(uuid.UUID(scan),digest([expected,cue,person['bounds'],person['keypoints']])))


def save_records(db, config, records):
    """Publish a complete cue in the caller's face/body checkpoint transaction."""
    from .database import encoded
    from .models import body_embedding
    from .person_signal import save, contract as person_contract
    from .shared_person_evidence import project, available as shared_available
    from .cold_payloads import put,available as cold_available
    cold=cold_available(db)
    projection = person_contract(config)
    shared = shared_available(db)
    for identity,metadata,vector,crop in records:
        marker=metadata.get('_body_cue')
        if marker is not None:
            db.execute('INSERT OR IGNORE INTO body_cues VALUES (?,?,?)',tuple(marker))
            # A new collection attempt makes any remaining gaps resumable again.
            db.execute('DELETE FROM metadata WHERE key=?', (RETIRED_CONTRACT + marker[0] + ':' + marker[1],))
            continue
        body=metadata.get('_body')
        if body is None:
            save(db,identity,person_contract(config),metadata,vector,crop)
            continue
        feature=body_embedding(vector).astype('<f4').tobytes() if vector is not None else None
        public={k:v for k,v in metadata.items() if not k.startswith('_')}
        db.execute('INSERT INTO body_observations VALUES (?,?,?,?,?,?,?,?,?,?,?) '
            'ON CONFLICT(id) DO UPDATE SET face=excluded.face,geometry=excluded.geometry,'
            'quality=excluded.quality,rejected=excluded.rejected,embedding=excluded.embedding,crop=excluded.crop',
            (identity,body['scan'],body['cue'],body['seconds'],body['contract'],body['face'],
             encoded(metadata['person']),encoded(public),body['rejected'],feature,put(db,crop,supported=cold)))
        from .paired_vtt import save as save_pair
        save_pair(db, identity, feature, metadata.get('_paired_input'))
        mask = metadata.get('_quality_mask')
        if mask is None:
            db.execute('DELETE FROM body_quality_masks WHERE observation=?', (identity,))
        else:
            db.execute('INSERT OR REPLACE INTO body_quality_masks(observation, mask) VALUES (?,?)', (identity, mask))
        if body['face_accepted']:
            # Compatibility projection uses the SAME inferred feature. Never
            # invoke the encoder again for a face-associated person.
            metadata = dict(public,identity_rejection=body['rejected'])
            if not project(db,body['face'],projection,identity,metadata,supported=shared):
                save(db,body['face'],projection,metadata,
                     vector if body['rejected'] is None else None,crop)


def coverage(db,config,scans):
    from .database import encoded
    wanted=encoded(list(scans));expected=contract(config)
    if not available(db):return dict(enabled=enabled(config),contract=expected,complete_cues=0,observations=0,ready=0,rejected=0)
    complete=db.execute('SELECT COUNT(*) FROM body_cues WHERE contract=? AND scan IN (SELECT value FROM json_each(?))',
                        (expected,wanted)).fetchone()[0]
    rows=db.execute('SELECT COUNT(*),SUM(rejected IS NULL AND embedding IS NOT NULL),SUM(rejected IS NOT NULL) '
                    'FROM body_observations WHERE contract=? AND scan IN (SELECT value FROM json_each(?))',
                    (expected,wanted)).fetchone()
    return dict(enabled=enabled(config),contract=expected,complete_cues=complete,
                observations=rows[0],ready=rows[1] or 0,rejected=rows[2] or 0)


def copy_evidence(source,target,scan,*,donor=None):
    if not available(source):return
    target.executemany('INSERT OR REPLACE INTO metadata VALUES (?,?)',
        source.execute('SELECT key,value FROM metadata WHERE key IN (?,?)',('cue-continuity:'+scan,'cue-view-shots:'+scan)))
    from .snapshot_vectors import revision_rows
    bodies = (revision_rows(source,target,'body_observations',scan,donor) if donor else
              source.execute('SELECT id,scan,cue,seconds,contract,face,geometry,quality,rejected,embedding,NULL '
                             'FROM body_observations WHERE scan=?',(scan,)))
    target.executemany('INSERT OR REPLACE INTO body_observations VALUES (?,?,?,?,?,?,?,?,?,?,?)',bodies)
    # Mask ownership checks need the exact crop-local silhouette. Stream
    # compressed bits for the selected scan only. Keep RGB crops out of trials.
    if source.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='body_quality_masks'").fetchone():
        target.executemany('INSERT OR REPLACE INTO body_quality_masks VALUES (?,?)', source.execute(
            'SELECT m.observation,m.mask FROM body_observations b '
            'JOIN body_quality_masks m ON m.observation=b.id WHERE b.scan=?', (scan,)))
    from .paired_vtt import copy as copy_pairs
    copy_pairs(source, target, scan)
    target.executemany('INSERT OR REPLACE INTO body_cues VALUES (?,?,?)',
                      source.execute('SELECT * FROM body_cues WHERE scan=?',(scan,)))



def repair_projections(db,config,scan,*,cue=None):
    """Restore missing or superseded face views of completed body cues without decoding.

    The caller owns the transaction. An absent or ambiguous association remains
    unavailable; a body collection rejection cannot become a ready projection.
    """
    import json
    import numpy as np
    from .person_signal import save,contract as person_contract
    from .shared_person_evidence import project, available as shared_available
    shared = shared_available(db)
    expected=contract(config);projection=person_contract(config)
    condition='' if cue is None else ' AND o.cue=?'
    parameters=(expected,projection,scan)+(() if cue is None else (cue,))
    # Different collection gates can share a person encoder contract. A
    # completed cue is authoritative even when another pass has populated the
    # same projection key. Match the precise body address (or legacy inline
    # feature) and rejection state, without fetching a BLOB into Python.
    # Pin the face index so a crowded frame cannot trigger a scan of all its
    # bodies once per face when SQLite prefers the (scan, contract, cue) index.
    feature = "CAST('body:'||b.id AS BLOB)" if shared else 'b.embedding'
    rows = db.execute(f"""
        SELECT o.id, o.cue
        FROM observations o
        JOIN body_cues c ON c.scan=o.scan AND c.cue=o.cue AND c.contract=?
        LEFT JOIN person_evidence e ON e.observation=o.id AND e.contract=?
        LEFT JOIN body_observations b INDEXED BY body_observations_face ON b.face=o.id AND b.scan=c.scan
            AND b.contract=c.contract AND b.cue=c.cue
        WHERE o.scan=? AND o.rejected IS NULL {condition}
        GROUP BY o.scan, o.cue, o.id
        HAVING CASE
            WHEN e.observation IS NULL THEN 1
            WHEN COUNT(b.id)=1 AND b.rejected IS NULL THEN e.embedding IS NOT {feature}
            WHEN e.status='ready' THEN 1
            ELSE json_extract(e.metadata, '$.identity_rejection') IS NOT
                CASE WHEN COUNT(b.id)=1 THEN b.rejected ELSE 'person_face_association_unavailable' END
        END""", parameters).fetchall()
    for row in rows:
        bodies=db.execute('SELECT id,quality,rejected FROM body_observations '
            'WHERE scan=? AND cue=? AND contract=? AND face=? LIMIT 2',
            (scan,row['cue'],expected,row['id'])).fetchall()
        metadata=dict(person=None,identity_rejection='person_face_association_unavailable')
        feature=crop=None
        if len(bodies)==1:
            body=bodies[0];metadata=dict(json.loads(body['quality']),identity_rejection=body['rejected'])
            if project(db,row['id'],projection,body['id'],metadata,supported=shared,
                       retain_crop=config.data['sapiensid']['storage']['retain_person_crops'],validate_feature=True):
                continue
            body=db.execute('SELECT embedding,crop,rejected FROM body_observations WHERE id=?',(body['id'],)).fetchone()
            crop=body['crop'] if config.data['sapiensid']['storage']['retain_person_crops'] else None
            if body['rejected'] is None:
                if body['embedding'] is None:raise ValueError('Completed body cue is missing its retained feature.')
                feature=np.frombuffer(body['embedding'],dtype='<f4')
        save(db,row['id'],projection,metadata,feature,crop)
    return len(rows)
