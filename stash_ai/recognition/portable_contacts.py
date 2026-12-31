"""Preserve same-cue measurements without storing database identifiers or image data."""
import json
import zlib

from .contact_face_evidence import READABLE_VERSIONS, measure
from .database import encoded
from .inspection_runtime import check_cancelled


HEAD_SOURCES = ('rotated_head_source', 'contact_head_source')


def face_context(raw, projected, token):
    """Keep provenance outside the compact admission fields, using archive-local links."""
    for field in HEAD_SOURCES:
        if isinstance(raw.get(field), str) and raw[field]:
            projected[field] = token(raw[field])
    for field, kind in (('source_cue',int), ('source_gap',bool)):
        if type(raw.get(field)) is kind:
            projected[field] = raw[field]


def legacy_head_checks(db):
    """A check can schedule a fresh geometric test. It cannot certify the link."""
    for body, face in db.execute("""
        SELECT b.id,o.id FROM body_observations b JOIN observations o
        ON b.face=o.id AND b.scan=o.scan AND b.cue=o.cue
        WHERE b.face IS NOT NULL AND o.rejected IS NULL
        AND json_extract(b.quality,'$.rotated_face_checked')=1
        AND json_extract(b.quality,'$.quality.detected_people')>1
        AND json_type(b.quality,'$.quality.contact_face_evidence') IS NULL
        AND NOT EXISTS (SELECT 1 FROM body_observations rival
                        WHERE rival.scan=b.scan AND rival.cue=b.cue
                        AND rival.id!=b.id AND rival.face=b.face)"""):
        check_cancelled()
        db.execute("""UPDATE observations SET quality=json_set(quality,'$.replay_head_check',?)
            WHERE id=? AND json_type(quality,'$.contact_head_source') IS NULL
                       AND json_type(quality,'$.rotated_head_source') IS NULL""", (body,face))


def translate(raw, projected, token):
    """Only copy readable contracts, remapping the original link even if it is stale."""
    source = (raw.get('quality') or {}).get('contact_face_evidence')
    if not isinstance(source, dict) or source.get('version') not in READABLE_VERSIONS:
        return
    target = projected['quality']['contact_face_evidence']
    target['version'] = source['version']
    target['face'] = token(source.get('face'))
    for a, b in ((source, target), (source.get('upper_body') or {}, target.get('upper_body') or {})):
        for peer, dest in zip(a.get('peers', ()), b.get('peers', ())):
            if peer.get('observation'):
                dest['observation'] = token(peer['observation'])


def recover_legacy(db, config):
    """Re-measure incomplete v1 records using only the original cue's pose and masks."""
    from .late_contact import _inputs
    from .person_association import head_error_limit
    limit = head_error_limit(config)
    previous = inputs = None
    # Scope the cursor to immutable keys. Updating quality must not change its membership.
    for oid, scan, contract, cue, face, raw in db.execute(
            'SELECT id,scan,contract,cue,face,quality FROM body_observations '
            'WHERE face IS NOT NULL ORDER BY scan,contract,cue,id'):
        check_cancelled()
        data = json.loads(raw)
        q = data.get('quality') or {}
        old = q.get('contact_face_evidence')
        if not isinstance(old, dict) or 'version' in old or 'face' in old:
            continue
        key = scan, contract, cue
        if key != previous:
            previous = key
            try:
                inputs = _inputs(db, *key)
            except (ValueError, TypeError, zlib.error):
                inputs = None
        if not inputs:
            continue
        ids, poses, masks, faces = inputs
        if len(ids) != q.get('detected_people') or oid not in ids or face not in faces:
            continue
        proof = measure(faces[face], poses[ids.index(oid)], poses, face_id=face,
                        faces=list(faces.values()), mask_cache=masks, head_error=limit)
        # Never grant authority to a versionless boolean or attach an old proof to a new face.
        if not all(k in old and old[k] == proof.get(k) for k in
                   ('confirmed', 'reason', 'head_points', 'head_error', 'thresholds')):
            continue
        for stage in (proof, proof.get('upper_body', {})):
            for peer in stage.get('peers', ()):
                peer['observation'] = ids[peer['person_index']]
        q['contact_face_evidence'] = proof
        db.execute('UPDATE body_observations SET quality=? WHERE id=?', (encoded(data), oid))
