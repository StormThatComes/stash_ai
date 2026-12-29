"""Checkpoint selected-scene detections without publishing anything to Stash."""
from .profiling import pipeline_stage
import json
import sqlite3
import uuid
from types import SimpleNamespace

from stash_ai.runtime.cleanup import closing

from .config import DEFAULT_FACEOCC_LOGIT_THRESHOLD, digest
from .database import encoded
from .media import safe_url
from .quality import assess, rejection, crop_bytes, alignable
from .models import normalized_embedding, checked_detection
from .prefetch import frames as frame_inputs
from .visibility import CONTRACT_ID, VisibilityError, VisibilityGeometryError, cached as visibility_cached
from .pose_policy import measurement_required


def scan_identity(config, namespace):
    visibility_contract = CONTRACT_ID if measurement_required(config) else None
    detection = dict(config.data['detection'])
    if detection.get('small_query_min_pixels') is None:
        detection.pop('small_query_min_pixels',None)
    if not detection.get('mesh_retry_query_only') or not detection.get('mesh_crop_retry'):
        detection.pop('mesh_retry_query_only',None)
    if detection.pop('mesh_crop_retry',False) and visibility_contract and detection.get('visibility_region')!='ellipse':
        detection['mesh_crop_retry']='isolated-coverage-v2-retry-gates'
    if detection.get('candidate_score_threshold') is None:
        detection.pop('candidate_score_threshold',None)
    if not detection.get('alignment_retry_error'):
        detection.pop('alignment_retry_error',None)
    if detection.get('landmarks_from_facebox', False):
        from .face_landmark_repair import FACEBOX_CONTRACT
        detection['landmarks_from_facebox'] = FACEBOX_CONTRACT
    else:
        detection.pop('landmarks_from_facebox', None)
    from .rotated_faces import enabled, CONTRACT as rotation_contract
    if enabled(config):
        from .body_observations import contract
        detection['pose_guided_rotation'] = [rotation_contract,contract(config)]
    else:
        detection.pop('pose_guided_rotation',None)
    from . import contact_faces
    if contact_faces.enabled(config):
        from .body_observations import contract
        detection['contact_heads'] = [contact_faces.CONTRACT, contract(config)]
    if (visibility_contract and detection.get('visibility_region') != 'ellipse'
            and ('contact_heads' in detection or 'pose_guided_rotation' in detection)):
        detection['recovered_mesh_context'] = 'cue-peers-v1'
    if visibility_contract is None or detection.get('faceocc_logit_threshold') == DEFAULT_FACEOCC_LOGIT_THRESHOLD:
        detection.pop('faceocc_logit_threshold', None)  # Preserve legacy and visibility-disabled scan keys.
    # A retained settings snapshot identifies the evidence format that wrote it.
    from .sharpness_gates import directional_enabled, texture_enabled
    from . import kim_policy
    if detection.pop('measure_kim_blur', False):
        detection['kim_method'] = kim_policy.METHOD
        detection['kim_admission'] = kim_policy.ADMISSION
    else:
        for key in kim_policy.CAPS:
            detection.pop(key, None)
    if 'min_texture_sharpness' in detection:
        quality_format = 24 if directional_enabled(detection) else 23 if texture_enabled(detection) else 22
    elif detection.get('sharpness_mode') == 'detail':
        quality_format = 20 if detection.get('min_directional_sharpness') else 21
    else:
        quality_format = 19 if 'min_regional_sharpness' in detection else 18 if 'min_directional_sharpness' in detection else 17
    return digest({'namespace': namespace, 'detection': detection,
                   'max_cues': config.data['execution']['max_cues'], 'quality_format': quality_format,
                   'visibility_contract': visibility_contract})


def geometry_contract(face, cue):
    return digest(['real-source-alignment-coverage-v4-landmark-location', list(face.row), list(cue.rect)])


@pipeline_stage('scan')
def scan_scene(database, scope, scene, config, namespace, source, backend_factory, *,
               visibility=None, progress=lambda **kw: None, frame_progress=lambda **kw: None, on_cue=None):
    db = database.connection
    policy = scan_identity(config, namespace)
    identifier = str(uuid.uuid5(uuid.NAMESPACE_URL, encoded([scope, str(scene['id']), namespace,
                                                           source.fingerprint, policy])))
    record = db.execute('SELECT * FROM scans WHERE id=?', (identifier,)).fetchone()
    if record is None:
        with db:
            db.execute('INSERT OR IGNORE INTO scans(id,scope,scene,namespace,input_sha,policy_sha,manifest,coverage,total) '
                       'VALUES (?,?,?,?,?,?,?,?,?)', (identifier, scope, str(scene['id']), namespace,
                       source.fingerprint, policy, encoded(source.manifest), encoded(source.coverage), len(source.cues)))
        record = db.execute('SELECT * FROM scans WHERE id=?', (identifier,)).fetchone()
    if (record['status'] not in ('partial', 'complete') or
            not 0 <= record['cursor'] <= record['total'] or record['total'] != len(source.cues)):
        raise ValueError('Invalid recognition scan checkpoint.')
    from .dependencies import snapshot, version
    from .dependency_schema import validate_triggers
    with snapshot(db):
        from .scan_heads import activate
        activate(db, record)
        audited=record['status']=='complete' and db.execute('PRAGMA user_version').fetchone()[0]>=8
        if audited:
            validate_triggers(db,required=True)
        address='verified-scan-geometry:'+identifier
        from . import contact_faces, rotated_faces
        # Older recovered faces can lack the sampled cue and its transition.
        # Renew just the local verification, keeping the scan and embeddings.
        revision = 5 if contact_faces.enabled(config) or rotated_faces.enabled(config) else 4

        def certificate():
            return encoded([revision,source.fingerprint,policy,version(db,'raw-observations',identifier)])
        previous=db.execute('SELECT value FROM metadata WHERE key=?',(address,)).fetchone() if audited else None
        if previous is None or previous[0]!=certificate():
            from .retention_crops import repair_existing
            transitions = None
            for row in db.execute('SELECT id,cue,seconds,source,rect,geometry,quality,crop,? AS input_sha '
                                  'FROM observations WHERE scan=? AND rejected IS NULL', (record['input_sha'], identifier)):
                quality = json.loads(row['quality'])
                face = checked_detection(json.loads(row['geometry']))
                if type(row['cue']) is not int or not 0 <= row['cue'] < len(source.cues):
                    raise ValueError('Retained face observation has an invalid cue.')
                cue = source.cues[row['cue']]
                if 'rotated_head_source' in quality or 'contact_head_source' in quality:
                    if transitions is None:
                        saved = db.execute('SELECT value FROM metadata WHERE key=?', ('cue-continuity:'+identifier,)).fetchone()
                        transitions = saved[0] if saved else ''
                    context = {}
                    if hasattr(source, 'origins'):
                        position, seconds, gap = source.origins[row['cue']]
                        context.update(source_cue=position, source_seconds=seconds, source_gap=gap)
                    if row['cue'] < len(transitions):
                        context['transition_verified'] = transitions[row['cue']] == '1'
                    if any(quality.get(k) != v for k,v in context.items()):
                        quality.update(context)
                        db.execute('UPDATE observations SET quality=? WHERE id=?', (encoded(quality), row['id']))
                stamp = geometry_contract(face, cue)
                if quality.get('geometry_contract') != stamp or face.score <= (config.data['detection'].get('candidate_score_threshold') if config.data['detection'].get('candidate_score_threshold') is not None else config.data['detection']['score_threshold']):
                    quality['alignment_valid'] = alignable(face, SimpleNamespace(width=cue.rect[2], height=cue.rect[3]))
                    quality['geometry_contract'] = stamp
                    reason = ('face_detection_score' if face.score <= (config.data['detection'].get('candidate_score_threshold') if config.data['detection'].get('candidate_score_threshold') is not None else config.data['detection']['score_threshold'])
                              else None if quality['alignment_valid'] else 'face_landmarks_invalid')
                    if reason:
                        # Earlier SFace scans may already have matching memberships.
                        # Keep raw geometry/origins, retire only this invalid support,
                        # and replay matching instead of serving its old cached result.
                        db.execute('DELETE FROM members WHERE observation=?', (row['id'],))
                        db.execute('DELETE FROM candidates WHERE scan=?', (identifier,))
                        db.execute('DELETE FROM metadata WHERE key=?', ('identity-rebuild:' + digest([scope, namespace]),))
                    db.execute('UPDATE observations SET quality=?,rejected=?,embedding=CASE WHEN ? THEN embedding ELSE NULL END,'
                               'crop=CASE WHEN ? THEN crop ELSE NULL END WHERE id=?',
                               (encoded(quality), reason, reason is None, reason is None, row['id']))
                    if reason:
                        continue
                if audited:
                    repair_existing(db, row, quality, source, config.data['storage']['max_crop_bytes'])
            if audited:
                try:
                    db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)',(address,certificate()))
                except sqlite3.DatabaseError as error:
                    # An optional certificate cannot block verified raw evidence.
                    if getattr(error,'sqlite_errorcode',0) & 255 not in (sqlite3.SQLITE_AUTH,sqlite3.SQLITE_READONLY):
                        raise
    if record['status'] == 'complete':
        if record['cursor'] != record['total']:
            raise ValueError('Incomplete recognition scan marked complete.')
        from .retention_crops import restore
        restore(db, identifier, source, config)
        from .cold_payloads import pack_scene
        with db:pack_scene(db,identifier)
        frame_progress(completed=record['total'], total=record['total'], reused=True)
        progress(reused=record['total'], scene=str(scene['id']))
        return identifier, True
    if record['cursor'] == record['total']:
        with db:
            db.execute("UPDATE scans SET status='complete' WHERE id=?", (identifier,))
            db.execute('DELETE FROM metadata WHERE key=?',('partial-view-shot:' + identifier,))
        frame_progress(completed=record['total'], total=record['total'], reused=True)
        progress(reused=record['total'], scene=str(scene['id']))
        return identifier, True
    frame_progress(completed=record['cursor'], total=record['total'])
    backend = backend_factory()
    pending, cursor = [], record['cursor']
    pending_bytes=0
    from .perspective_shots import advance
    shot_key = 'partial-view-shot:' + identifier
    checkpoint_shot = db.execute('SELECT value FROM metadata WHERE key=?',(shot_key,)).fetchone()
    shot_state = json.loads(checkpoint_shot[0]) if checkpoint_shot else None
    collector=getattr(on_cue,'__self__',None)
    grouped=callable(getattr(collector,'collect_records',None))
    if grouped:
        collector.context_source = source
    columns=('id','scan','cue','seconds','source','rect','geometry','quality','rejected','dimensions','embedding','crop')

    shots_key = 'cue-view-shots:' + identifier
    saved = db.execute('SELECT value FROM metadata WHERE key=?',(shots_key,)).fetchone()
    shots = json.loads(saved[0]) if saved else []

    saved_motion = db.execute('SELECT value FROM metadata WHERE key=?',('cue-continuity:'+identifier,)).fetchone()
    motion = list((saved_motion[0] if saved_motion else '')[:cursor].ljust(cursor,'0'))
    from .scan_writes import Writer
    writer = Writer(database, collector, lambda value: progress(scanned=value, total=record['total'],
                    scene=str(scene['id'])), config.data['execution']['scan_cpu_workers'] > 1 and (grouped or on_cue is None))

    submitted = cursor

    def checkpoint():
        nonlocal pending_bytes, pending, submitted
        if submitted == cursor:
            return
        supplemental = collector.take_records() if grouped else []
        writer.submit((identifier, cursor, pending, supplemental, tuple(shots), shot_state, ''.join(motion)))
        submitted = cursor
        pending = []
        pending_bytes = 0

    try:
        from .cue_origin import CueSequence
        sequence = CueSequence(range(cursor, record['total']))
        from .scan_pipeline import CpuStage
        with closing(CpuStage(config.data['execution']['scan_cpu_workers'], config.data['execution']['scan_queue_bytes']//2),
                     name='stop recognition pixel workers') as cpu, closing(frame_inputs(source, cursor, config.data['execution']['prefetch_frames']),
                     name='close recognition frame input') as frames:
            from .scan_pipeline import cue_batches, process_cues
            # Batch size one retains the previous failure/checkpoint boundary.
            maximum = max(config.data['execution']['recognizer_batch_size'],config.data['execution']['detector_batch_size'])
            with closing(cue_batches(frames, maximum, config.data['execution']['scan_queue_bytes']//2),
                         name='close cue microbatch') as batches:
                for batch in batches:
                    for index, cue, _ in batch:
                        sequence.consume(index)
                        if cue != source.cues[index]:
                            raise ValueError('VTT cue changed during recognition.')
                    images = {i:image for i,_,image in batch}
                    for index, cue, records in process_cues(batch, backend, visibility, config, stage=cpu,
                            assess=assess,rejection=rejection,crop_bytes=crop_bytes,geometry_contract=geometry_contract):
                        sequence.check()
                        if index != cursor:
                            raise ValueError('Face results skipped or repeated a VTT cue.')
                        image = images[index]
                        next_shot = advance(image,index,shot_state,evidence=True)
                        motion.append('1' if next_shot[4] else '0')
                        image._recognition_cue_signature = next_shot
                        start=len(pending)
                        for face_index, face, quality, reason, vector, crop in records:
                            if next_shot[1] is not None:
                                quality['view_shot'] = next_shot[1]
                            from .cue_origin import record as record_origin
                            record_origin(image,quality)
                            quality['transition_verified'] = next_shot[4]
                            observation = str(uuid.uuid5(uuid.UUID(identifier), encoded([index, face_index, face.row])))
                            pending.append((observation, identifier, index, cue.start, safe_url(cue.image), encoded(list(cue.rect)),
                                            encoded(list(face.row)), encoded(quality), reason, backend.dimensions, vector, crop))
                        if not shots or shots[-1][1] != next_shot[1]:
                            shots.append([index,next_shot[1]])
                        shot_state = next_shot
                        cursor = index + 1
                        frame_progress(completed=cursor, total=record['total'])
                        if grouped:
                            collector.collect_records(db,identifier,index,image,
                                sorted((dict(zip(columns,row)) for row in pending[start:]),key=lambda r:r['id']),seconds=cue.start,
                                frame_owner=batch)
                        pending_bytes+=sum(sum(len(v) for v in row if isinstance(v,(str,bytes)))
                            +(config.data['storage']['max_crop_bytes']+32768 if grouped else 0) for row in pending[start:])
                        supplemental_bytes=collector.pending_bytes() if grouped else 0
                        if (on_cue is not None and not grouped or cursor % config.data['execution']['checkpoint_cues'] == 0
                                or pending_bytes+supplemental_bytes>=config.data['execution']['scan_queue_bytes']//4):checkpoint()
                        if on_cue is not None and not grouped:
                            on_cue(db,identifier,index,image)

        sequence.finish()
        if cursor != record['total']:
            raise ValueError('Missing VTT cue results at end of recognition.')
        checkpoint()
        writer.drain()
        with db:
            db.execute("UPDATE scans SET status='complete' WHERE id=?", (identifier,))
            db.execute('DELETE FROM metadata WHERE key=?',('partial-view-shot:' + identifier,))
        return identifier, False
    except BaseException:
        # Only completed cues are durable. The current cue's tentative faces
        # must not enter a checkpoint if inference fails halfway through it.
        pending[:] = [row for row in pending if row[2] < cursor]
        from stash_ai.runtime.cleanup import cleanup
        if grouped:
            # Face and body checkpoints are atomic. Incomplete grouped work is
            # replayed from the last durable cursor, never half-published.
            pending.clear()
            cleanup([('abort person checkpoint',collector.abort)])
        elif not writer.failed:cleanup([('save recognition checkpoint', checkpoint)])
        raise
    finally:
        from stash_ai.runtime.cleanup import cleanup
        cleanup([('finish scan checkpoint writer', writer.close), ('close recognition backend', backend.close)])
