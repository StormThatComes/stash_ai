"""Second mesh crop and query-only size band. Both are explicitly opt-in."""
from .visibility import VisibilityGeometryError


def subreason(error):
    message = str(error).lower()
    for fragment, reason in (('presence','presence'),('outside the model crop','crop_boundary'),
                             ('coverage','source_coverage'), ('landmarks','landmark_disagreement'),
                             ('implausible','implausible_area'), ('profile','profile_geometry'),
                             ('non-finite','invalid_output'),('contours','contour_disagreement')):
        if fragment in message:
            return reason
    return 'other_geometry'


def retry(image, entry, error, config, backend, measure):
    from .scan_pipeline import recognition_pixels
    from .visibility import prepare_measurement
    from .encoder_resize import face_filter
    if not isinstance(error, VisibilityGeometryError):
        return error
    reason, q, d = subreason(error), entry['quality'], config.data['detection']
    q['visibility_failure'] = reason
    if not d.get('mesh_crop_retry'):
        q['mesh_retry_enabled'] = False
        return error
    q['mesh_retry_enabled'] = True
    checks = [('region', d['visibility_region'] in ('mesh','mesh_3ddfa_fallback')),
              ('prior_rejection',entry['reason'] is None), ('alignment',q.get('alignment_valid')),
              ('incomplete',q.get('complete')), ('not_isolated',q.get('mesh_isolated')),
              ('size',q.get('pixels',0)>=max(48,d['min_face_pixels'])),
              ('failure_type',reason in ('presence','crop_boundary')),
              ('fallback_model',not error.diagnostics.get('mesh_recovery_model'))]
    q['mesh_retry_checks'] = {name:bool(ok) for name,ok in checks}
    if reason=='crop_boundary':
        q['mesh_retry_checks']['wide_crop_isolated'] = bool(getattr(entry['face'],'wide_mesh_isolated',False))
    for gate, passed in checks:
        if not passed:
            q['mesh_retry_skip'] = gate
            return error
    # Stay inside the original isolation envelope for presence failures.
    # A wider crop for clipping must also pass the original ownership checks.
    if reason=='crop_boundary' and not getattr(entry['face'],'wide_mesh_isolated',False):
        q['mesh_retry_skip']='wide_crop_not_isolated'
        q['mesh_retry_result']='wide_crop_not_isolated'
        return error
    scale = 1.75 if reason=='crop_boundary' else 1.3
    q['mesh_retry_scale'] = scale
    try:
        prepared = prepare_measurement(image,entry['face'],d['min_face_source_fraction'],
            recognition_pixels=recognition_pixels(image,entry,backend), defer_source_check=True,
            region_mode=d['visibility_region'], method=face_filter(config.data), mesh_scale=scale)
        measured, = measure([prepared])
    except VisibilityGeometryError as second:
        measured = second
    if isinstance(measured,VisibilityGeometryError):
        q['mesh_retry_result'] = subreason(measured)
        return measured
    if isinstance(measured,dict):
        q['mesh_retry_result'] = 'measured'
        if d.get('mesh_retry_query_only'):
            q.update(query_only=True,mesh_retry_query=True)
            q.setdefault('query_only_reason','mesh_retry_query')
        measured = dict(measured,visibility=dict(measured.get('visibility',{}), mesh_crop_scale=scale))
    return measured


def small_query(quality, policy, rejection):
    floor = policy.get('small_query_min_pixels')
    if (floor is None or not floor<=quality['pixels']<policy['min_face_pixels']
            or not policy.get('measure_kim_blur') or not policy.get('min_visible_face_fraction')
            or not quality.get('alignment_valid') or not quality.get('complete')
            or not quality.get('landmarks_inside') or quality.get('query_only')):
        return False
    if rejection(quality,dict(policy,min_face_pixels=floor)) is not None:
        return False
    quality.update(small_face_query=True,query_only=True,query_only_reason='small_face')
    return True


def enforce(db, policy):
    """Keep only queries corroborated by two distinct original anchors of the final owner."""
    from .independent_evidence import Votes
    from .reference_roles import strict_sql, observation_sql
    rows = db.execute("SELECT c.id,c.person,o.id,json_extract(o.quality,'$.mesh_retry_query') FROM candidates c "
        "JOIN observations o ON o.id="+observation_sql('c')+
        " WHERE c.policy=? AND c.status='accepted' AND (json_extract(o.quality,'$.small_face_query')=1 OR json_extract(o.quality,'$.mesh_retry_query')=1) "
        "ORDER BY c.person,c.id", (policy,))
    previous = object()
    for candidate, owner, oid, mesh in rows:
        if owner!=previous:
            refs = Votes()
            for witness in db.execute("SELECT o.scan,o.seconds,o.quality FROM members m JOIN observations o "
                    "ON m.observation=o.id WHERE m.person=? AND o.rejected IS NULL "
                    "AND COALESCE(json_extract(o.quality,'$.query_only'),0)=0 AND "+strict_sql(),(owner,)):
                refs.add(witness)
                if len(refs)>=2:
                    break
            previous = owner
        if len(refs)<2:
            db.execute("DELETE FROM members WHERE observation=? AND person=?", (oid, owner))
            db.execute("UPDATE candidates SET person=NULL,status='withheld',payload=json_set(payload,"
                       "'$.reason',?) WHERE id=?", ('mesh_retry_insufficient_anchors' if mesh else
                                                        'small_face_insufficient_anchors',candidate))
