"""Apply frozen hybrid plans to fully selected identities, preserving face authority."""
from .resource_errors import ResourceLimit
import hashlib
import time

from .config import digest, plain
from .database import encoded
from .person_signal import available
from .progress import stage, tracking


def signature(db,selected,config):
    """Exact semantic warm stamp; publication-only fields are excluded.

    Do not trust a former merge merely because its input embeddings still exist:
    changed membership, candidates, input contracts or rivals invalidate it too.
    """
    from .clustering import matching_policy
    from .scan_heads import predicate as current_scan
    first=db.execute('SELECT scope,namespace FROM scans WHERE id=?',(selected[0]['scan'],)).fetchone()
    if first is None:raise ValueError('Hybrid rebuild requires an existing scan.')
    scope,namespace=first
    h=hashlib.sha256(encoded(plain(["hybrid-v8-query-source-tiles",selected,matching_policy(config),config.data['sapiensid']['execution'],
        config.data['clustering'],
        {k:v for k,v in config.data['execution'].items() if k in ('rebuild_memory_bytes','replay_snapshot_bytes')}])).encode())
    from .pixel_storage import integrity
    h.update(integrity(db,scope,namespace).encode())
    queries=[
        ('scan-tiles', 'SELECT rowid,id,scene,input_sha,policy_sha,status,cursor,total,manifest FROM scans WHERE scope=? AND namespace=? ORDER BY id'),
        ('scan-heads', 'SELECT s.id FROM scans s WHERE s.scope=? AND s.namespace=? AND '+current_scan()+' ORDER BY s.id'),
        ('observations','SELECT o.rowid,o.id,o.scan,o.cue,o.seconds,o.source,o.rect,o.geometry,o.quality,o.rejected,o.dimensions,o.embedding FROM observations o JOIN scans s ON s.id=o.scan WHERE s.scope=? AND s.namespace=? ORDER BY o.id'),
        ('people','SELECT id,created,token FROM people WHERE scope=? AND namespace=? ORDER BY id'),
        ('members','SELECT m.observation,m.person FROM members m JOIN people p ON p.id=m.person WHERE p.scope=? AND p.namespace=? ORDER BY m.observation'),
        ('candidates','SELECT c.rowid,c.id,c.scan,c.policy,c.person,c.status,c.payload FROM candidates c JOIN scans s ON s.id=c.scan WHERE s.scope=? AND s.namespace=? ORDER BY c.id'),
        ('aliases','SELECT m.source,m.target,m.evidence FROM identity_merges m JOIN people p ON p.id=m.source WHERE p.scope=? AND p.namespace=? ORDER BY m.source'),
        ('origins','SELECT i.sample_key,i.person,i.observation FROM identity_origins i JOIN people p ON p.id=i.person WHERE p.scope=? AND p.namespace=? ORDER BY i.sample_key')]
    from .body_identity import available as bodies_available
    if bodies_available(db):
        queries.append(('body-scope','SELECT b.scan,b.id,b.face,b.contract,m.person FROM body_observations b '
            'LEFT JOIN body_members m ON m.observation=b.id JOIN scans s ON s.id=b.scan '
            'WHERE s.scope=? AND s.namespace=? ORDER BY b.id'))
    if available(db):queries.append(('person','SELECT e.observation,e.contract,e.status,e.metadata,e.embedding FROM person_evidence e JOIN observations o ON o.id=e.observation JOIN scans s ON s.id=o.scan WHERE s.scope=? AND s.namespace=? ORDER BY e.observation,e.contract'))
    from .dependencies import cached, supported, cached_many
    from .dependency_schema import validate_triggers, EXTRA_TRIGGERS, RAW_TRIGGERS
    installed={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='trigger'")}
    cacheable=supported(db) and set(EXTRA_TRIGGERS)<=installed
    if cacheable:validate_triggers(db,required=True)
    def rows_digest(query,args):
        out=hashlib.sha256()
        for row in db.execute(query,args):
            for value in row:
                data=value if isinstance(value,bytes) else encoded(value).encode()
                out.update(len(data).to_bytes(8,'big'));out.update(data)
        return out.hexdigest()
    scans=[r[0] for r in db.execute('SELECT id FROM scans WHERE scope=? AND namespace=? ORDER BY id',(scope,namespace))]
    from .local_dependencies import available as local_available
    local=cacheable and local_available(db)
    addresses=dict(db.execute('SELECT id,json_array(scope,namespace,scene) FROM scans WHERE scope=? AND namespace=?',(scope,namespace))) if local else {}
    filters={'scan-tiles':'id=?','scan-heads':'s.id=?','members':'m.observation IN (SELECT id FROM observations WHERE scan=?)',
        'candidates':'c.scan=?','origins':'i.observation IN (SELECT id FROM observations WHERE scan=?)','body-scope':'b.scan=?'}
    from .dependencies import version
    for name,query in queries:
        h.update(name.encode())
        if name in ('observations','person'):
            before,order=query.rsplit(' ORDER BY ',1)
            dependency='raw-'+name if set(RAW_TRIGGERS)<=installed else 'scan'
            compute=lambda scan:rows_digest(before+' AND o.scan=? ORDER BY '+order,(scope,namespace,scan))
            values=(cached_many(db,'hybrid-'+name,scans,'v3-'+dependency,compute,dependency=dependency)
                    if cacheable else {scan:compute(scan) for scan in scans})
            for scan in scans:h.update(encoded([scan,values[scan]]).encode())
        elif local and name in filters:
            before,order=query.rsplit(' ORDER BY ',1)
            compute=lambda scan:rows_digest(before+' AND '+filters[name]+' ORDER BY '+order,(scope,namespace,scan))
            values=cached_many(db,'hybrid-'+name,scans,'v4-'+str(version(db,'heads')),compute,dependency='scene',dependency_keys=addresses)
            for scan in scans:h.update(encoded([scan,values[scan]]).encode())
        else:
            compute=lambda:rows_digest(query,(scope,namespace))
            value=(cached(db,'hybrid-'+name,digest([scope,namespace]),'v3',compute,checked=True)
                   if cacheable else compute())
            h.update(value.encode())
    return digest([scope,namespace,selected]),h.hexdigest()


def apply(database,selected,config,*,compact=False):
    from .hybrid_evidence import report
    from .clustering import matching_policy
    from .publication_queue import enqueue
    db=database.connection;policy=matching_policy(config)
    scope,namespace=db.execute('SELECT scope,namespace FROM scans WHERE id=?',(selected[0]['scan'],)).fetchone()
    from .stage_checkpoints import report as checkpoint_report
    result=checkpoint_report(db,selected,config,'hybrid',lambda:report(db,config,scope,namespace,compact=compact))
    selection={x['scan'] for x in selected}
    stored_bytes=0; pending=[]
    queue_key="hybrid-pending:"+digest([scope,namespace])
    with db:
        with tracking(result['decisions'],'Apply hybrid identity merges',unit='component') as decisions:
            for decision in decisions:
                if decision['outcome']!='merge':continue
                people=decision['people']
                scans={r[0] for r in db.execute('SELECT DISTINCT o.scan FROM members m JOIN observations o ON o.id=m.observation '
                    'WHERE m.person IN (SELECT value FROM json_each(?))',(encoded(people),))}
                from .body_identity import available as bodies_available
                has_bodies=bodies_available(db)
                if has_bodies:
                    scans.update(r[0] for r in db.execute(
                        'SELECT DISTINCT b.scan FROM body_members m JOIN body_observations b ON b.id=m.observation '
                        'WHERE m.person IN (SELECT value FROM json_each(?))',(encoded(people),)))
                if not scans<=selection:
                    pending.append(dict(people=people,required_scans=sorted(scans),
                        missing_scans=sorted(scans-selection),contract=decision['contract']))
                    decision.update(outcome='blocked',blockers=['identity_outside_selected_scans'])
                    continue
                rows=list(db.execute('SELECT id,created FROM people WHERE id IN (SELECT value FROM json_each(?)) ORDER BY created,id',
                                     (encoded(people),)))
                target=rows[0]['id']
                proof=dict(decision,policy=policy,scan=next(iter(sorted(scans))),route='sapiensid_hybrid',
                           reference_policy='source_attachment_only',original_cores=people)
                stored_bytes+=len(encoded(proof).encode())*(len(rows)-1)
                if stored_bytes>config.data['sapiensid']['execution']['plan_bytes']:
                    raise ResourceLimit('SapiensID plan_bytes budget exceeded by alias evidence; transaction rolled back.')
                # Current publication reconciles scene links, preserving former
                # profiles. This is a local alias, never a pending destructive merge.
                for source in (r['id'] for r in rows[1:]):
                    db.execute('INSERT INTO identity_merges VALUES (?,?,?,?,?)',(source,target,time.time(),encoded(proof),'local'))
                    db.execute('UPDATE members SET person=? WHERE person=?',(target,source))
                    if has_bodies:
                        db.execute("UPDATE body_members SET person=?,role='auxiliary',"
                            "proof=json_set(proof,'$.hybrid_merge',json(?)) WHERE person=?",
                            (target,encoded(dict(source=source,target=target,route='sapiensid_hybrid')),source))
                    # Every accepted historical decision for this source is
                    # downgraded. No latest-row lookup may promote it silently.
                    recorded=dict(route='sapiensid_hybrid',source=source,target=target,
                        contract=proof['contract'],reference_policy=proof['reference_policy'],
                        proof_location='identity_merges',nearest_rival=proof['nearest_rival'])
                    db.execute("UPDATE candidates SET payload=json_set(payload,'$.prior_reason',json_extract(payload,'$.reason'),"
                        "'$.reason','hybrid_identity','$.hybrid_merge',json(?),'$.merged_from',person,"
                        "'$.reference_role','attachment','$.reference_selected',json('false')),person=? WHERE person=?",
                        (encoded(recorded),target,source))
                for row in db.execute('SELECT id,scene FROM scans WHERE id IN (SELECT value FROM json_each(?))',(encoded(sorted(scans)),)):
                    enqueue(db,scope,namespace,row['scene'],config,'hybrid_identity_merge')
        # A journal entry is a request for revalidation, never an executable
        # stale plan. Subsequent runs automatically recompute eligible decisions
        # once their selected scope includes every required scan.
        payload=encoded(dict(format=1,scope=scope,namespace=namespace,pending=pending))
        if len(payload.encode())>config.data['sapiensid']['execution']['plan_bytes']:
            raise ResourceLimit('SapiensID pending consolidation plan_bytes budget exceeded.')
        if pending:db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)',(queue_key,payload))
        else:db.execute('DELETE FROM metadata WHERE key=?',(queue_key,))
    result['pending_consolidations']=pending
    return result


def _settled(db, selected, config, key, fingerprint):
    """Require both the final hybrid evidence and the exact body generation."""
    from .body_cache import cached, key as body_key
    from .body_identity import enabled
    from .contact_corroboration import active as auditing
    from .dependencies import version
    from .replay_intervention import controlled
    from .staged_aliases import waiting
    if (not selected or not enabled(config) or controlled() or auditing()
            or not cached(db,selected,config) or waiting(db,selected,config)):
        return None
    return ('hybrid-settled:'+key,
            digest([fingerprint,body_key(selected,config),version(db)]))


def remember_settled(database,selected,config):
    """Record the post-body state only after the selection has stopped expanding."""
    from .replay_intervention import controlled
    if (not selected or controlled() or database.body_rebuild_mode not in ('cold','partial')
            or getattr(database,'hybrid_rebuild_mode',None) not in ('warm','cold','partial')):
        return
    db=database.connection
    marker=_settled(db,selected,config,*signature(db,selected,config))
    if marker:
        db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)',marker)
        db.execute("DELETE FROM metadata WHERE key LIKE 'hybrid-settled:%' AND rowid NOT IN "
                   "(SELECT rowid FROM metadata WHERE key LIKE 'hybrid-settled:%' ORDER BY rowid DESC LIMIT 8)")


def rebuild(database,selected,config,ordinary,results):
    database.hybrid_rebuild_mode='disabled'
    if not selected or not config.data['sapiensid']['enabled']:
        return ordinary()
    db=database.connection
    from .dependencies import read_only
    with stage('Validate hybrid rebuild evidence'), read_only():
        key,before=signature(db,selected,config)
    record=db.execute('SELECT value FROM metadata WHERE key=?',('hybrid-rebuild:'+key,)).fetchone()
    from .replay_intervention import allow, controlled
    reuse = record is not None and record[0]==before
    if not reuse and not controlled():
        marker = _settled(db,selected,config,key,before)
        reuse = marker and db.execute('SELECT 1 FROM metadata WHERE key=? AND value=?',marker).fetchone()
    if not controlled() and reuse:
        database.hybrid_rebuild_mode=database.face_rebuild_mode='warm'
        return results()
    existing={row[0] for row in db.execute('SELECT id FROM people')}
    ordinary()
    births={row[0] for row in db.execute('SELECT id FROM people')}-existing
    with stage('Consolidate hybrid identities'):
        from .hybrid_queries import recover
        from .profiling import file_stage
        if births and allow('hybrid_query'):
            with file_stage('Hybrid recover births', boundary=True):
                recover(database,selected,config,births=births)
        from .replay_intervention import checkpoint
        checkpoint('before_hybrid',db)
        if allow('hybrid_merge'):
            with file_stage('Hybrid merge', boundary=True):
                apply(database,selected,config,compact=True)
        checkpoint('after_hybrid',db)
        if allow('hybrid_query'):
            with file_stage('Hybrid recover remaining', boundary=True):
                recover(database,selected,config)
    from .derived_cache import current
    store=current()
    database.hybrid_rebuild_mode=('partial' if store and store.hits.intersection({'hybrid-nominations','hybrid-pair','hybrid-blocks'})
                                  else 'cold')
    with stage('Checkpoint hybrid identity decisions'):
        _,after=signature(db,selected,config)
        with db:db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)',('hybrid-rebuild:'+key,after))
    return results()
