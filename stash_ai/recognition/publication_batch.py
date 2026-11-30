"""Batch network work while retaining one durable journal per relationship."""
from .identity_merges import canonical
from .publication import (ensure_person, publish_person, PendingRecognition,
                          prepare_link, record_operation, confirm_add, before_dispatch)
from .stash import checked_id,checked_token,owns


def _rows(database,scope,people):
    rows={}
    for person in people:
        row=database.connection.execute('SELECT * FROM people WHERE id=? AND scope=?',(person,scope)).fetchone()
        if row is None or canonical(database.connection,person)!=person:
            raise PendingRecognition('Missing or merged identity cannot be published.')
        checked_token(database,person,row['token']);rows[person]=row
    return rows


def _read(client,identifiers):
    method=getattr(client,'performers',None)
    return method(identifiers) if callable(method) else {i:client.performer(i) for i in identifiers}


def _owned(row,live):
    if isinstance(live,BaseException):raise live
    if not owns(live,row['token']):
        raise PendingRecognition('Stored performer ownership changed; no duplicate profile was created.')
    return checked_id(live,row['performer'])['id']


def ensure_people(database,client,report,scope,scene,people,*,guard=None,progress=None):
    if guard:guard()
    rows=_rows(database,scope,people)
    existing=_read(client,[r['performer'] for r in rows.values() if r['performer']])
    targets={}
    for person,row in rows.items():
        targets[person]=(_owned(row,existing.get(row['performer'])) if row['performer'] else
            ensure_person(database,client,report,scope,scene,person,guard=guard))
        if progress:progress()
    return targets


def _missing(db, client, scope, scene, targets, existing, *, previously_absent=False):
    missing = []
    unresolved = None
    with db:
        for person, performer in targets:
            try:
                status, payload, precondition = prepare_link(db, client, scope, scene, person, performer,
                                                            existing, previously_absent=previously_absent)
            except PendingRecognition as error:
                unresolved = error
                continue
            operation = dict(scope=scope, scene=scene, person=person, kind='link', target=performer,
                             payload=payload, precondition=precondition)
            if status == 'observed':
                record_operation(db, **operation, status=status)
            else:
                missing.append(operation)
    if unresolved is not None:
        raise unresolved
    return missing


def publish_people(database,client,report,scope,scene,targets,*,guard=None):
    method=getattr(client,'add_scene_people',None)
    if not callable(method):
        for person in targets:
            publish_person(database,client,report,scope,scene,person,reconcile_merges=False,guard=guard)
        return
    if not targets:return
    if guard:guard()
    db=database.connection;rows=_rows(database,scope,targets)
    # Revalidate ownership immediately before this scene's ADD, including
    # already-linked profiles. Never share these snapshots across scenes.
    live=_read(client,list(targets.values()))
    for person,performer in targets.items():
        if rows[person]['performer']!=performer or _owned(rows[person],live.get(performer))!=performer:
            raise PendingRecognition('Recognition performer binding changed before publication.')
    def linked():
        return {checked_id(item)['id'] for item in client.scene(scene)['performers']}
    missing = _missing(db, client, scope, scene, targets.items(), linked())
    # Bound each remote write and its recovery group independently.
    for start in range(0,len(missing),32):
        batch=missing[start:start+32]
        if guard:guard()
        if start:
            pairs = [(entry['person'], entry['target']) for entry in batch]
            current=_rows(database,scope,[person for person,_ in pairs])
            refreshed=_read(client,[performer for _,performer in pairs])
            for person,performer in pairs:
                if current[person]['performer']!=performer or _owned(current[person],refreshed.get(performer))!=performer:
                    raise PendingRecognition('Recognition performer binding changed between publication batches.')
            batch = _missing(db, client, scope, scene, pairs, linked(), previously_absent=True)
            if not batch:
                continue
        with db:
            identifiers = [record_operation(db, **entry) for entry in batch]
        performers = [entry['target'] for entry in batch]
        from stash_ai.runtime.mutations import write
        try:
            def dispatch():
                with before_dispatch():
                    if guard:guard()
                return method(scene, performers)
            write(report,'recognition_link_batch',dispatch)
        except BaseException as error:
            from .diagnostics import message
            from stash_ai.runtime.cleanup import cleanup
            status='failed' if getattr(error,'write_outcome',None)=='failed' else 'unknown'
            def record():
                with db:db.executemany('UPDATE publications SET status=?,error=? WHERE id=?',
                    [(status,message(error,getattr(client,'api_key',''))[:1000],i) for i in identifiers])
            cleanup([('record recognition batch outcome',record)])
            raise
        with db:
            db.executemany("UPDATE publications SET status='confirmed',error=NULL WHERE id=?",[(i,) for i in identifiers])
            for entry in batch:
                confirm_add(db, scope, scene, entry['person'], entry['target'], entry['payload']['add_attempt'])
        if not set(performers) <= linked():
            raise PendingRecognition('Scene links disappeared after acknowledgement; rerun to reconcile.')
