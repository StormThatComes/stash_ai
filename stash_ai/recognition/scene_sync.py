"""Reversible selected-scene associations; profiles and manual metadata survive."""
import json

from .publication import PendingRecognition, operation_id, perform, before_dispatch, unverified_readd, UNVERIFIED_READD
from .stash import checked_id, checked_token, owns
from .database import encoded
from .progress import tracking


def _inactive(db, scope, scene, person):
    identifier = operation_id(scope, scene, person, 'link')
    row = db.execute('SELECT payload FROM publications WHERE id=?', (identifier,)).fetchone()
    if row:
        payload = json.loads(row['payload'])
        payload['active'] = False
        db.execute('UPDATE publications SET payload=? WHERE id=?', (encoded(payload), identifier))


def reconcile_unlinks(database, client, scope, scene):
    """Do not add links over an unresolved earlier removal, even after retuning."""
    rows = database.connection.execute("SELECT * FROM publications WHERE scope=? AND scene=? AND kind='unlink' "
                                        "AND status IN ('pending','unknown')", (scope, scene)).fetchall()
    if not rows:
        return
    live = {checked_id(p)['id'] for p in client.scene(scene)['performers']}
    with tracking(
        rows,
        'Reconcile pending unlinks',
        unit='operation',
    ) as tracked:
        for row in tracked:
            if row['target'] in live:
                raise PendingRecognition('Earlier scene unlink is unresolved; no blind retry or replacement link.')
            with database.connection:
                database.connection.execute("UPDATE publications SET status='observed',error=NULL WHERE id=?", (row['id'],))
                _inactive(database.connection, scope, scene, row['person'])


def remove_stale_links(database, client, report, scope, scene, wanted, namespace,*,guard=None):
    """REMOVE only journaled application links to freshly verified owned profiles."""
    db, removed = database.connection, 0
    rows = db.execute("SELECT w.*,p.token FROM publications w JOIN people p ON p.id=w.person "
                      "WHERE w.scope=? AND w.scene=? AND w.kind='link' AND p.namespace=? "
                      "AND w.status IN ('confirmed','observed','pending','unknown')", (scope, scene, namespace)).fetchall()
    with tracking(
        rows,
        'Remove stale scene links',
        unit='link',
    ) as tracked:
        for row in tracked:
            if guard:guard()
            payload = json.loads(row['payload'])
            if row['target'] in wanted or not payload.get('managed', True):
                continue
            checked_token(database, row['person'], row['token'])
            previous = db.execute('SELECT target,status,payload FROM publications WHERE id=?',
                                  (operation_id(scope, scene, row['person'], 'unlink'),)).fetchone()
            if not payload.get('active', True):
                if row['status'] not in ('pending', 'unknown') or previous and previous['status'] in ('confirmed', 'observed'):
                    continue
                # Older writers retired absent uncertain ADDs without an unlink.
                # Recover that unresolved ownership, preserving acknowledged removals.
                payload['active'] = True
                with db:
                    db.execute('UPDATE publications SET payload=? WHERE id=?', (encoded(payload), row['id']))
            live = {checked_id(p)['id'] for p in client.scene(scene)['performers']}
            if row['target'] not in live:
                if row['status'] in ('pending', 'unknown'):
                    raise PendingRecognition('Earlier scene ADD is unresolved; retain ownership until its outcome is observed.')
                with db:
                    _inactive(db, scope, scene, row['person'])
                continue
            if unverified_readd(payload, row['target'], previous):
                payload.update(managed=False, ownership_reason=UNVERIFIED_READD)
                with db:
                    db.execute("UPDATE publications SET payload=?,status='observed',error=NULL WHERE id=?",
                               (encoded(payload), row['id']))
                continue
            if row['status'] in ('pending', 'unknown'):
                with db:
                    db.execute("UPDATE publications SET status='observed',error=NULL WHERE id=?", (row['id'],))
            if not owns(client.performer(row['target']), row['token']):
                raise PendingRecognition('Performer ownership changed before stale scene link removal.')
            if previous and previous['status'] in ('pending', 'unknown'):
                raise PendingRecognition('Earlier scene unlink is unresolved; no blind retry.')
            def remove():
                with before_dispatch():
                    if guard:guard()
                    if not owns(client.performer(row['target']), row['token']):
                        raise PendingRecognition('Concurrent performer ownership edit preserved.')
                    if guard:guard()
                acknowledgement = client.remove_scene_person(scene, row['target'])
                checked_id(acknowledgement, scene)
                if row['target'] in {checked_id(p)['id'] for p in acknowledgement['performers']}:
                    raise PendingRecognition('Scene unlink acknowledgement still contains performer.')
                if row['target'] in {checked_id(p)['id'] for p in client.scene(scene)['performers']}:
                    raise PendingRecognition('Scene unlink was not confirmed by a fresh read.')
            perform(database, client, report, scope=scope, scene=scene, person=row['person'], kind='unlink', target=row['target'],
                    payload={'performer': row['target'], 'input_contract': 'bulk-scene-remove-ids-v1'},
                    precondition={'token': row['token'], 'performers': sorted(live)}, callback=remove,
                    on_confirm=lambda: _inactive(db, scope, scene, row['person']))
            removed += 1
    return removed


def reconcile_legacy_merges(database, client, scope, scenes):
    """Observe uncertain old destructive merges before assigning their profiles."""
    from .merge_publication import _reconcile
    from .identity_merges import canonical
    selected = set(scenes)
    with tracking(
        database.connection.execute("SELECT * FROM publications WHERE scope=? AND kind='merge' "
                                            "AND status IN ('pending','unknown')", (scope,)).fetchall(),
        'Reconcile legacy merges',
        unit='operation',
        total=lambda: database.connection.execute(
            "SELECT COUNT(*) FROM publications WHERE scope=? AND kind='merge' AND status IN "
            "('pending','unknown')",
            (scope,),
        ).fetchone()[0],
    ) as tracked:
        for row in tracked:
            root = canonical(database.connection, row['person'])
            involved = database.connection.execute('SELECT DISTINCT s.scene FROM scans s JOIN observations o ON o.scan=s.id '
                'JOIN members m ON m.observation=o.id WHERE m.person=? AND s.scope=?',
                (root, scope)).fetchall()
            if not any(r[0] in selected for r in involved):
                continue
            _reconcile(database, client, row)
            with database.connection:
                database.connection.execute("UPDATE identity_merges SET status='observed' WHERE source=?", (row['person'],))



def remove_other_model_links(database, client, report, scope, scene, wanted, namespace,*,guard=None):
    """Remove only verified recognition profiles of other models in this scene.

    Unlike same-model stale-link cleanup, an old-model association is removed
    even if it was attached manually: the selected scene must show at most the
    active model's recognition identities. Ordinary, unowned performers survive.
    """
    db = database.connection
    # Two ranges skip every row of the active namespace, even when the
    # installation has never switched models. Keep unbound profiles out.
    if not db.execute('SELECT 1 FROM people WHERE scope=? AND namespace<? AND performer IS NOT NULL '
                      'UNION ALL SELECT 1 FROM people WHERE scope=? AND namespace>? AND performer IS NOT NULL LIMIT 1',
                      (scope, namespace, scope, namespace)).fetchone():
        return 0
    live = {checked_id(p)['id'] for p in client.scene(scene)['performers']}
    if not live:
        return 0
    rows = db.execute(
        'SELECT id,performer,token,namespace FROM people '
        'WHERE scope=? AND namespace<>? AND performer IN '
        '(SELECT value FROM json_each(?)) ORDER BY created,id',
        (scope, namespace, encoded(sorted(live)))).fetchall()
    groups = {}
    for row in rows:
        groups.setdefault(row['performer'], []).append(row)
    removed = 0
    with tracking(groups.items(), 'Detach identities from other face models', unit='performer') as tracked:
        for performer, bindings in tracked:
            if guard:guard()
            if performer in wanted:
                raise PendingRecognition('Different recognition models are bound to the same Stash performer.')
            for row in bindings:
                checked_token(database, row['id'], row['token'])
            current = client.performer(performer)
            if any(not owns(current, row['token']) for row in bindings):
                raise PendingRecognition('Other-model performer ownership changed; scene preserved.')
            first = bindings[0]
            identifier = operation_id(scope, scene, first['id'], 'unlink')
            previous = db.execute('SELECT status FROM publications WHERE id=?', (identifier,)).fetchone()
            if previous and previous['status'] in ('pending', 'unknown'):
                raise PendingRecognition('Earlier other-model unlink is unresolved; no blind retry.')

            def remove():
                with before_dispatch():
                    if guard:guard()
                    refreshed = client.performer(performer)
                    if any(not owns(refreshed, row['token']) for row in bindings):
                        raise PendingRecognition('Other-model performer ownership changed before unlink.')
                    associated = {checked_id(p)['id'] for p in client.scene(scene)['performers']}
                    if performer not in associated:
                        raise PendingRecognition('Other-model link changed before unlink; retry with a fresh run.')
                    if guard:guard()
                acknowledged = client.remove_scene_person(scene, performer)
                checked_id(acknowledged, scene)
                if performer in {checked_id(p)['id'] for p in acknowledged['performers']}:
                    raise PendingRecognition('Stash did not acknowledge other-model disassociation.')
                if performer in {checked_id(p)['id'] for p in client.scene(scene)['performers']}:
                    raise PendingRecognition('Other-model disassociation was not confirmed by a fresh read.')
            def retire_links():
                for row in bindings:
                    _inactive(db, scope, scene, row['id'])
            perform(database, client, report, scope=scope, scene=scene, person=first['id'],
                    kind='unlink', target=performer,
                    payload={'performer': performer, 'input_contract': 'bulk-scene-remove-ids-v1',
                             'reason': 'other_recognition_model'},
                    precondition={'tokens': [row['token'] for row in bindings],
                                  'namespace': namespace, 'performers': sorted(live)}, callback=remove,
                    on_confirm=retire_links)
            removed += 1
    return removed
