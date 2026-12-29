"""Retained identities with obsolete inputs are unknown rivals, never absent ones."""
from .body_observations import compatible_contracts
from .database import encoded
from .reference_roles import global_body_anchor_sql
from .scan_heads import predicate as current_scan


def protect(db,config,scope,namespace,result,*,compatible=None):
    if compatible is None:
        compatible = compatible_contracts(config, db=db)
    pending=[r[0] for r in db.execute('SELECT DISTINCT s.scene FROM body_observations b '
        'JOIN body_members m ON m.observation=b.id JOIN scans s ON s.id=b.scan '
        "WHERE s.scope=? AND s.namespace=? AND s.status='complete' AND m.person IS NOT NULL "
        "AND m.status IN ('accepted','provisional') AND "+global_body_anchor_sql()+" AND b.rejected IS NULL "
        'AND b.contract NOT IN (SELECT value FROM json_each(?)) AND '+current_scan()+
        ' ORDER BY CAST(s.scene AS INTEGER),s.scene',(scope,namespace,encoded(compatible)))]
    if pending:
        result['incompatible_body_reference_scenes']=pending
        from .reference_gap_scope import MissingReferences
        MissingReferences(db,scope,namespace,pending,incompatible=compatible).protect(
            result,'incompatible_body_reference_contract')
    return result
