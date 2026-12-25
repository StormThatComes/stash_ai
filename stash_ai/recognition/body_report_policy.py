"""Path-free configuration companions and distinct membership counts."""
from .fragmentation_records import settings


def profile(config):
    data = config.data if hasattr(config,'data') else config
    values = {k.removeprefix('sapiensid.'):v for k,v in settings(data).items()
              if k.startswith('sapiensid.') and v is not None
              and (k.startswith('sapiensid.model.') or 'kim' in k or 'mask' in k
                   or 'anchor' in k or k.endswith(('backend','detector','match_threshold','presence_threshold',
                                                   'visibility_threshold','keypoint_score_threshold','min_support')))}
    pose=data.get('sapiensid',{}).get('pose',{})
    if pose.get('pmpose_variant') in ('b','l','h'):
        values['pose.pmpose_variant']=pose['pmpose_variant']
    return values


def retained(db,config,scope,namespace,people):
    from .admission_report import Policies
    from .body_identity import available
    from .database import encoded
    if not available(db) or not people:
        return []
    resolver=Policies(db,config,scope,namespace)
    out=[]
    for contract,n in db.execute(
            "SELECT b.contract,count(*) FROM body_members m JOIN body_observations b ON b.id=m.observation "
            "WHERE m.status='accepted' AND m.person IN (SELECT value FROM json_each(?)) GROUP BY b.contract "
            "ORDER BY b.contract",(encoded(list(people)),)):
        candidate,source=resolver.resolve('body',contract)
        # A collection contract cannot certify historical identity thresholds.
        snapshot=None
        if source.endswith('_hash_verified'):
            snapshot={k:v for k,v in profile(candidate).items() if k.startswith(('model.','pose.','collection.'))}
        out.append(dict(contract=contract,observations=n,source=source,collection=snapshot))
    return out


def membership_counts(faces,body):
    face_ids={r['identity_id'] for r in faces}
    accepted=[r for r in body['identities'] if r['status']=='accepted' and r['person'] is not None]
    body_ids={r['person'] for r in accepted}
    return dict(face=dict(assigned=sum(r['observations'] for r in faces),identities=len(face_ids)),
                body=dict(assigned=sum(r['observations'] for r in accepted),identities=len(body_ids)),
                unique_identities=len(face_ids|body_ids), shared_identities=len(face_ids&body_ids),
                list_scope='Top-level identities and decisions describe faces. See independent_person for bodies.')
