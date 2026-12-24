"""Typed body evidence shared by offline consumers; never fabricate face rows."""
from .cold_payloads import get as cold_crop
import json
from collections import Counter

from .body_identity import available, enabled, policy, anchor
from .body_observations import contract, coverage
from .database import encoded
from .person_anchor import pixel_gate
from .face_landmark_fallback import body_face_sql


def observation_contract(db, config):
    """The body contract whose observations can participate in identity replay."""
    return contract(config) if enabled(config) and available(db) else None


def observations(db,config,scans):
    active = observation_contract(db, config)
    if active is None:return {}
    return dict(db.execute('SELECT b.id,s.scene FROM body_observations b JOIN scans s ON s.id=b.scan '
        'WHERE b.scan IN (SELECT value FROM json_each(?)) AND b.contract=?',(encoded(list(scans)),active)))


def members(db,config=None,*,ids=None):
    if not available(db) or config is not None and not enabled(config):return {}
    sql = "SELECT observation,person FROM body_members WHERE status='accepted'"
    if ids is None:
        return dict(db.execute(sql))
    return dict(db.execute(sql+' AND observation IN (SELECT value FROM json_each(?))',
                           (encoded(sorted(ids)),)))


def goal_rows(db,config,person):
    if not enabled(config) or not available(db):return []
    rows=[]
    for raw in db.execute('SELECT '+body_face_sql(settings=config.data['sapiensid']['identities'])+',b.id,b.scan,s.scene,b.cue,b.seconds,b.face,b.quality,b.rejected,s.status,m.role '
        "FROM body_members m JOIN body_observations b ON b.id=m.observation JOIN scans s ON s.id=b.scan "
        "WHERE m.person=? AND m.status='accepted' AND b.contract=? "
        "AND NOT EXISTS (SELECT 1 FROM members f WHERE f.observation=b.face AND f.person=m.person) ORDER BY b.id",(person,contract(config))):
        row=dict(raw);strong=row['role']=='anchor' and anchor(row,config.data['sapiensid']['identities'])
        eligible=row['status']=='complete' and row['rejected'] is None
        metadata=json.loads(row['quality'])
        fingerprint=metadata.get('quality',{}).get('pixel_digest')
        if fingerprint:metadata['evidence_pixel_sha256']=fingerprint
        row['quality']=encoded(metadata)
        row.update(evidence_kind='person',reference_authority=strong,
            goal_role='reference' if eligible and strong else 'uncertain',
            sample_role='anchor' if eligible and strong else 'auxiliary' if eligible else 'other',body_state='ready')
        from .person_anchor import body_gate
        gate = body_gate(row,config.data['sapiensid']['identities'])
        row.update(body_role=row['sample_role'], body_reason=gate['reason'],body_anchor_gate=gate)
        rows.append(row)
    return rows


def report(db,config,scans,*,input_counts=None):
    result=input_counts if input_counts is not None else coverage(db,config,scans);counts=Counter();reasons=Counter();identities=[]
    if available(db):
        # Scene reports read the retained data. Solver trials supply their own
        # input counts and must not rescan all body geometry on each trial.
        if input_counts is None:
            from .rejection_summary import counts as rejection_counts
            diagnoses, details = Counter(), Counter()
            for scan in set(scans):
                diagnoses.update(rejection_counts(db, scan, 'body', result['contract'], config, details))
            result.update(rejection_diagnoses=dict(diagnoses), body_rejection_details=dict(details))
        for status, role, reason, amount in db.execute(
                "SELECT m.status,m.role,CASE WHEN json_type(m.proof,'$.reason') IS NULL THEN 'unknown' "
                "ELSE json_extract(m.proof,'$.reason') END,COUNT(*) FROM body_members m "
                "JOIN body_observations b ON b.id=m.observation "
                "WHERE b.scan IN (SELECT value FROM json_each(?)) AND b.contract=? GROUP BY 1,2,3",
                (encoded(list(scans)),contract(config))):
            counts[status] += amount
            counts[role] += amount
            reasons[reason] += amount
        identities=[dict(r) for r in db.execute('SELECT m.person,m.status,COUNT(*) AS observations,'
            "SUM(m.role='anchor') AS anchors,SUM(m.role='auxiliary') AS auxiliary FROM body_members m "
            'JOIN body_observations b ON b.id=m.observation WHERE b.scan IN (SELECT value FROM json_each(?)) '
            'AND b.contract=? GROUP BY m.person,m.status ORDER BY m.person,m.status',(encoded(list(scans)),contract(config)))]
    return dict(result,assignments=dict(counts),reasons=dict(reasons),identities=identities)


def export_members(db,config,person,directory,*,policies=None,crops=None,merges=None):
    return list(iter_export_members(db, config, person, directory, policies=policies, crops=crops, merges=merges))


def iter_export_members(db,config,person,directory,*,policies=None,crops=None,merges=None):
    from . import assignment_explanation
    from .identity_report import _image
    from .person_audit import _draw
    from .alignment_audit import _png
    if not available(db):return
    from . import admission_report, admission_panel
    policies = policies or admission_report.Policies(db,config,person['scope'],person['namespace'])
    invalid=db.execute('SELECT 1 FROM body_members m JOIN body_observations b ON b.id=m.observation '
        'JOIN scans s ON s.id=b.scan WHERE m.person=? AND (s.scope<>? OR s.namespace<>?) LIMIT 1',
        (person['id'],person['scope'],person['namespace'])).fetchone()
    if invalid:raise ValueError('Identity has incompatible retained person evidence.')
    rows=db.execute('SELECT '+body_face_sql(settings=config.data['sapiensid']['identities'])+',b.*,m.role,m.status AS assignment_status,m.policy,m.proof,s.scene,s.status AS scan_status '
        "FROM body_observations b JOIN body_members m ON m.observation=b.id JOIN scans s ON s.id=b.scan "
        "WHERE m.person=? ORDER BY s.scene,b.cue,b.id",(person['id'],))
    for index,row in enumerate(rows,1):
        scene=row['scene'];cue=row['cue']
        if not scene.isascii() or not scene.isdecimal() or int(scene)<=0 or type(cue) is not int or cue<0:
            raise ValueError('Invalid retained body scene/cue identifier.')
        geometry=json.loads(row['geometry']);quality=json.loads(row['quality'])
        name=f'scene-{int(scene)}_cue-{cue:06d}_person-{index:06d}.png'
        def annotate(rgb,path):
            bounds=geometry.get('bounds');points=geometry.get('keypoints')
            if not bounds or not points:return dict(status='missing_person_geometry',file=None)
            left,top,right,bottom=bounds
            if (right-left,bottom-top)!=rgb.size:return dict(status='incompatible_crop_geometry',file=None)
            shifted=[(x-left,y-top) if x>=0 and y>=0 else (-1,-1) for x,y in points]
            target=path.with_name(path.stem+'-annotated.png')
            with rgb.copy() as copy:
                drawn=_draw(copy,(0,0,rgb.width,rgb.height),shifted);_png(copy,target)
            return dict(status='exported',file=target.name,drawn_indices=drawn)
        image=_image(crops.body(row['id']) if row['crop'] is None and crops is not None and crops.client is not None else cold_crop(db,row['crop']),directory/name,annotate=annotate)
        admission=admission_report.person(quality,config,policies,row['contract'],independent=True,
                                          face_evidence=row['anchor_face'],observation=dict(row, geometry=geometry))
        image['thresholds']=admission_panel.export(image,admission,directory,name,
            observation=row['id'],role=row['role'],rejection=row['rejected'])
        proof = json.loads(row['proof'])
        description = assignment_explanation.body(proof, linked_face=row['face'], role=row['role'],
            status=row['assignment_status'], policy=row['policy'], current=row['policy']==policy(config),
            merges=merges or {}, target=person['id'])
        yield dict(explanation=description, observation_id=row['id'],evidence_kind='person',linked_face=row['face'],
            scene_id=scene,scan_id=row['scan'],scan_status=row['scan_status'],cue_index=cue,seconds=row['seconds'],
            contract=row['contract'],contract_matches_current=row['contract']==contract(config),
            quality=quality,geometry=geometry,retained_rejection=row['rejected'],image=image,admission=admission,
            assignment=dict(role=row['role'],status=row['assignment_status']),decision=proof,
            anchor_pixel_gate=pixel_gate(row['quality'],config.data['sapiensid']['identities']),
            anchor_gate=admission['anchor_gate'],
            policy_matches_current=row['policy']==policy(config),
            current_anchor_eligible=(row['assignment_status']=='accepted' and row['role']=='anchor' and
                row['policy']==policy(config) and row['contract']==contract(config) and row['rejected'] is None))
