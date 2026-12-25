"""Cross-check a crowded crop against its own unshared foreground."""
import base64

import numpy as np

from .models import body_embedding
from .profiling import pipeline_count, pipeline_timing


def interior(person, people, masks, points):
    source = masks.get(id(person))
    if source is None:
        return None
    own, area = source
    mask = own.copy()
    l,t,r,b = person['bounds']
    for other in people:
        if other is person or masks.get(id(other)) is None:
            continue
        x,y,u,v = other['bounds']
        a,c,d,e = max(l,x),max(t,y),min(r,u),min(b,v)
        if a<d and c<e:
            mask[c-t:e-t,a-l:d-l] &= ~masks[id(other)][0][c-y:e-y,a-x:d-x]
    # Remove the uncertain silhouette boundary, keeping only supported interiors.
    margin = max(1,min(mask.shape)//50)
    core = np.zeros_like(mask)
    m = margin
    core[m:-m,m:-m] = (mask[m:-m,m:-m] & mask[:-2*m,m:-m] & mask[2*m:,m:-m]
                         & mask[m:-m,:-2*m] & mask[m:-m,2*m:])
    if core.sum() < .25*area:
        return None
    if sum(x>=0 and y>=0 and core[int(y),int(x)] for x,y in
           (points[j] for j in (5,6,11,12)))<2:
        return None
    return base64.b64encode(np.packbits(core).tobytes()).decode('ascii')


def prepare(mode, model, image, value, person, people, masks, metadata, resize, *, queue=None):
    q = metadata['quality']
    if mode=='off' or value is None:
        return
    separated = (person.get('pose_refinement', {}).get('separated') and len(people)>1
                 and masks.get(id(person)) is not None and not q.get('query_only'))
    extra = mode=='audit' and (separated or metadata.get('_separated_probe') or q.get('query_only') or q.get('contact_face_evidence')
            or not any(min(p) >= 0 for p in value[1][:3]))
    paired = mode == 'paired_contact'
    if paired and (len(people) < 2 or masks.get(id(person)) is None):
        return
    if (not paired and not extra and (q.get('query_only') or
            not (max(q.get('box_overlap',0),q.get('overlap',0))>=.25
                 or q.get('expected_people',0)>len(people) or q.get('merged_pose_risk')))):
        return
    from .person_geometry import encoder_crop
    from .sapiensid_v1 import prepare_person_input
    bounds, points, *_ = value
    mask = (person.get('pose_refinement',{}).get('overlap_mask') if paired else
            interior(person,people,masks,points))
    q['foreground_probe'] = dict(mode=mode, status='unavailable', extra_calls=0)
    if (mode == 'audit' or paired) and q.get('embedding_foreground') == 'masked':
        mask = None  # The retained input already supplies the masked side.
    elif not mask:
        return
    if paired:
        from hashlib import sha256
        quality_mask = masks[id(person)][0]
        q['foreground_probe'].update(source=q['embedding_foreground'],
             alternate='full' if mask is None else 'validated_mask',
             mask_digest=sha256(np.packbits(quality_mask).tobytes()).hexdigest())
    if mode == 'audit':
        q['foreground_probe'].update(source=q.get('embedding_foreground'),
            alternate='full' if mask is None else 'unshared_interior', separated=bool(separated))
    # Keep ordinary inputs in the original batches, including in audit mode.
    with pipeline_timing('body_foreground_probe'), encoder_crop(image,bounds,mask) as crop:
        prepared = prepare_person_input(crop,points,resize)
        if queue is not None and (paired or mode == 'audit' or
                getattr(getattr(queue, '__self__', None), 'deferred', None) is not None):
            metadata['_pending_probe'] = queue(prepared)
            return
        [vector] = model.embed_inputs([prepared])
        metadata['_probe'] = body_embedding(vector)
    pipeline_count('body_foreground_probe_calls')
    q['foreground_probe']['extra_calls'] = 1


def resolve(records):
    """Compare self and other measured bodies in this cue. Keep the alternate input out of public metadata."""
    for oid,meta,original,_ in records:
        vector = meta.pop('_probe',None)
        if vector is None:
            continue
        q = meta['quality']
        proof = q['foreground_probe']
        if proof['mode']=='audit':
            from .owner_probe import remember
            remember(oid, body_embedding(original), vector)
        if proof['mode'] in ('audit','paired_contact'):
            meta['_paired_input'] = vector.astype('<f4', copy=False).tobytes()
        score = float(vector @ body_embedding(original))
        rival = max((float(vector @ body_embedding(v)) for _,other,v,_ in records
                     if other is not meta and v is not None and '_body' in other),default=None)
        reason = ('rival' if rival is not None and rival>=score else
                  'inconsistent' if score<.5 else 'consistent')
        proof.update(status=reason, self_score=score, rival_score=rival)
        if proof['mode']=='enforce' and reason!='consistent':
            q.update(query_only=True,query_only_reason='foreground_probe_'+reason)
