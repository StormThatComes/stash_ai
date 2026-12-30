"""Selected and linked geometry on preview copies; no inference or pixel writes."""
from contextlib import closing
import json
import math
import zlib

from PIL import Image, ImageDraw

from .body_observations import available, contract as body_contract
from .person_signal import contract as person_contract
from .inspection_contact import contact_geometry, draw_contact, draw_mask_probes

DEFAULT_LAYERS = dict(face_boxes=True, body_boxes=True, landmarks=True, keypoints=True,
                      skeleton=True, masks=False, contact_landmarks=True, contact_mask_probes=False)
COLORS = {'face': (255, 220, 0), 'body': (80, 230, 120)}
SKELETON = ((0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),
            (5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16))


def _json(value, default):
    try:
        result = json.loads(value)
        return result if isinstance(result, type(default)) else default
    except (ValueError, TypeError):
        return default


def _unique(rows, current):
    # The query orders the current contract first. Never combine different poses
    # from historical detector contracts into one seemingly measured skeleton.
    if len(rows) == 1 or len(rows) > 1 and rows[0]['contract'] == current and rows[1]['contract'] != current:
        return rows[0]
    return None


def read(db, config, selector, kind, address):
    table = 'observations' if kind == 'face' else 'body_observations'
    columns = 'o.scan,o.cue,o.geometry,o.quality' + (',o.face' if kind == 'body' else '')
    row = db.execute(f'SELECT {columns} FROM {table} o JOIN scans s ON s.id=o.scan '
        'WHERE o.id=? AND s.scope=? AND s.namespace=?', (address, selector['scope'], selector['namespace'])).fetchone()
    if row is None:
        return dict(bounds=None, shapes=[], notes=['Geometry unavailable in this scope and model.'])
    quality = _json(row['quality'], {})
    notes, shapes = [], []
    contact = None
    if kind == 'face':
        face = _json(row['geometry'], [])
        shapes.append(dict(kind='face', selected=True, geometry=face))
        bounds = quality.get('crop_bounds')
        rows = []
        current = body_contract(config)
        if available(db):
            rows = db.execute('SELECT id,geometry,contract, '
                "json_extract(quality,'$.quality.contact_face_evidence') AS contact FROM body_observations "
                'WHERE face=? AND scan=? AND cue=? '
                'ORDER BY (contract=?) DESC,id LIMIT 2', (address,row['scan'],row['cue'],current)).fetchall()
        linked = _unique(rows, current)
        if linked is not None:
            body = _json(linked['geometry'], {})
            shapes.append(dict(kind='body', id=linked['id'], selected=False, geometry=body))
            contact = contact_geometry(_json(linked['contact'], {}), address, face, body, body_id=linked['id'])
        elif not rows and db.execute("SELECT 1 FROM sqlite_master WHERE name='person_evidence'").fetchone():
            current = person_contract(config)
            rows = db.execute('SELECT metadata,contract FROM person_evidence WHERE observation=? '
                'ORDER BY (contract=?) DESC,contract LIMIT 2', (address,current)).fetchall()
            linked = _unique(rows, current)
            if linked is not None:
                shapes.append(dict(kind='body', selected=False, geometry=_json(linked['metadata'], {}).get('person') or {}))
        if linked is not None and linked['contract'] != current:
            notes.append('Linked pose uses a historical collection contract.')
        if rows and linked is None:
            notes.append('Ambiguous linked pose contracts; pose overlay omitted.')
    else:
        body = _json(row['geometry'], {})
        bounds = body.get('bounds')
        counts = (body.get('pose_refinement') or {}).get('prompt_rejections')
        if counts:
            notes.append('SAM core exclusions: ' + ', '.join(f'{key} {value}' for key,value in counts.items()))
        if (body.get('pose_refinement') or {}).get('rf_torso_crop_blocker') == 'rival_limb':
            notes.append('RF torso crop withheld · rival limb at a missing torso joint')
        if crop := (body.get('pose_refinement') or {}).get('rf_torso_crop'):
            notes.append(f"RF torso crop · recovered after {crop.get('prior')}")
        pose = (body.get('pose_refinement') or {}).get('rf_pose') or {}
        if anatomy := (body.get('pose_refinement') or {}).get('rf_mesh_anatomy'):
            from .rf_mesh_anatomy import describe
            notes.append(describe(anatomy))
        if isinstance(event := pose.get('pose_ownership'), dict):
            from .pose_anchor_rules import POINTS
            shared = event.get('shared', ())
            if isinstance(shared, list) and all(type(k) is int and 0 <= k < 17 for k in shared):
                distances = event.get('distances_px', [])
                values = [POINTS[k] for k in shared]
                if _numbers(distances, len(shared)):
                    values = [f'{name} {d:.1f}px' for name, d in zip(values, distances)]
                notes.append(f"Pose conflict with D{event.get('peer_index')} · " + ', '.join(values))
            labels = [str(event[k]) for k in ('result', 'source', 'retry_reason') if event.get(k)]
            if event.get('face_anchor'):
                labels.append('face confirmed')
            if event.get('rtmo') and event['rtmo'] != 'disabled':
                labels.append('RTMO ' + str(event['rtmo']))
            if body['pose_refinement'].get('pose_ownership_blocked'):
                labels.append('body embedding withheld')
            notes.append('Pose ownership · ' + ' · '.join(labels))
        if pose.get('wrist_crop_angle') in (90, 270):
            notes.append(f"RF wrist contact · local crop at {pose['wrist_crop_angle']}°")
            if pose.get('withheld_ankle') in (15, 16):
                from .pose_anchor_rules import POINTS
                notes.append('Disputed joint excluded · ' + POINTS[pose['withheld_ankle']])
        if type(pose.get('composite_query')) is int:
            notes.append(f"Excluded composite RF query {pose['composite_query']} from initial assignment")
        if type(pose.get('unassigned_query')) is int:
            notes.append(f"Additional RF instance · query {pose['unassigned_query']}")
        if type(pose.get('remeasured_head_roll')) is int:
            notes.append(f"Remeasured head on exclusive mask · {pose['remeasured_head_roll']}°")
        if pose.get('remeasured_shoulder') in (5, 6):
            from .pose_anchor_rules import POINTS
            notes.append('Remeasured on exclusive RF foreground · ' + POINTS[pose['remeasured_shoulder']])
        if pose.get('contact_split') == 'exclusive_pose':
            notes.append('Two poses measured on exclusive RF foreground')
            if excluded := (body.get('pose_refinement') or {}).get('rf_exclusive_peers'):
                notes.append(f'Excluded shared mask pixels · {len(excluded)} RF peers')
        if pose.get('disputed_torso'):
            from .pose_anchor_rules import POINTS
            names = [POINTS[k] for k in pose['disputed_torso'] if type(k) is int and k in (5, 6, 11, 12)]
            notes.append('Excluded torso prompts on another person · ' + ', '.join(names))
        if pose.get('opposing_prompts_removed'):
            notes.append(f"Excluded opposing prompts · {pose['opposing_prompts_removed']}")
        body_shape = dict(kind='body', id=address, selected=True, geometry=body)
        review = (quality.get('quality') or {}).get('contact_review') or {}
        if isinstance(review, dict) and isinstance(review.get('peer_only_joints'),list):
            body_shape['peer_only_joints'] = review['peer_only_joints']
        shapes.append(body_shape)
        face = db.execute('SELECT id,geometry,quality,rejected FROM observations WHERE id=? AND scan=? AND cue=?',
                          (row['face'],row['scan'],row['cue'])).fetchone()
        if face is not None:
            from .face_landmark_fallback import retained_body_face, needed
            settings = config.data['sapiensid']['identities']
            if needed(settings):
                from .person_anchor import anchor_gate
                gate = anchor_gate(quality, settings, face_evidence=retained_body_face(db, address, settings))
                proof = gate['keypoint_rules'].get('face_landmark_fallback', {})
                body_shape['rule_landmarks'] = proof.get('recovered', [])
            face_geometry = _json(face['geometry'], [])
            shapes.append(dict(kind='face', selected=False, geometry=face_geometry))
            proof = quality.get('quality', {}).get('contact_face_evidence')
            contact = contact_geometry(proof, face['id'], face_geometry, body, body_id=address)
    return dict(bounds=bounds, shapes=shapes, notes=notes, contact_landmarks=contact)


def _numbers(value, count):
    return isinstance(value, (list,tuple)) and len(value) == count and all(
        type(v) in (int,float) and math.isfinite(v) for v in value)


def _read_masks(database, shapes):
    from .inspection_runtime import open_readonly
    ids = [shape['id'] for shape in shapes if shape['kind'] == 'body' and shape.get('id')]
    if database is None or not ids:
        return {}
    with closing(open_readonly(database)) as db:
        masks_available = db.execute('PRAGMA user_version').fetchone()[0] >= 18
        payload = 'm.mask' if masks_available else 'NULL'
        join = 'LEFT JOIN body_quality_masks m ON m.observation=b.id' if masks_available else ''
        rows = db.execute(f"SELECT b.id, {payload}, json_extract(b.quality,'$.quality.sharpness_method'), "
                          f"json_extract(b.quality,'$.mask_replay') FROM body_observations b {join} "
                          "WHERE b.id IN (SELECT value FROM json_each(?))", (json.dumps(ids),))
        return {address: (mask, method, replay) for address, mask, method, replay in rows}


def paste_body_mask(image, payload, bounds, viewport):
    """Tint a preview in place. Return whether pixels were covered, or None for invalid input."""
    from .retained_body_masks import mask_image
    if not _numbers(bounds, 4) or not _numbers(viewport, 4):
        return None
    x, y, right, bottom = bounds
    left, top, end_x, end_y = viewport
    if not (0 <= left < end_x and 0 <= top < end_y and x < right and y < bottom):
        return None
    if max(x, left) >= min(right, end_x) or max(y, top) >= min(bottom, end_y):
        return False
    transform = ((end_x-left)/image.width, 0, left-x, 0, (end_y-top)/image.height, top-y)
    try:
        with mask_image(payload, round(right-x), round(bottom-y)) as mask:
            with mask.transform(image.size, Image.Transform.AFFINE, transform) as alpha:
                if alpha.getbbox() is None:
                    return False
                image.paste(COLORS['body'], (0, 0, *image.size), alpha)
    except (ValueError, TypeError, OverflowError, zlib.error):
        return None
    return True


def _draw_mask(image, data, record, viewport):
    payload, method, replay = record
    if payload is None:
        if method == 'unavailable':
            refinement = data.get('pose_refinement') or {}
            reason = 'mask_conflict' if refinement.get('mask_conflict') else refinement.get('reason')
            return 'No quality mask' + (f' ({reason})' if reason else '')
        if replay == 'measurement_mismatch':
            return 'Mask not retained · SAM replay differed from the recorded measurement'
        if method == 'sam_mask' and (data.get('pose_refinement') or {}).get('prompt_points'):
            return 'Mask not retained · rerun recognition for this scene with storage.retain_body_masks enabled'
        return 'Mask not retained'
    if paste_body_mask(image, payload, data['bounds'], viewport) is None:
        return 'Stored mask unreadable'
    return 'Replayed quality mask' if replay == 'verified' else 'Recorded quality mask'


def render(image, geometry, layers=None, *, database=None):
    """Return an annotated copy and a caption; source bounds must be known."""
    if image is None:
        return image, ''
    bounds = geometry.get('bounds')
    if not _numbers(bounds,4) or not (0 <= bounds[0] < bounds[2] and 0 <= bounds[1] < bounds[3]):
        return image, 'Geometry unavailable: source crop bounds missing or invalid.'
    left, top, right, bottom = bounds
    layers = DEFAULT_LAYERS if layers is None else layers
    sx, sy = image.width/(right-left), image.height/(bottom-top)
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    contact = geometry.get('contact_landmarks') or {}
    probe_body = contact.get('mask_body') if layers.get('contact_mask_probes') else None
    mask_shapes = [s for s in geometry['shapes'] if layers.get('masks') or (probe_body and s.get('id') == probe_body)]
    masks = _read_masks(database, mask_shapes) if mask_shapes else {}
    shown = []
    # Smaller face markers on top of larger pose markers keep coincident points
    # distinguishable. Selection is indicated by box width and caption.
    for shape in sorted(geometry['shapes'], key=lambda s: (s['kind'] == 'face', s['selected'])):
        kind, data = shape['kind'], shape['geometry']
        if kind == 'face':
            if not isinstance(data,list) or len(data) < 4 or not _numbers(data[:4],4) or min(data[2:4]) <= 0:
                continue
            x,y,w,h = data[:4]
            box, points = [x,y,x+w,y+h], [data[i:i+2] for i in range(4,min(14,len(data)),2)]
        else:
            if not isinstance(data,dict):
                continue
            box, points = data.get('bounds'), data.get('keypoints') or []
            if not isinstance(points,(list,tuple)) or len(points) != 17:
                points = []
        if not _numbers(box,4) or not (box[0] < box[2] and box[1] < box[3]):
            continue
        clipped = (max(left,box[0]),max(top,box[1]),min(right,box[2]),min(bottom,box[3]))
        if clipped[0] >= clipped[2] or clipped[1] >= clipped[3]:
            continue
        mapped = [((p[0]-left)*sx,(p[1]-top)*sy) if _numbers(p,2) and
                  left <= p[0] < right and top <= p[1] < bottom else None for p in points]
        color = COLORS[kind]
        if shape.get('context') and not shape['selected']:color=tuple(c//2 for c in color)
        mask_label = ''
        if kind == 'face' and points == [[-1., -1.]] * 5:
            mask_label = ' · landmarks unavailable'
        if kind == 'body' and (layers.get('masks') or (probe_body and shape.get('id') == probe_body)):
            mask_label = ' · ' + _draw_mask(annotated, data, masks.get(shape.get('id'), (None, None, None)), bounds)
        if kind == 'body' and len(mapped) == 17 and layers.get('skeleton'):
            for a,b in SKELETON:
                if mapped[a] is not None and mapped[b] is not None:
                    draw.line((mapped[a],mapped[b]), fill=color, width=1)
        if layers.get('face_boxes' if kind=='face' else 'body_boxes'):
            draw.rectangle((min(image.width-1,max(0,(clipped[0]-left)*sx)),min(image.height-1,max(0,(clipped[1]-top)*sy)),
                        min(image.width-1,(clipped[2]-left)*sx),min(image.height-1,(clipped[3]-top)*sy)),
                       outline=color, width=2 if shape['selected'] else 1)
        for point in mapped if layers.get('landmarks' if kind=='face' else 'keypoints') else ():
            if point is not None:
                x,y = point
                radius = 2 if kind == 'face' else 3
                draw.ellipse((x-radius,y-radius,x+radius,y+radius), fill=color)
        borrowed = []
        if kind == 'body' and layers.get('keypoints'):
            contested = []
            event = ((data.get('pose_refinement') or {}).get('rf_pose') or {}).get('pose_ownership')
            if isinstance(event, dict) and event.get('withheld') and isinstance(event.get('pixels'), list):
                for pixel in event['pixels'][:17]:
                    if _numbers(pixel, 2) and left <= pixel[0] < right and top <= pixel[1] < bottom:
                        x, y = (pixel[0]-left)*sx, (pixel[1]-top)*sy
                        draw.line((x-4,y-4,x+4,y+4), fill=(255,80,40), width=2)
                        draw.line((x-4,y+4,x+4,y-4), fill=(255,80,40), width=2)
                shown.append('Withheld pose joints (red crosses)')
            for index in shape.get('peer_only_joints', ()):
                if type(index) is int and 0 <= index < min(17,len(mapped)) and mapped[index] is not None:
                    from .pose_anchor_rules import POINTS
                    x,y = mapped[index]
                    draw.ellipse((x-6,y-6,x+6,y+6), outline=(255,48,124), width=2)
                    contested.append(POINTS[index])
            if contested:
                shown.append('Only inside peer mask (pink rings) · ' + ', '.join(contested))
            for item in shape.get('rule_landmarks', ()):
                p = item['coordinates']
                if _numbers(p, 2) and left <= p[0] < right and top <= p[1] < bottom:
                    x, y = (p[0]-left)*sx, (p[1]-top)*sy
                    draw.rectangle((x-4,y-4,x+4,y+4), outline=(255,140,0), width=2)
                    borrowed.append(item['point'])
        if borrowed:
            shown.append('Regional rules: '+', '.join(borrowed)+' from face detector (orange squares)')
        shown.append(f"{'Selected' if shape['selected'] else ('Context' if shape.get('context') else 'Linked')} {kind}: {'yellow' if kind=='face' else 'green'} ({sum(p is not None for p in mapped)} points)" + mask_label)
    if layers.get('contact_landmarks') and geometry.get('contact_landmarks'):
        shown.append(draw_contact(draw, geometry['contact_landmarks'], bounds, sx, sy))
    if probe_body:
        if contact.get('mask_probes'):
            shown.append(draw_mask_probes(draw, contact['mask_probes'], bounds, sx, sy))
        else:
            shown.append('Contact mask probe locations unavailable · rerun recognition for this scene')
    caption = '; '.join(shown) if shown else 'No retained geometry intersects this crop.'
    if layers.get('masks') and not any(s['kind'] == 'body' for s in geometry['shapes']):
        caption += ' · No linked body mask in this view.'
    return annotated, caption + ((' · '+' '.join(geometry['notes'])) if geometry['notes'] else '')


def point_info(geometry,size,x,y):
    from .pose_anchor_rules import POINTS
    bounds=geometry.get('bounds')
    if not _numbers(bounds,4) or bounds[2]<=bounds[0] or bounds[3]<=bounds[1]:return ''
    sx,sy=size[0]/(bounds[2]-bounds[0]),size[1]/(bounds[3]-bounds[1])
    found=[]
    for shape in geometry['shapes']:
        data=shape['geometry'];face=shape['kind']=='face'
        if face and not isinstance(data,list) or not face and not isinstance(data,dict):continue
        points=[data[i:i+2] for i in range(4,min(14,len(data)),2)] if face else data.get('keypoints') or []
        for item in shape.get('rule_landmarks', ()):
            p = item['coordinates']
            if not _numbers(p, 2) or min(p) < 0:
                continue
            d=((p[0]-bounds[0])*sx-x)**2+((p[1]-bounds[1])*sy-y)**2
            if d <= 64:
                found.append((d-1e-6, f"{item['point']} · face_detector fallback · regional rules only · "
                              f"source ({p[0]:g}, {p[1]:g}) · visibility: unknown; original pose unchanged"))
        if not isinstance(points,(list,tuple)):continue
        for i,p in enumerate(points[:5] if face else points[:17]):
            if not _numbers(p,2) or min(p)<0:continue
            d=((p[0]-bounds[0])*sx-x)**2+((p[1]-bounds[1])*sy-y)**2
            if d<=64:
                scores=[] if face else data.get('keypoint_scores')
                confidence=scores[i] if isinstance(scores,(list,tuple)) and i<len(scores) else None
                found.append((d,f'{"Face landmark "+str(i) if face else POINTS[i]} · source ({p[0]:g}, {p[1]:g}) · confidence: {confidence if confidence is not None else "not retained"}'))
                states=[] if face else data.get('keypoint_states',[])
                if i<len(states):found[-1]=(d,found[-1][1]+' · evidence: '+states[i])
    return min(found,key=lambda p:p[0])[1] if found else ''
