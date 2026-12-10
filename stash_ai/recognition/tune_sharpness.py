"""Optional, inference-free blur preview on encoder-sized inputs."""
from .encoder_resize import BodyResize, face_filter
from .sharpness_gates import FIELDS, SPLIT_MODES, failure, gate_quality

EDITABLE = frozenset(scope+'.'+key for scope in ('face.quality', 'body.collection')
                     for key in (*FIELDS, 'min_sharpness') if (scope, key) != ('body.collection', 'min_regional_sharpness'))
EDITABLE |= {'body.collection.max_edge_width_px', 'face.quality.min_texture_sharpness'}


def preview(image, faces, people, data):
    result = []
    mode = data['detection'].get('sharpness_mode')
    if mode in (*SPLIT_MODES, 'detail'):
        from .foreground_quality import face_geometry
        for index, face in enumerate(faces):
            quality = face_geometry(image, face, method=face_filter(data))
            layout = (quality.get('face_texture') or {}).get('layout')
            if layout in ('frontal', 'profile'):
                quality['face_profile'] = layout == 'profile'
            selected = gate_quality(quality, mode)
            region = 'ellipse preview (FaceOcc not applied)'
            if selected is not quality:
                region += ' · four-direction retry'
            result.append(dict(label=f'F{index}', region=region, quality=selected,
                               failed=failure(quality, data['detection'])))
    collection = data['sapiensid']['collection']
    if collection.get('sharpness_mode') in ('detail', 'split', 'edge_width'):
        from .body_collection import quality as body_quality
        for index, person in enumerate(people):
            quality, _ = body_quality(image, person, people, data['sapiensid']['collection'], BodyResize.from_data(data))
            result.append(dict(label=f'P{index}', region=quality['sharpness_method'],
                               quality=quality, failed=failure(quality, collection), mode=collection['sharpness_mode'],
                               cap=collection.get('max_edge_width_px', 0)))
    return result


def caption(rows):
    from .sharpness_details import reason
    def value(q, key):
        v = q.get(key)
        return 'unavailable' if v is None else f'{v:.1f}'
    def local(q):
        if q.get('body_edge_width'):
            width = (q['body_edge_width'].get('interior') or {}).get('width_px')
            return 'interior width unavailable' if width is None else f'interior width {width:.2f} px'
        regional = f"regional {value(q, 'regional_sharpness')}"
        return regional + f" | fine texture {value(q, 'texture_sharpness')}" if q.get('face_texture') else regional
    def line(row):
        if row.get('mode') == 'edge_width':
            cap = row['cap']
            interior = row['quality']['body_edge_width']['interior']
            status = ('threshold off' if not cap else f"comparison skipped ({interior['reason']})"
                      if interior['width_px'] is None else 'over maximum' if row['failed'] else 'within maximum')
            return f"{row['label']} {local(row['quality'])} | maximum {cap:g} px | {status}"
        q = row['quality']
        return (f"{row['label']} detail {value(q, 'detail_sharpness')} | {local(q)} | "
                f"directional {value(q, 'directional_sharpness')} | focus {value(q, 'focus_sharpness')} | "
                f"motion {value(q, 'motion_sharpness')} | confidence {value(q, 'sharpness_confidence')} | "
                f"{row['region']} | {row['failed'] or 'blur gates pass'} | {reason(q)}")
    return '\n'.join(map(line, rows))
