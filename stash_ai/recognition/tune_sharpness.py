"""Optional, inference-free blur preview on encoder-sized inputs."""
from .encoder_resize import BodyResize, face_filter
from .sharpness_gates import FIELDS, SPLIT_MODES, failure, gate_quality

EDITABLE = frozenset(scope+'.'+key for scope in ('face.quality', 'body.collection')
                     for key in (*FIELDS, 'min_sharpness'))


def preview(image, faces, people, data):
    result = []
    mode = data['detection'].get('sharpness_mode')
    if mode in (*SPLIT_MODES, 'detail'):
        from .foreground_quality import face_geometry
        for index, face in enumerate(faces):
            quality = face_geometry(image, face, method=face_filter(data))
            selected = gate_quality(quality, mode)
            region = 'ellipse preview (FaceOcc not applied)'
            if selected is not quality:
                region += ' · four-direction retry'
            result.append(dict(label=f'F{index}', region=region, quality=selected,
                               failed=failure(quality, data['detection'])))
    if data['sapiensid']['collection'].get('sharpness_mode') in ('detail', 'split'):
        from .body_collection import quality as body_quality
        for index, person in enumerate(people):
            quality, _ = body_quality(image, person, people, data['sapiensid']['collection'], BodyResize.from_data(data))
            result.append(dict(label=f'P{index}', region=quality['sharpness_method'],
                               quality=quality, failed=failure(quality, data['sapiensid']['collection'])))
    return result


def caption(rows):
    from .sharpness_details import reason
    def value(q, key):
        v = q.get(key)
        return 'unavailable' if v is None else f'{v:.1f}'
    return '\n'.join(f"{row['label']} detail {value(row['quality'], 'detail_sharpness')} | "
                     f"regional {value(row['quality'], 'regional_sharpness')} | directional {value(row['quality'], 'directional_sharpness')} | focus {value(row['quality'], 'focus_sharpness')} | "
                     f"motion {value(row['quality'], 'motion_sharpness')} | "
                     f"confidence {value(row['quality'], 'sharpness_confidence')} | "
                     f"{row['region']} | {row['failed'] or 'blur gates pass'} | "
                     f"{reason(row['quality'])}" for row in rows)
