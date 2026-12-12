"""Kim probabilities and independent upper bounds for face and body collection."""
import math
from collections.abc import Mapping

METHOD = 'kim-2018-native-subject-rgb-256-v1'
ADMISSION = 'required-kim-v1'
CHANNELS = ('sharp', 'motion', 'defocus')
CAPS = {'max_kim_blur': 'blur', 'max_kim_motion': 'motion', 'max_kim_defocus': 'defocus'}
# CAPS order is part of the persisted body contract. Select the reason separately.
COMPONENT_CAPS = ('max_kim_motion', 'max_kim_defocus')
DEFAULTS = {'measure_kim_blur': True, **dict.fromkeys(CAPS, 0.)}


def validate(settings, path):
    from .parameter_domains import PROBABILITY
    enabled = settings.get('measure_kim_blur', False)
    if type(enabled) is not bool:
        raise ValueError(f'{path}.measure_kim_blur must be boolean.')
    for key in CAPS:
        cap = settings.get(key, 0.)
        PROBABILITY.validate(cap, f'{path}.{key}')
        if cap and not enabled:
            raise ValueError(f'{path}.{key} requires {path}.measure_kim_blur.')


def score(record, channel):
    if not isinstance(record, Mapping) or record.get('method') != METHOD or record.get('status') != 'measured':
        return None
    value = record.get(channel)
    if type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 1:
        return value
    return None


def measured(record):
    return all(score(record, channel) is not None for channel in (*CHANNELS, 'blur'))


def measured_sql(alias):
    """Match measured() on full observations and the validated compact replay flag."""
    fields = [f"json_extract({alias}.quality,'$.kim_blur.method')='{METHOD}'",
              f"json_extract({alias}.quality,'$.kim_blur.status')='measured'"]
    for channel in (*CHANNELS, 'blur'):
        field = f"{alias}.quality,'$.kim_blur.{channel}'"
        fields.extend((f"json_type({field}) IN ('integer','real')", f"json_extract({field}) BETWEEN 0 AND 1"))
    return (f"CASE WHEN json_type({alias}.quality,'$._kim_measured')='true' THEN 1 "
            f"ELSE COALESCE(({' AND '.join(fields)}),0) END")


def failure(record, settings):
    if settings.get('measure_kim_blur') and not measured(record):
        return 'kim_blur_unavailable'
    for key in (*COMPONENT_CAPS, 'max_kim_blur'):
        channel = CAPS[key]
        cap = settings.get(key, 0.)
        if cap:
            value = score(record, channel)
            if value is None:
                return 'kim_blur_unavailable'
            if value > cap:
                return 'kim_'+channel
    return None


def contract(settings, *, previous=False):
    if settings.get('measure_kim_blur'):
        stamp = [METHOD, *(settings.get(key, 0.) for key in CAPS)]
        if not previous:
            stamp.append(ADMISSION)
        return stamp
    return None
