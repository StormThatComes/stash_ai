"""Kim probabilities and independent upper bounds for face and body collection."""
import math
from collections.abc import Mapping

METHOD = 'kim-2018-native-subject-rgb-256-v1'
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


def failure(record, settings):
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


def contract(settings):
    if settings.get('measure_kim_blur'):
        return [METHOD, *(settings.get(key, 0.) for key in CAPS)]
    return None
