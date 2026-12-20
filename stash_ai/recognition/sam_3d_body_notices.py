"""Diagnostics specific to the pinned SAM 3D Body inference path."""
from contextlib import contextmanager
from functools import lru_cache
import logging
import sys
import warnings

_LOG = logging.getLogger(__name__)
# Both heads load MHR independently from the verified TorchScript file.
# The other entries are initialized locally and unused for unmasked DINO inference.
_LOCAL = {'backbone.encoder.mask_token', 'head_pose.hand_pose_comps_ori', 'head_pose_hand.hand_pose_comps_ori'}


def missing_weights(keys):
    return [key for key in keys if key not in _LOCAL
            and not key.startswith(('head_pose.mhr.', 'head_pose_hand.mhr.'))]


@lru_cache(maxsize=1)
def _compatibility_notice():
    _LOG.warning('SAM 3D Body uses TorchScript for MHR. PyTorch does not support TorchScript on Python 3.14+.')


@contextmanager
def torchscript_notices():
    """Report the compatibility risk once, retaining other warnings and all load/inference errors."""
    if sys.version_info < (3, 14):
        yield
        return
    _compatibility_notice()
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', r'`torch\.jit\.load` is not supported in Python 3\.14\+ and may break\. '
                                r'Please switch to `torch\.export`\.\Z',
                                FutureWarning, r'torch\.jit\._serialization\Z')
        warnings.filterwarnings('ignore', r'`torch\.jit\.script` is not supported in Python 3\.14\+ and may break\. '
                                r'Please switch to `torch\.compile` or `torch\.export`\.\Z',
                                FutureWarning, r'torch\.jit\._script\Z')
        yield
