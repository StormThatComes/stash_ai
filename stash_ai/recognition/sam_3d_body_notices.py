"""Diagnostics specific to the pinned SAM 3D Body inference path."""
from contextlib import contextmanager
import logging
import sys
from threading import get_ident
import warnings

_LOG = logging.getLogger(__name__)
_TRITON_NOTICE = 'triton not found; flop counting will not work for triton kernels'
# Both heads load MHR independently from the verified TorchScript file.
# The other entries are initialized locally and unused for unmasked DINO inference.
_LOCAL = {'backbone.encoder.mask_token', 'head_pose.hand_pose_comps_ori', 'head_pose_hand.hand_pose_comps_ori'}


def missing_weights(keys):
    return [key for key in keys if key not in _LOCAL
            and not key.startswith(('head_pose.mhr.', 'head_pose_hand.mhr.'))]


def _detail(message):
    from stash_ai.runtime.console import current_report
    report = current_report()
    if report is None:
        _LOG.debug(message)
    else:
        report.detail(message)


@contextmanager
def import_notices():
    """Lightning imports the training FLOP counter even for inference."""
    if sys.version_info >= (3, 14):
        _detail('SAM 3D Body uses TorchScript for MHR. PyTorch does not support TorchScript on Python 3.14+.')
    logger, owner = logging.getLogger('torch.utils.flop_counter'), get_ident()

    def keep(record):
        if (record.thread != owner or record.module != 'flop_counter' or record.levelno != logging.WARNING
                or record.exc_info or record.stack_info or record.getMessage() != _TRITON_NOTICE):
            return True
        _detail('SAM 3D Body initialization: ' + _TRITON_NOTICE)
        return False

    logger.addFilter(keep)
    try:
        yield
    finally:
        logger.removeFilter(keep)


@contextmanager
def torchscript_notices():
    """Keep the MHR compatibility detail at import, preserving other warnings and errors."""
    if sys.version_info < (3, 14):
        yield
        return
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', r'`torch\.jit\.load` is not supported in Python 3\.14\+ and may break\. '
                                r'Please switch to `torch\.export`\.\Z',
                                FutureWarning, r'torch\.jit\._serialization\Z')
        warnings.filterwarnings('ignore', r'`torch\.jit\.script` is not supported in Python 3\.14\+ and may break\. '
                                r'Please switch to `torch\.compile` or `torch\.export`\.\Z',
                                FutureWarning, r'torch\.jit\._script\Z')
        yield
