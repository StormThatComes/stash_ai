"""First-pass policy and scoped contextual retries for top-down pose."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


TOP_DOWN = ('vitpose_plus_large', 'pmpose', 'sapiens', 'cigpose_l')
_WIDER_CONTEXT = ContextVar('pose_wider_context', default=False)


@contextmanager
def wider_context():
    """Only explicit retries may sample the model's original padded scene crop."""
    token = _WIDER_CONTEXT.set(True)
    try:
        yield
    finally:
        _WIDER_CONTEXT.reset(token)


def active_policy(policy):
    return None if _WIDER_CONTEXT.get() else policy


def raw_contract(first, contextual):
    return contextual if _WIDER_CONTEXT.get() else first


@dataclass(frozen=True)
class CropPolicy:
    resize: str
    padding: str
    upscale: str = 'bilinear'
    downscale: str = 'bilinear'

    @classmethod
    def from_settings(cls, pose):
        return cls(pose['first_pass_resize'], pose['first_pass_padding'],
                   pose.get('first_pass_upscale', 'bilinear'), pose.get('first_pass_downscale', 'bilinear'))

    def box_crop(self, box, image_size, size):
        from .pose_box_crop import BoxCrop
        return BoxCrop.build(box, image_size, size, self.resize, upscale=self.upscale, downscale=self.downscale)

    def contract(self):
        mode = 'native' if self.upscale == 'no_upscale' else self.resize
        contract = dict(version='detector-box-udp-v1', resize=mode, padding=self.padding)
        # Preserve evidence from the original bilinear implementation.
        if mode == 'fit' and self.upscale != 'bilinear':
            contract['upscale'] = self.upscale
        if self.downscale != 'bilinear':
            contract['downscale'] = self.downscale
        return contract


def contract_fields(pose):
    # Historical snapshots do not contain the new preprocessing settings.
    if (pose.get('backend') not in TOP_DOWN
            or 'first_pass_resize' not in pose):
        return {}
    return {'first_pass': CropPolicy.from_settings(pose).contract()}
