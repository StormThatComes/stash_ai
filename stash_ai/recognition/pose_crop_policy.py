"""First-pass policy and scoped contextual retries for top-down pose."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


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

    @classmethod
    def from_settings(cls, pose):
        return cls(pose['first_pass_resize'], pose['first_pass_padding'])

    def contract(self):
        return dict(version='detector-box-udp-v1', resize=self.resize, padding=self.padding)


def contract_fields(pose):
    # Historical snapshots do not contain the new preprocessing settings.
    if (pose.get('backend') not in ('sapiens', 'vitpose_plus_large', 'pmpose')
            or 'first_pass_resize' not in pose):
        return {}
    return {'first_pass': CropPolicy.from_settings(pose).contract()}
