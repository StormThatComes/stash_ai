"""One immutable file-byte snapshot and its hashes for a command invocation."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
from types import MappingProxyType

_current = ContextVar('effective_configuration', default=None)
FILES = ('model_config', 'temporal_policy', 'hierarchy', 'marker_core_exclusions', 'scene_tag_exclusions')


@dataclass(frozen=True)
class EffectiveConfiguration:
    files: object
    hashes: object
    targets: object
    parsed: dict = field(default_factory=dict, compare=False, repr=False)

    @classmethod
    def capture(cls, args):
        files, hashes, targets = {}, {}, {}
        for name in FILES:
            requested = Path(getattr(args, name)).expanduser().absolute()
            if requested not in targets:
                targets[requested] = requested.resolve()
            path = targets[requested]
            if path not in files:
                try:
                    files[path] = path.read_bytes()
                except OSError as error:
                    files[path] = error
            value = files[path]
            hashes[name] = hashlib.sha256(value).hexdigest() if isinstance(value, bytes) else None
        return cls(MappingProxyType(files), MappingProxyType(hashes), MappingProxyType(targets))

    @contextmanager
    def use(self):
        token = _current.set(self)
        try:
            yield self
        finally:
            _current.reset(token)


def source_path(path):
    """Keep symlink changes from switching YAML bytes or their relative model paths."""
    requested = Path(path).expanduser().absolute()
    snapshot = _current.get()
    if snapshot is not None:
        if requested in snapshot.targets:
            return snapshot.targets[requested]
        if requested in snapshot.files:
            return requested
    return requested.resolve()


def read_bytes(path):
    path = source_path(path)
    snapshot = _current.get()
    if snapshot is not None and path in snapshot.files:
        value = snapshot.files[path]
        if isinstance(value, OSError):
            raise value
        return value
    return path.read_bytes()


def is_file(path):
    snapshot = _current.get()
    resolved = source_path(path)
    return isinstance(snapshot.files[resolved], bytes) if snapshot is not None and resolved in snapshot.files else resolved.is_file()


def cached_yaml(path, context, load):
    from copy import deepcopy
    snapshot = _current.get()
    if snapshot is None:
        return load()
    key = (source_path(path), context)
    if key not in snapshot.parsed:
        snapshot.parsed[key] = load()
    return deepcopy(snapshot.parsed[key])
