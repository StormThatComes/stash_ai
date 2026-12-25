"""Use the public-domain US Navy portrait shipped in our pinned Matplotlib wheel."""

from functools import lru_cache
from importlib.metadata import distribution


@lru_cache(maxsize=1)
def portrait_bytes():
    # Keep importing this helper independent of GUI backends. Callers verify
    # the original SHA-256 before decoding, including the pose reference tests.
    resource = distribution("matplotlib").locate_file(
        "matplotlib/mpl-data/sample_data/grace_hopper.jpg"
    )
    return resource.read_bytes()
