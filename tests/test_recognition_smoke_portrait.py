"""Exercise the actual wheel and the frozen input without model downloads."""

from hashlib import sha256
from io import BytesIO

from PIL import Image

from tests.helpers.smoke_portrait import portrait_bytes


def test_installed_public_domain_portrait_matches_face_and_pose_input():
    raw = portrait_bytes()
    assert sha256(raw).hexdigest() == "a8ca6d734765703b09728ab47fe59f473d93ae3967fc24c7c0288c3c7adb7130"
    with Image.open(BytesIO(raw)) as image:
        assert image.size == (512, 600)
        image.verify()
