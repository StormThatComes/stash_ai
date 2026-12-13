"""Optional upstream parity check for the published CIGPose-L COCO17 model."""
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import pytest


@pytest.mark.skipif(os.getenv('STASH_AI_CIGPOSE_SMOKE') != '1', reason='explicit 385 MB CIGPose-L smoke')
def test_pretrained_cigpose_l_against_upstream(tmp_path):
    import requests
    import yaml
    from stash_ai.recognition import cigpose_pose, cigpose_registry as registry, config
    from stash_ai.recognition.pose_crop_policy import wider_context

    reference = json.loads((Path(__file__).parent / 'fixtures/cigpose_l_reference.json').read_text())
    source = reference['provenance']
    assert source['checkpoint_sha256'] == registry.SHA256
    assert source['source_revision'] == registry.SOURCE_REVISION
    url = ('https://raw.githubusercontent.com/matplotlib/matplotlib/v3.10.1/'
           'lib/matplotlib/mpl-data/sample_data/grace_hopper.jpg')
    with requests.get(url, timeout=30) as response:
        response.raise_for_status()
        raw = response.content
    assert hashlib.sha256(raw).hexdigest() == source['image_sha256']
    path = tmp_path / 'recognition.yml'
    folder = os.getenv('STASH_AI_CIGPOSE_DIRECTORY', '')
    path.write_text(yaml.safe_dump(dict(version=2, body=dict(enabled=False), execution=dict(gpu=dict(device='cpu')),
        pose=dict(estimator=dict(backend='cigpose_l', cigpose_l=dict(directory=folder))))))
    estimator = cigpose_pose.load(config.load(path), 'cpu')
    with Image.open(BytesIO(raw)).convert('RGB') as image:
        with wider_context():
            points, scores = estimator.predict(image, [source['bounds']])
        # Normalize non-positive upstream peaks to the shared missing-joint representation.
        expected = np.asarray(reference['points'])
        expected[np.asarray(reference['scores']) <= 0] = -1
        np.testing.assert_allclose(points[0], expected, atol=.001, rtol=0)
        np.testing.assert_allclose(scores[0], np.clip(reference['scores'], 0, 1), atol=2e-5, rtol=0)
        points, scores = estimator.predict(image, [source['bounds']])
        assert np.isfinite(points).all() and (scores[0, :7] > .5).all()
