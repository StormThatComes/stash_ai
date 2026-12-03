"""Explicit CPU loading/alignment smoke, not a face accuracy benchmark."""
import os
import pytest


@pytest.mark.skipif(os.getenv('STASH_AI_RECOGNITION_SMOKE') != '1', reason='explicit pinned face-model smoke')
@pytest.mark.parametrize('recognizer,dimensions', [('sface', 128), ('auraface', 512)])
def test_pinned_face_models_on_cpu(tmp_path, recognizer, dimensions):
    import numpy as np
    from PIL import Image
    from stash_ai.recognition.config import load
    from stash_ai.recognition.models import ensure_assets, load_backend, checked_detection
    path = tmp_path / 'facial_recognition.yml'
    path.write_text(f'version: 1\nmodels: {{detector: yunet, recognizer: {recognizer}, device: cpu}}\n', encoding='utf-8')
    config = load(path)
    backend = load_backend(config, ensure_assets(config))
    try:
        with Image.new('RGB', (128, 128), (100, 120, 140)) as image:
            faces = backend.detect(image)
            assert isinstance(faces, list)
            detection = checked_detection([0, 0, 128, 128, 38, 44, 88, 44, 64, 66, 42, 90, 86, 90, .99])
            embedding = backend.embed(image, detection)
            assert embedding.shape == (dimensions,)
            assert backend.device == 'cpu'
            with backend.prepared_frame(image):
                assert [face.row for face in backend.detect(image)] == [face.row for face in faces]
                assert np.allclose(backend.embed(image, detection), embedding, atol=1e-7)
            assert backend._prepared_frame is None
    finally:
        backend.close()


@pytest.mark.skipif(os.getenv('STASH_AI_RECOGNITION_SMOKE') != '1', reason='explicit pinned face-model smoke')
def test_ort_contract_matches_cpu_sface_and_handles_non_square_yunet(tmp_path):
    import cv2
    import numpy as np
    from PIL import Image
    from stash_ai.recognition.config import load
    from stash_ai.recognition.models import ensure_assets, load_backend, checked_detection
    from stash_ai.recognition.runtime import runtime
    from stash_ai.recognition.onnx_models import OnnxYuNet, OnnxSFace
    from tests.helpers.recognition import textured_image
    from dataclasses import replace
    from stash_ai.recognition.config import plain
    original = load(root=tmp_path, device='cpu')
    data = plain(original.data)
    data['models']['detector'] = 'yunet'
    config = replace(original, data=data)
    paths = ensure_assets(config)
    cpu = load_backend(config, paths)
    detector = OnnxYuNet(config, paths['yunet'], cv2, runtime(config))
    recognizer = OnnxSFace(config, paths['sface'], runtime(config))
    try:
        for shape in ((128,128), (160,90)):
            with Image.new('RGB',shape,(100,120,140)) as image:
                assert isinstance(detector.detect(cpu._bgr(image)),list)
        face = checked_detection([0,0,128,128,38,44,88,44,64,66,42,90,86,90,.99])
        with textured_image() as image:
            aligned = cpu.recognizer.alignCrop(cpu._bgr(image), np.asarray(face.row,dtype=np.float32))
            reference = cpu.embed(image,face)
            converted = recognizer.embed(aligned)
            assert np.allclose(reference,converted,atol=2e-5)
            assert float(np.dot(reference,converted)) > .99999
    finally:
        cpu.close()
        detector.close()
        recognizer.close()


@pytest.mark.skipif(os.getenv('STASH_AI_RECOGNITION_SMOKE') != '1', reason='explicit pinned visibility-model smoke')
@pytest.mark.parametrize('region_mode', ['mesh', 'ellipse'])
def test_faceocc_checkpoint_detects_lower_face_covering_on_public_domain_portrait(tmp_path, region_mode):
    from contextlib import ExitStack
    import hashlib
    from io import BytesIO
    import requests
    from PIL import Image, ImageDraw
    from stash_ai.recognition.config import load
    from stash_ai.recognition.models import checked_detection, ensure_assets
    from stash_ai.recognition.visibility import FaceVisibility, prepare_measurement
    from stash_ai.recognition.face_contour import resolve
    from dataclasses import replace
    from tests.test_recognition_visibility_rotation import quarter_turn
    # Grace Hopper, US Navy/public domain; immutable content checked independently
    # of the matplotlib tag. Download only in the explicit model smoke jobs.
    url = 'https://raw.githubusercontent.com/matplotlib/matplotlib/v3.10.1/lib/matplotlib/mpl-data/sample_data/grace_hopper.jpg'
    with requests.get(url, timeout=30) as response:
        response.raise_for_status()
        data = response.content
    assert hashlib.sha256(data).hexdigest() == 'a8ca6d734765703b09728ab47fe59f473d93ae3967fc24c7c0288c3c7adb7130'
    config = load(root=tmp_path, device='cpu')
    config = replace(config, data=dict(config.data, detection=dict(config.data['detection'], visibility_region=region_mode)))
    model = FaceVisibility(config, ensure_assets(config, keys=['faceocc']))
    face = checked_detection([182.86642, 120.47789, 170.25731, 212.48526, 227.11728, 193.32774,
                              307.84845, 195.3718, 266.4793, 240.008, 228.50974, 267.86563,
                              302.18546, 269.56985, .94316435])
    try:
        with Image.open(BytesIO(data)) as original, original.convert('RGB') as image, image.copy() as covered:
            x, y, width, height = face.box
            ImageDraw.Draw(covered).rectangle((x, y + height * .6, x + width, y + height), fill=(70, 90, 160))
            visible = model.measure(image, face)
            occluded = model.measure(covered, face)
            prepared = prepare_measurement(covered, face, 0., region_mode=region_mode)
            selected = resolve(model, prepared)
            blob, region, total = prepared[0], selected.mask, selected.total
            assert visible['visibility']['region_method'] == region_mode
            assert occluded['visibility']['region_method'] == region_mode
            assert total == occluded['visibility']['face_pixels']
            assert int(model.inspect_foreground(blob, region).sum()) == occluded['visibility']['visible_pixels']
            batched = model.measure_many([(image,face),(covered,face)])
            assert [v['visibility']['face_pixels'] for v in batched]==[visible['visibility']['face_pixels'],occluded['visibility']['face_pixels']]
            assert [v['visible_face_fraction'] for v in batched]==pytest.approx(
                [visible['visible_face_fraction'],occluded['visible_face_fraction']],abs=.001)
            with ExitStack() as images:
                rotated = []
                for turns in (1, 2, 3):
                    for source in (image, covered):
                        pixels, detection = quarter_turn(source, face, turns)
                        rotated.append((images.enter_context(pixels), detection))
                results = model.measure_many(rotated)
            for uncovered, hidden in zip(results[::2], results[1::2]):
                assert uncovered['visible_face_fraction'] > .8
                assert hidden['visible_face_fraction'] < .8
                assert uncovered['visible_face_fraction']-hidden['visible_face_fraction'] > .2
                assert uncovered['visible_face_fraction'] == pytest.approx(visible['visible_face_fraction'], abs=.04)
                assert hidden['visible_face_fraction'] == pytest.approx(occluded['visible_face_fraction'], abs=.04)
        assert visible['visible_face_fraction'] > .8
        assert occluded['visible_face_fraction'] < .8
        assert visible['visible_face_fraction'] - occluded['visible_face_fraction'] > .2
        # Occlusion must not shrink the denominator along with the visible mask.
        assert occluded['visibility']['face_pixels'] == pytest.approx(
            visible['visibility']['face_pixels'], rel=.05 if region_mode == 'mesh' else 0)
        assert model.device == 'cpu'
    finally:
        model.close()


@pytest.mark.skipif(os.getenv('STASH_AI_RECOGNITION_SMOKE') != '1', reason='explicit pinned expression-model smoke')
def test_pinned_expression_task_associates_mesh_and_scores_public_domain_portrait(tmp_path):
    import hashlib
    from io import BytesIO
    import requests
    from PIL import Image
    from stash_ai.recognition.config import load
    from stash_ai.recognition.expression import FaceExpression, cached
    from stash_ai.recognition.models import checked_detection, ensure_assets
    with requests.get('https://raw.githubusercontent.com/matplotlib/matplotlib/v3.10.1/lib/matplotlib/mpl-data/sample_data/grace_hopper.jpg', timeout=30) as response:
        response.raise_for_status(); data = response.content
    assert hashlib.sha256(data).hexdigest() == 'a8ca6d734765703b09728ab47fe59f473d93ae3967fc24c7c0288c3c7adb7130'
    path = tmp_path / 'expression.yml'
    path.write_text('version: 1\nmodels: {device: cpu}\nportraits: {weights: {closed_mouth: 2}}\n')
    config = load(path)
    model = FaceExpression(config, ensure_assets(config))
    face = checked_detection([182.86642, 120.47789, 170.25731, 212.48526, 227.11728, 193.32774,
                              307.84845, 195.3718, 266.4793, 240.008, 228.50974, 267.86563,
                              302.18546, 269.56985, .94316435])
    try:
        with Image.open(BytesIO(data)) as image:
            result = model.measure(image, face)
        assert cached(result) and result['expression']['device'] == 'cpu'
        assert result['closed_mouth'] > .8 and result['open_eyes'] > .5
        assert result['open_mouth'] + result['closed_mouth'] == pytest.approx(1)
    finally:
        model.close()


@pytest.mark.skipif(os.getenv('STASH_AI_RECOGNITION_SMOKE') != '1', reason='explicit pinned ONNX detector smoke')
@pytest.mark.parametrize('detector_key', ['scrfd_10g', 'scrfd_2_5g', 'retinaface_r50'])
def test_pinned_scrfd_onnx_kps_cpu_smoke(tmp_path, detector_key):
    """Run the actual pinned 640px model, not just synthetic decoder fixtures."""
    import numpy as np
    from PIL import Image
    from stash_ai.recognition.config import load
    from stash_ai.recognition.models import ensure_assets, YuNetDetector

    yaml = tmp_path / 'scrfd-smoke.yml'
    yaml.write_text(f'version: 1\nmodels: {{detector: {detector_key}, device: cpu}}\n')
    config = load(yaml)
    assets = ensure_assets(config, keys=[detector_key])
    backend = YuNetDetector(config, assets)
    try:
        assert backend.detector_device == 'cpu'
        assert backend.provenance['detector']['detector'] == detector_key
        for width, height in ((160, 160), (160, 90)):
            with Image.new('RGB', (width, height), (110, 100, 90)) as image:
                with backend.prepared_frame(image):
                    detections = backend.detect(image)
                    assert isinstance(detections, list)
                    assert all(len(detection.row) == 15 and np.isfinite(detection.row).all()
                               for detection in detections)
    finally:
        backend.close()


@pytest.mark.skipif(os.getenv('STASH_AI_RECOGNITION_SMOKE') != '1', reason='explicit pinned RetinaFace image smoke')
def test_pinned_retinaface_landmarks_on_public_domain_portrait(tmp_path):
    import hashlib
    from io import BytesIO
    import requests
    import numpy as np
    from PIL import Image
    from stash_ai.recognition.config import load
    from stash_ai.recognition.models import ensure_assets, YuNetDetector
    from stash_ai.recognition.quality import alignment_measurements
    with requests.get('https://raw.githubusercontent.com/matplotlib/matplotlib/v3.10.1/lib/matplotlib/mpl-data/sample_data/grace_hopper.jpg', timeout=30) as response:
        response.raise_for_status();data=response.content
    assert hashlib.sha256(data).hexdigest()=='a8ca6d734765703b09728ab47fe59f473d93ae3967fc24c7c0288c3c7adb7130'
    path=tmp_path/'retinaface.yml'
    path.write_text('version: 2\nface: {detector: {backend: retinaface_r50, score_threshold: 0.55}}\nexecution: {gpu: {device: cpu}}\n')
    config=load(path)
    from dataclasses import replace
    from stash_ai.recognition.config import plain
    settings=plain(config.data)
    settings['detection']['pose_guided_rotation']=True
    settings['sapiensid']['enabled']=True
    settings['sapiensid']['collection']['enabled']=True
    config=replace(config,data=settings)
    backend=YuNetDetector(config,ensure_assets(config,keys=['retinaface_r50']))
    try:
        with Image.open(BytesIO(data)) as image:
            faces=backend.detect(image)
            assert len(faces)==1
            assert alignment_measurements(faces[0],image)['alignment_valid']
            # A genuine positive sample catches channel, anchor, scale and
            # output-order errors that a blank-image smoke cannot detect.
            reference=np.array([[227,193],[308,195],[266,240],[229,268],[302,270]])
            assert np.max(np.linalg.norm(np.asarray(faces[0].landmarks)-reference,axis=1))<20
            from stash_ai.recognition.rotated_faces import restore
            upright=faces[0]
            for transpose,ccw in ((Image.Transpose.ROTATE_90,True),(Image.Transpose.ROTATE_270,False)):
                with image.transpose(transpose) as turned:
                    faces=backend.detect(turned)
                    assert len(faces)==1 and alignment_measurements(faces[0],turned)['alignment_valid']
                    restored=restore(faces[0],(0,0,*image.size),ccw)
                    assert np.max(np.linalg.norm(np.asarray(restored.landmarks)-upright.landmarks,axis=1))<20
    finally:backend.close()


@pytest.mark.skipif(os.getenv('STASH_AI_RECOGNITION_SMOKE') != '1', reason='explicit pinned facebox-landmark smoke')
@pytest.mark.parametrize('key', ['scrfd_10g', 'scrfd_2_5g', 'retinaface_r50', 'yunet'])
def test_pinned_facebox_landmarks_preserve_box_on_public_domain_portrait(tmp_path, key):
    import hashlib
    from io import BytesIO
    import requests
    import numpy as np
    from PIL import Image
    from stash_ai.recognition.config import load
    from stash_ai.recognition.models import ensure_assets, YuNetDetector
    from stash_ai.recognition.quality import alignment_measurements
    from stash_ai.recognition.landmark_repair_audit import capture
    with requests.get('https://raw.githubusercontent.com/matplotlib/matplotlib/v3.10.1/lib/matplotlib/mpl-data/sample_data/grace_hopper.jpg', timeout=30) as response:
        response.raise_for_status(); data = response.content
    assert hashlib.sha256(data).hexdigest() == 'a8ca6d734765703b09728ab47fe59f473d93ae3967fc24c7c0288c3c7adb7130'
    path = tmp_path/'facebox.yml'
    path.write_text(f'version: 2\nface: {{detector: {{backend: {key}, score_threshold: 0.55, landmarks_from_facebox: true}}}}\nexecution: {{gpu: {{device: cpu}}}}\n')
    config = load(path)
    backend = YuNetDetector(config, ensure_assets(config, keys=[key]))
    try:
        with Image.open(BytesIO(data)) as image, capture() as reports:
            faces = backend.detect(image)
            assert len(faces) == 1 and alignment_measurements(faces[0], image)['alignment_valid']
            trace = reports[0]['faces'][0]
            assert trace['status'] == 'refined_from_facebox'
            assert trace['result']['box'] == trace['original']['box']
            assert trace['result']['score'] == trace['original']['score']
            assert trace['result']['landmarks'] != trace['original']['landmarks']
            # Approximate visible landmark locations catch coordinate/channel
            # errors. This frontal portrait is not an extreme-profile benchmark.
            reference = np.array([[227,193],[308,195],[266,240],[229,268],[302,270]])
            assert np.max(np.linalg.norm(np.asarray(faces[0].landmarks)-reference, axis=1)) < 20
    finally:
        backend.close()


def test_pinned_large_yaw_mesh_fallback(tmp_path):
    """Run on the unmodified AFLW2000-3D ZIP with optional preinstalled assets."""
    from contextlib import ExitStack
    from dataclasses import replace
    import hashlib
    from io import BytesIO
    from pathlib import Path
    from zipfile import ZipFile
    from PIL import Image, ImageDraw
    from tests.test_recognition_visibility_rotation import quarter_turn
    from stash_ai.recognition.config import load
    from stash_ai.recognition.models import checked_detection, ensure_assets, mesh_assets
    from stash_ai.recognition.visibility import FaceVisibility, VisibilityGeometryError

    archive = os.getenv('STASH_AI_AFLW2000_ZIP')
    if not archive:
        pytest.skip('set STASH_AI_AFLW2000_ZIP to the labeled profile dataset')
    mode = 'mesh_3ddfa_fallback'
    config = load(root=tmp_path, device='cpu')
    config = replace(config, data={**config.data, 'detection': {**config.data['detection'], 'visibility_region':mode}},
                     model_dir=Path(os.getenv('STASH_AI_PROFILE_TEST_MODELS', config.model_dir)))
    # Fixed RetinaFace detections. The independent dataset yaw labels are
    # +1.0, -85.6, +86.6, -78.8, +84.3 and +61.8 degrees. The fourth face has a closed visible eye and an open mouth.
    cases = [
        ('image00002.jpg', '5ffd77caf4c2fd6e9071063943de15935b738d054742982b2bcc465ab25a9fa8',
         [126.873,93.239,207.809,282.382,179.665,198.96,277.484,211.233,223.111,278.889,184.05,306.853,255.931,317.425,.999]),
        ('image01916.jpg', '2e9a208774d1c8b163b2ddfb4413cb6dca8ab53c76c67b9c2530663b1d3b04f1',
         [150.937,165.508,114.019,204.335,220.49,229.114,229.464,226.85,258.14,265.093,229.911,313.717,235.947,313.673,.999]),
        ('image01373.jpg', 'd2f2658fec6b426a3832be7f31ff3b546d038ecee93b3f33fa5d450bdbef9a42',
         [188.003,129.562,139.67,250.629,223.184,216.704,228.117,219.049,189.191,266.392,224.35,312.442,232.73,313.213,.999]),
        ('image00935.jpg', '12f9246bef28dfae4a6806c56bf855188e9b06e6b297ec96231b95819ef86f69',
         [118.036,124.781,144.837,245.116,221.648,212.989,239.605,216.422,270.002,246.708,211.770,289.796,232.486,293.892,1.0]),
        ('image00260.jpg', 'ec5e394ef768b16260935b87dbec6c75319cd8ba7f9ae20a6b0069548a573bbe',
         [181.941,102.813,144.590,259.436,217.345,214.991,224.834,216.557,184.453,262.169,213.768,305.205,219.562,306.294,.999]),
        ('image02017.jpg', '410ac67cb934e8e0c5082b9f956d942d9548c805123785d710a70ed034aa5c4f',
         [184.474,159.154,145.421,202.874,217.336,220.045,244.305,223.703,188.122,261.751,209.235,301.927,234.075,303.770,.999])]
    with ZipFile(archive) as source, ExitStack() as stack:
        model = FaceVisibility(config, ensure_assets(config, keys=['faceocc', *mesh_assets(mode)]))
        stack.callback(model.close)
        items = []
        for name, checksum, row in cases:
            data = source.read('AFLW2000/'+name)
            assert hashlib.sha256(data).hexdigest() == checksum
            image = stack.enter_context(Image.open(BytesIO(data)))
            items.append((image, checked_detection(row, mesh_isolated=True)))
        results = model.measure_many(items)
        assert [r['visibility']['region_method'] for r in results] == ['mesh','3ddfa_v2','3ddfa_v2','3ddfa_v2','mesh','mesh']
        for value in results[-2:]:
            recovered = value['visibility']
            assert recovered['mesh_presence_fit']['logit'] < 0
            assert recovered['mesh_association'] == 'five_anchor_presence_recovery'
        borderline = results[-1]['visibility']['mesh_presence_fit']
        assert .08 < borderline['mean_error'] <= borderline['mean_error_limit']
        for item, value in zip(items, results, strict=True):
            assert model.measure(*item)['visible_face_fraction'] == pytest.approx(value['visible_face_fraction'], abs=.001)
            assert 0 < value['visibility']['visible_pixels'] <= value['visibility']['source_pixels']
        for (image, face), baseline in zip(items[1:3], results[1:3], strict=True):
            rotated, detection = quarter_turn(image, face, 1)
            with rotated:
                turned = model.measure(rotated, replace(detection, mesh_isolated=True))
            assert turned['visible_face_fraction'] == pytest.approx(baseline['visible_face_fraction'], abs=.01)
            x, y, w, h = face.box
            with image.copy() as covered:
                ImageDraw.Draw(covered).rectangle((x-.05*w, y+.65*h, x+1.05*w, y+h), fill=(79,102,127))
                hidden = model.measure(covered, face)
            assert hidden['visibility']['region_method'] == '3ddfa_v2'
            assert hidden['visible_face_fraction'] < baseline['visible_face_fraction'] - .12
            assert hidden['visibility']['face_pixels'] == pytest.approx(baseline['visibility']['face_pixels'], rel=.1)
        # Near-frontal, partially covered face: a strict MediaPipe rejection can be
        # recovered only through agreement with a second projected surface.
        data = source.read('AFLW2000/image00602.jpg')
        assert hashlib.sha256(data).hexdigest() == 'c98c33fe198ff268ca3f3df0ac1d387abccda53e30941479cc6aeecc1affed4b'
        row = [100.93187,129.51888,217.93433,218.34547,165.30348,271.66998,222.18103,192.75116,
               232.87358,281.56619,236.35101,318.81317,288.94376,253.60399,.999886]
        target = checked_detection(row, mesh_isolated=True)
        with Image.open(BytesIO(data)) as original, original.copy() as covered:
            x,y,w,h = target.box
            ImageDraw.Draw(covered).rectangle((x-.04*w,y+.60*h,x+1.04*w,y+.76*h), fill=(83,100,123))
            single = model.measure(covered, target)
            batch = model.measure_many([(covered, target), items[0]])
        assert batch[0]['visible_face_fraction'] == pytest.approx(single['visible_face_fraction'], abs=.001)
        assert single['visibility']['mesh_association'] == 'mediapipe_3ddfa_contour_agreement'
        assert single['visibility']['region_method'] == 'mesh'
        assert single['visibility']['mesh_surface_comparison']['contour_iou'] == pytest.approx(.798, abs=.01)
        # Fixed RetinaFace detections with one eye or the mouth covered in the source image.
        for name, checksum, row, patch, rule in [
            ('image02647.jpg', '76f02b26e61744d4657f8edc8a208dd6eb0248a50f36d4c8fb7b2ed51896c671',
             [185.78584,106.69545,175.10397,280.10052,209.75774,222.85869,243.98567,222.36758,
              188.72478,278.80441,224.07469,322.27353,252.07762,320.75812,.99882],
             (.40, .27, 1.04, .44), 'four_close_anchors'),
            ('image03559.jpg', '5afdd8cf28c907bcbdde21c2746484133db25e60d14ab9f9b94418baad65ff1f',
             [181.38522,103.64928,186.82266,291.79337,213.77681,209.53317,268.56042,229.26434,
              195.47704,268.85178,198.76494,315.17093,239.74049,331.92392,.99910],
             (-.04, .60, 1.04, .76), 'mediapipe_3ddfa_contour_agreement'),
        ]:
            data = source.read('AFLW2000/'+name)
            assert hashlib.sha256(data).hexdigest() == checksum
            target = checked_detection(row, mesh_isolated=True)
            x, y, w, h = target.box
            left, top, right, bottom = patch
            with Image.open(BytesIO(data)) as covered:
                ImageDraw.Draw(covered).rectangle((x+left*w, y+top*h, x+right*w, y+bottom*h), fill=(83,100,123))
                measured = model.measure(covered, target)
            evidence = measured['visibility']
            assert evidence['mesh_association'] == rule and evidence['region_method'] == 'mesh'
            assert evidence['mesh_presence_fit']['logit'] < -3.97
            assert 0 < measured['visible_face_fraction'] < 1
        image, face = items[1]
        with pytest.raises(VisibilityGeometryError, match='presence'):
            model.measure(image, replace(face, mesh_isolated=False))
        with Image.new('RGB',image.size) as blank, pytest.raises(VisibilityGeometryError):
            model.measure(blank, face)
