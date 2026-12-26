"""Pinned face assets and CPU/GPU adapters; independent of tag vocabularies."""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
import hashlib
import os
import stat
from pathlib import Path

from .config import digest
from .progress import tracking


@dataclass(frozen=True)
class Asset:
    repo: str
    revision: str
    filename: str
    sha256: str
    size: int
    license: str
    dimensions: int = 0


PROFILE_ASSETS = ('tddfa_regressor', 'tddfa_basis')
PROFILE_REPO = 'kunkunlin1221/face-depth-3d-68_tddfav2-mbv1'
PROFILE_REVISION = '39c8cba9a9943627a1cd406f471b4bcf05bd896b'

ASSETS = {
    'tddfa_regressor': Asset(PROFILE_REPO, PROFILE_REVISION, 'tddfav2_mbv1_fp32.onnx',
                             'e14154219c9d4bc8719f47c9957336452c71ce36146144194fc19045461bca66',
                             13045136, '3DDFA-V2 pretrained model'),
    'tddfa_basis': Asset(PROFILE_REPO, PROFILE_REVISION, 'bfm_noneck_v3.npz',
                         '01371e84bcbc534b41edf4d9321182d4d5a44adb0b47b4e37eb9948a561642c2',
                         24394300, 'Basel Face Model derived basis'),
    'expression_mesh': Asset('thedemons/mirayu-models', 'dc44090caa7ce49c81139e4fd7c22b63f81943a3',
                             'mediapipe-face-landmarker/face_landmarks_detector.onnx',
                             'de2cda3bdaab8ba37d8f1236a7091c301c1cff4dd0460f5b43c03df042c6d9c0',
                             4921002, 'Apache-2.0'),
    'expression_blendshapes': Asset('thedemons/mirayu-models', 'dc44090caa7ce49c81139e4fd7c22b63f81943a3',
                                   'mediapipe-face-landmarker/face_blendshapes.onnx',
                                   '24ce8a9c501db3d2c6d32958d1b9d867d3b15de3de3a896cdc8d28641b30b608',
                                   1883471, 'Apache-2.0'),
    'faceocc': Asset('mertakin/FaceOcc', '03f229dc75fa14ae480cca9810f983912c2730ad',
                     'model.safetensors', '5d6d27a9cb221692425840a80eb4efc07e6245670b233e2eb618e83fd9b7caf6',
                     57377516, 'MIT'),
    # SCRFD KPS assets from the upstream InsightFace model family. The HF card
    # declares Apache-2.0 but InsightFace restricts pretrained weights to
    # noncommercial research; these terms must be reviewed before deployment.
    'scrfd_10g': Asset('RuteNL/SCRFD-face-detection-ONNX',
                       'd168e9d89c1687119307f528cbc67eb257cf0021',
                       '10g_bnkps.onnx',
                       '5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91',
                       16923827, 'insightface-pretrained-research-noncommercial'),
    'scrfd_2_5g': Asset('RuteNL/SCRFD-face-detection-ONNX',
                        'd168e9d89c1687119307f528cbc67eb257cf0021',
                        '2.5g_bnkps.onnx',
                        '3f1ac54e769cb5fd76eda11ac3c088eed78d1f51a935a839d04d49b0e770219e',
                        3291737, 'insightface-pretrained-research-noncommercial'),
    'yunet': Asset('opencv/face_detection_yunet', '3cc26e7f1014a5ee5d74a42acee58bafc9d0a310',
                   'face_detection_yunet_2023mar.onnx',
                   '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4', 232589, 'MIT'),
    'retinaface_r50': Asset('yakhyo/uniface-weights', 'cbe2dcc059a4a4e36b786c30b06975efcc28039b',
                            'retinaface_r50.onnx',
                            '905eac744dc165dbcd62960938a191de3fecea6bef198fb1c5e13e690bc6a828',
                            109458344, 'MIT'),
    'sface': Asset('opencv/face_recognition_sface', '3d7082438a6e4551e840c9b2bb60b71e8da4b524',
                   'face_recognition_sface_2021dec.onnx',
                   '0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79', 38696353,
                   'Apache-2.0', 128),
    'auraface': Asset('fal/AuraFace-v1', 'af6d057c9b0ec4071d4c49c80e3539258798b609',
                     'glintr100.onnx',
                     'a7933ea5330113b01c9b60351d8f4c33003f145d8470ac5f0e52ee2effe25c60',
                     260694151, 'Apache-2.0', 512),
    # ByteDance explicitly limits pretrained LVFace weights to noncommercial research,
    # notwithstanding the model card's MIT identifier for *code*.
    'lvface_b': Asset('bytedance-research/LVFace',
                      '48fb6c10b26367f82cd39704874f45413bdf092b',
                      'LVFace-B_Glint360K/LVFace-B_Glint360K.onnx',
                      '9d834ed8e927fd35b9123b2bf97c40aad05785b1f9ecfb1c4c1f6242d38d1382',
                      455533594, 'research-noncommercial', 512),
    # Unofficial ONNX export; MS1MV2 weights have independent use restrictions.
    'adaface_ir50': Asset('globalnebula/adaface-ir50-ms1mv2-onnx',
                          '8633420cb7cd705ea1c5b4ae2f7f9964363a8cd1',
                          'adaface_ir50_ms1mv2.onnx',
                          'a3c1b24e4271c98526d7b840c9d18e57ee281c6782675ace3e09e79dcedd98e8',
                          174398313, 'adaface-ms1mv2-research-restrictions', 512),
}


def _asset_bytes(path, asset, *, materialize):
    """Hash a bounded descriptor read; materialized bytes are the loader input."""
    with Path(path).open('rb') as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size != asset.size:
            raise ValueError(f'{asset.filename}: wrong asset size; existing files were not replaced.')
        if materialize:
            blob = stream.read(asset.size + 1)
            size, checksum = len(blob), hashlib.sha256(blob).hexdigest()
        else:
            remaining, size, checksum = asset.size + 1, 0, hashlib.sha256()
            while remaining:
                chunk = stream.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                size += len(chunk)
                remaining -= len(chunk)
                checksum.update(chunk)
            checksum = checksum.hexdigest()
            blob = None
        after = os.fstat(stream.fileno())
        if size != asset.size or after.st_size != asset.size:
            raise ValueError(f'{asset.filename}: wrong asset size; existing files were not replaced.')
        if checksum != asset.sha256:
            raise ValueError(f'{asset.filename}: wrong checksum; existing files were not replaced.')
        return blob


def verify(path, asset):
    _asset_bytes(path, asset, materialize=False)


def verified_bytes(path, asset):
    # Returning immutable bytes binds verification to the exact object consumed
    # by OpenCV/ORT/safetensors. No verified path is reopened by a loader.
    from .retained_memory import current
    cache = current()
    load = lambda: _asset_bytes(path, asset, materialize=True)
    return load() if cache is None else cache.verified((asset.sha256, asset.size), load)


def mesh_assets(mode):
    if mode == 'mesh_3ddfa_fallback':
        return ('expression_mesh', *PROFILE_ASSETS)
    return ('expression_mesh',) if mode == 'mesh' else ()


def asset_selection(config):
    from .visibility import required
    selected = [config.data['models']['detector'], config.data['models']['recognizer']]
    identity_assets = set(selected)
    from .pose_policy import measurement_required
    detection_visibility = measurement_required(config)
    if detection_visibility or (config.data['portraits']['enabled'] and required(config.data['portraits'])):
        selected.append('faceocc')
    if detection_visibility:
        identity_assets.add('faceocc')
    if 'faceocc' in selected:
        mesh_keys = mesh_assets(config.data['detection']['visibility_region'])
        selected.extend(mesh_keys)
        if detection_visibility:
            identity_assets.update(mesh_keys)
    from .expression import required as expression_required
    if config.data['portraits']['enabled'] and expression_required(config.data['portraits']):
        selected.extend(('expression_mesh', 'expression_blendshapes'))
    return list(dict.fromkeys(selected)), identity_assets


def ensure_assets(config, *, write=print, keys=None):
    if keys is None:
        selected, identity_assets = asset_selection(config)
    else:
        selected = list(dict.fromkeys(keys))
        identity_assets = set(selected).intersection(asset_selection(config)[1])
    if any(key not in ASSETS for key in selected):
        raise ValueError('Unknown recognition asset requested.')
    if any(key != 'faceocc' for key in selected):
        from .runtime import runtime
        runtime(config)  # Prepare a device only for assets whose consumers need ORT.
    from stash_ai.backends.downloads import install_hf_asset
    result = {}
    with tracking(
        selected,
        'Verify recognition assets',
        unit='asset',
    ) as tracked:
        for key in tracked:
            asset = ASSETS[key]
            path = config.model_dir / key / asset.filename
            result[key] = path
            try:
                if not path.is_file():
                    if not config.data['models']['download_missing']:
                        raise FileNotFoundError(f'Missing face asset {path}; download_missing is disabled.')
                    write(f'Recognition asset: downloading {key} at {asset.revision[:12]}.')
                    install_hf_asset(asset.repo, asset.filename, asset.revision, path,
                                     expected_sha256=asset.sha256, max_bytes=asset.size)
                verify(path, asset)
            except Exception as error:
                if key in identity_assets:
                    raise
                from stash_ai.stash_api.transport import safe_error
                # Keep the requested path so lazy initialization checks the pinned
                # asset again and reports an unavailable cue, never an unverified model.
                write(f'Portrait quality asset {key} unavailable: ' + safe_error(error)[:500])
    return result


def namespace(config):
    from dataclasses import asdict
    from .context import policy_digest
    recognizer = config.data['models']['recognizer']
    alignment = {
        'auraface': 'arcface-112-similarity-rgb-127.5-v1',
        'lvface_b': 'lvface-b-arcface-112-similarity-rgb-127.5-v1',
        'adaface_ir50': 'adaface-ir50-arcface-112-similarity-bgr-127.5-v1',
        'sface': 'opencv-five-landmarks-v1',
    }[recognizer]
    method = config.data['models'].get('alignment_filter', 'bilinear')
    if method != 'bilinear':
        alignment += '-'+method+'-v1'
    return policy_digest(config, ('namespace', alignment, ASSETS[config.data['models']['detector']],
                                 ASSETS[config.data['models']['recognizer']]), lambda: {
                   'format': 1, 'alignment': alignment,
                   'assets': {key: asdict(ASSETS[key]) for key in
                              (config.data['models']['detector'], config.data['models']['recognizer'])}})


UNAVAILABLE_LANDMARKS = (-1.,) * 10


@dataclass(frozen=True)
class Detection:
    row: tuple[float, ...]
    mesh_isolated: bool = False
    wide_mesh_isolated: bool = False

    @property
    def box(self):
        return self.row[:4]

    @property
    def landmarks(self):
        return tuple(zip(self.row[4:14:2], self.row[5:14:2]))

    @property
    def landmarks_available(self):
        """Distinguish absent measurements from real (possibly invalid) points."""
        return self.row[4:14] != UNAVAILABLE_LANDMARKS

    def without_landmarks(self):
        return Detection((*self.box, *UNAVAILABLE_LANDMARKS, self.score))

    @property
    def score(self):
        return self.row[14]


def mesh_crop_isolated(box, other_boxes, *, side=1.5):
    """Bound both rotated crops, including the downward offset of the 3DDFA ROI."""
    from math import hypot, sqrt
    x, y, width, height = box
    cx, cy = x + width/2, y + height/2
    radius = max(side/2*sqrt(2)*max(width, height), hypot(.79, .79+.14)*(width+height)/2)
    return all(a >= cx+radius or a+w <= cx-radius or b >= cy+radius or b+h <= cy-radius
               for a, b, w, h in other_boxes)


def with_mesh_context(faces, *, check_wide=False, peer_boxes=()):
    from dataclasses import replace
    faces = list(faces)
    boxes = [face.box for face in faces]
    boxes.extend(peer_boxes)
    for i, face in enumerate(faces):
        if isinstance(face, Detection):
            peers = (box for j, box in enumerate(boxes) if i != j)
            wide = check_wide and mesh_crop_isolated(boxes[i], (b for j,b in enumerate(boxes) if j!=i), side=1.75)
            faces[i] = replace(face, mesh_isolated=mesh_crop_isolated(boxes[i], peers), wide_mesh_isolated=wide)
    return faces


def checked_detection(row, *, mesh_isolated=False):
    import math
    values = tuple(float(v) for v in row)
    if len(values) != 15 or not all(math.isfinite(v) for v in values):
        raise ValueError('Face detector returned malformed/non-finite geometry.')
    if values[2] <= 0 or values[3] <= 0 or not 0 <= values[-1] <= 1:
        raise ValueError('Face detector returned invalid dimensions/confidence.')
    return Detection(values, mesh_isolated=mesh_isolated is True)


def normalized_embedding(value, dimensions):
    import numpy as np
    raw = np.asarray(value)
    if raw.dtype.kind not in 'fiu':
        raise ValueError('Face recognizer must return real numeric embedding values.')
    result = raw.astype(np.float32).reshape(-1)
    if result.shape != (dimensions,) or not np.isfinite(result).all():
        raise ValueError('Face recognizer returned incompatible/non-finite embedding.')
    norm = float(np.linalg.norm(result.astype(np.float64)))
    if norm <= 1e-12:
        raise ValueError('Face recognizer returned a zero-norm embedding.')
    result = (result.astype(np.float64) / norm).astype(np.float32)
    if not np.isfinite(result).all() or abs(float(np.linalg.norm(result.astype(np.float64))) - 1.) > .001:
        raise ValueError("Face recognizer returned an invalid normalized embedding.")
    return result


class YuNetDetector:
    """Shared CPU/OpenCV or GPU/ORT detector with independent recognizers."""
    def __init__(self, config, paths, *, runtime_info=None):
        import cv2
        self.cv = cv2
        from .kim_blur import Estimator
        self.kim_blur = getattr(paths, 'kim_blur', None) or Estimator(config)
        self.config = config
        self.alignment_filter = config.data['models'].get('alignment_filter', 'bilinear')
        self.device = 'cpu'
        settings = config.data['detection']
        # Preserve the legacy YuNet interface used by all four recognizers.
        # ONNX detectors own independent preprocessing and output decoders.
        key = config.data['models']['detector']
        if key != 'yunet':
            if key == 'retinaface_r50':
                from .retinaface import RetinaFaceDetector as Detector
            else:
                from .scrfd import ScrfdDetector as Detector
            self.ort_detector = Detector(config, paths, runtime_info=runtime_info)
            self.detector = None
            self.detector_device = self.ort_detector.device
            self.provenance = {'opencv': cv2.__version__, 'detector_device': self.detector_device,
                               'detector': self.ort_detector.provenance}
            return
        # Identity construction owns only its detector. Optional quality
        # models verify their own bytes during lazy initialization.
        verify(paths['yunet'], ASSETS['yunet'])
        self.ort_detector = None
        if config.data['models']['device'] != 'cpu':
            if runtime_info is None:
                from .runtime import runtime
                runtime_info = runtime(config)
            from .onnx_models import OnnxYuNet
            self.ort_detector = OnnxYuNet(config, paths['yunet'], cv2, runtime_info)
            self.detector = None
            self.detector_device = self.ort_detector.device
        else:
            import numpy as np
            blob = verified_bytes(paths['yunet'], ASSETS['yunet'])
            self.detector = cv2.FaceDetectorYN.create('onnx', np.frombuffer(blob, dtype=np.uint8),
                                                     np.empty(0, dtype=np.uint8), (320, 320),
                                                     settings['score_threshold'], settings['nms_threshold'],
                                                     settings['max_faces_per_frame'])
            self.detector_device = 'cpu'
        self.provenance = {'opencv': cv2.__version__, 'detector_device': self.detector_device}
        if self.ort_detector is not None:
            self.provenance['detector'] = self.ort_detector.provenance

    alignment_filter = 'bilinear'

    def _bgr(self, image):
        prepared = getattr(self, '_prepared_frame', None)
        if prepared is not None and prepared[0] is image:
            return prepared[1]
        import numpy as np
        with image.convert('RGB') as converted:
            return np.ascontiguousarray(np.asarray(converted)[:, :, ::-1])

    def prepare_frame(self, image):
        previous = getattr(self, '_prepared_frame', None)
        self._prepared_frame = image, self._bgr(image)
        return previous

    def release_frame(self, previous):
        self._prepared_frame = previous

    @contextmanager
    def prepared_frame(self, image):
        previous = self.prepare_frame(image)
        try:
            yield
        finally:
            from stash_ai.runtime.cleanup import cleanup
            cleanup([('release prepared recognition frame', lambda: self.release_frame(previous))])

    def detect_faces_many(self,images):
        from .inference_cache import many,current
        if current() is None:return self._detect_faces_many(images)
        from .inference_contracts import face
        def calculate(values):return [[tuple(f.row) for f in row] for row in self._detect_faces_many(values)]
        return [[checked_detection(row) for row in values] for values in
                many('face_detection',[face(self.config),self.provenance],list(images),calculate)]

    def _detect_faces_many(self,images):
        detector=getattr(self,'ort_detector',None)
        if detector is not None and callable(getattr(detector,'detect_many',None)):
            return detector.detect_many([self._bgr(image) for image in images])
        return [self._detect(image) for image in images]

    def contact_candidates(self, image, boxes=None):
        """Provisional RetinaFace measurements; callers must verify independent pose ownership."""
        from .face_landmark_repair import repair
        pixels = self._bgr(image)
        detector = self.ort_detector
        if boxes is None:
            if not self.config.data['detection'].get('landmarks_from_facebox'):
                return self.detect(image)
            boxes = detector._raw(pixels)
        # A neighbour's box may be the spurious detection under review. Run
        # the ordinary crop-only measurement, including score/rotation gates,
        # independently, then arbitrate all candidates together in source space.
        return [repair(detector, [pixels], [[box]])[0][0] for box in boxes]

    def detect(self, image):
        return self.detect_faces_many([image])[0]

    def _detect(self, image):
        data = self._bgr(image)
        found = self._raw_many([data])
        # SCRFD/RetinaFace apply refinement in their own detect_many path.
        # YuNet has no batch API; share the same bounded crop policy here.
        if self.config.data['detection'].get('landmarks_from_facebox', False):
            from .face_landmark_repair import repair
            return repair(self, [data], found)[0]
        return found[0]

    def _raw_many(self, images):
        result = []
        for data in images:
            if self.ort_detector is not None:
                result.append(self.ort_detector.detect(data))
                continue
            self.detector.setInputSize((data.shape[1], data.shape[0]))
            _, rows = self.detector.detect(data)
            if rows is not None and len(rows) > self.config.data['detection']['max_faces_per_frame']:
                raise ValueError('Face detector exceeded configured result count.')
            result.append([] if rows is None else [checked_detection(row) for row in rows])
        return result

    def close(self):
        if getattr(self, 'kim_blur', None) is not None:
            self.kim_blur.close()
        self._prepared_frame = None
        self.detector = None
        if getattr(self, 'ort_detector', None) is not None:
            self.ort_detector.close()
            self.ort_detector = None


class OpenCVFaces(YuNetDetector):
    """YuNet/SFace: CPU OpenCV or shared ORT GPU neural inference."""
    def __init__(self, config, paths):
        from .runtime import runtime
        info = runtime(config)
        self.ort_recognizer = None
        try:
            super().__init__(config, paths, runtime_info=info)
            # alignCrop is kept identical on both devices; this OpenCV object
            # never runs neural feature() in GPU/auto mode.
            import numpy as np
            blob = verified_bytes(paths['sface'], ASSETS['sface'])
            self.recognizer = self.cv.FaceRecognizerSF.create('onnx', np.frombuffer(blob, dtype=np.uint8),
                                                            np.empty(0, dtype=np.uint8))
            if config.data['models']['device'] != 'cpu':
                from .onnx_models import OnnxSFace
                self.ort_recognizer = OnnxSFace(config, paths['sface'], info)
                self.device = self.ort_recognizer.device
                self.provenance['recognizer'] = self.ort_recognizer.provenance
            self.dimensions = ASSETS['sface'].dimensions
        except BaseException:
            self.close()
            raise

    def prepare_embedding(self, image, detection):
        import numpy as np
        if self.alignment_filter != 'bilinear':
            from .aura import similarity_matrix
            from .encoder_resize import warp_face
            return warp_face(self._bgr(image), similarity_matrix(detection.landmarks), self.alignment_filter)
        return self.recognizer.alignCrop(self._bgr(image), np.asarray(detection.row, dtype=np.float32))

    def embedding_pixels(self, aligned):
        return aligned[:, :, ::-1]

    def _embed_prepared(self, aligned):
        if self.ort_recognizer is not None:
            return self.ort_recognizer.embed(aligned)
        return normalized_embedding(self.recognizer.feature(aligned), self.dimensions)

    def embed_prepared_many(self, tensors):
        from .inference_cache import many, current
        def compute(values):
            return [self._embed_prepared(tensor) for tensor in values]
        if current() is None or not hasattr(self, 'config'):
            return compute(tensors)
        model = self.config.data['models']['recognizer']
        return many('face_embedding', ['aligned-sface-v1', model, ASSETS[model].sha256,
                                       getattr(self, 'provenance', {})], tensors, compute)

    def embed(self, image, detection):
        return self._embed_prepared(self.prepare_embedding(image, detection))

    def close(self):
        super().close()
        self.recognizer = None
        if getattr(self, 'ort_recognizer', None) is not None:
            self.ort_recognizer.close()
            self.ort_recognizer = None


def load_backend(config, paths):
    from stash_ai.runtime.shutdown import require_idle
    require_idle()
    recognizer = config.data['models']['recognizer']
    if recognizer == 'auraface':
        from .aura import AuraFaces
        return AuraFaces(config, paths)
    if recognizer in ('lvface_b', 'adaface_ir50'):
        from .onnx_recognizers import OnnxEmbeddingFaces
        return OnnxEmbeddingFaces(config, paths)
    return OpenCVFaces(config, paths)


class _UnitBody(bytes):
    """Immutable float32 payload whose next normalization is bit-identical."""


def certified_body(value):
    import numpy as np
    return (isinstance(value, np.ndarray) and isinstance(value.base, _UnitBody)
            and value.dtype == np.dtype('<f4') and value.shape == (4096,)
            and value.flags.c_contiguous and value.nbytes == len(value.base))


def body_embedding(value):
    import numpy as np
    if certified_body(value):
        return value
    result = normalized_embedding(value, 4096)
    # Inside this interval, dividing any float32 coordinate by the norm
    # moves it less than half an ulp. Preserve the legacy path at boundaries.
    if abs(float(np.linalg.norm(result.astype(np.float64))) - 1) < 2**-27:
        return np.frombuffer(_UnitBody(result.astype('<f4', copy=False).tobytes()), dtype='<f4')
    return result
