"""SapiensID v1 PyTorch inference bridge; no external downloads or GPUs required."""
import hashlib
from threading import Thread

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('torchvision')
from PIL import Image

from stash_ai.recognition.sapiensid_inference import (
    SapiensIDV1Encoder, load_verified_weights,
)


class Aligner(torch.nn.Module):
    def __init__(self, *, malformed=False, missing=False, mask_invalid=False):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.tensor(0.0))
        self.malformed = malformed
        self.missing = missing
        self.mask_invalid = mask_invalid
        self.last_shape = None

    def eval(self):
        # Intentionally match upstream KeypointPredictor, which returns None.
        super().eval()

    def forward(self, images):
        self.last_shape = tuple(images.shape)
        n = images.shape[0]
        kps = torch.full((n, 22, 2), 0.5, device=images.device)
        if self.missing:
            kps[:, 1] = -1
        if self.malformed:
            kps[:, 1, 0] = -1
        mask = torch.ones((n, 384, 384), dtype=torch.bool, device=images.device)
        if self.mask_invalid:
            mask[:] = False
        return kps, mask


class PersonModel(torch.nn.Module):
    def __init__(self, *, wrong_shape=False, nonfinite=False):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(()))
        self.wrong_shape = wrong_shape
        self.nonfinite = nonfinite
        self.call_record = None

    def forward(self, images, *, foreground_masks, ldmks):
        self.call_record = (bool(torch.is_grad_enabled()), tuple(ldmks.shape),
                            tuple(foreground_masks.shape), images.device.type,
                            tuple(images.shape))
        dim = 512 if self.wrong_shape else 4096
        embeddings = torch.zeros((len(images), dim), device=images.device)
        embeddings[:, 0] = self.scale
        if self.nonfinite:
            embeddings[:, 1] = float('nan')
        return embeddings


def sample(color=(65, 85, 125), size=(80, 145)):
    return Image.new('RGB', size, color=color)


def test_cpu_inference_uses_existing_torch_with_official_22_keypoint_contract():
    model, aligner = PersonModel(), Aligner(missing=True)
    adapter = SapiensIDV1Encoder(model, aligner, device='cpu', max_batch_size=3)
    embeddings = adapter.embed_batch([sample(), sample((150, 80, 60), (151, 80))])
    assert len(embeddings) == 2
    for vector in embeddings:
        assert vector.shape == (4096,)
        assert vector.dtype == np.float32
        assert np.linalg.norm(vector) == pytest.approx(1.)
        assert vector[0] == pytest.approx(1.)
    assert aligner.last_shape == (2, 3, 384, 384)
    assert model.call_record == (False, (2, 22, 2), (2, 384, 384), 'cpu', (2, 3, 384, 384))
    assert adapter.embed(sample()).shape == (4096,)
    adapter.close()
    with pytest.raises(RuntimeError, match='closed'):
        adapter.embed(sample())


@pytest.mark.parametrize('kwargs,match', [
    ({'malformed': True}, 'keypoints must be normalized'),
    ({'mask_invalid': True}, 'must contain foreground'),
])
def test_aligner_contract_fails_closed(kwargs, match):
    adapter = SapiensIDV1Encoder(PersonModel(), Aligner(**kwargs), device='cpu')
    with pytest.raises(ValueError, match=match):
        adapter.embed(sample())


@pytest.mark.parametrize('kwargs', [{'wrong_shape': True}, {'nonfinite': True}])
def test_wrong_features_never_become_recognition_evidence(kwargs):
    adapter = SapiensIDV1Encoder(PersonModel(**kwargs), Aligner(), device='cpu')
    with pytest.raises(ValueError, match='must return finite'):
        adapter.embed(sample())


def test_batch_budget_and_thread_ownership():
    adapter = SapiensIDV1Encoder(PersonModel(), Aligner(), device='cpu', max_batch_size=1)
    with pytest.raises(ValueError, match='expects 1..'):
        adapter.embed_batch([])
    with pytest.raises(ValueError, match='expects 1..'):
        adapter.embed_batch([sample(), sample()])
    errors = []
    def other_thread():
        try:
            adapter.embed(sample())
        except Exception as error:
            errors.append(error)
    thread = Thread(target=other_thread)
    thread.start()
    thread.join()
    assert len(errors) == 1 and 'owning thread' in str(errors[0])


def test_cuda_request_fails_if_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='unavailable'):
        SapiensIDV1Encoder(PersonModel(), Aligner(), device='cuda')


def test_safe_verified_checkpoint_loading(tmp_path):
    source = PersonModel()
    target = PersonModel()
    with torch.no_grad():
        source.scale.fill_(2.)
    weights = {'state_dict': {name: value.clone() for name, value in source.state_dict().items()}}
    path = tmp_path / 'model.pth'
    torch.save(weights, path)
    data = path.read_bytes()
    expected = dict(expected_size=len(data), expected_sha256=hashlib.sha256(data).hexdigest())
    result = load_verified_weights(target, path, **expected)
    assert result is target and target.scale.item() == pytest.approx(2.)
    with pytest.raises(ValueError, match='SHA256'):
        load_verified_weights(PersonModel(), path, expected_size=len(data),
                              expected_sha256='0' * 64)
    with pytest.raises(ValueError, match='size mismatch'):
        load_verified_weights(PersonModel(), path, expected_size=len(data) + 1,
                              expected_sha256=expected['expected_sha256'])


def test_verified_checkpoint_rejects_wrong_state_dict(tmp_path):
    path = tmp_path / 'model.pth'
    torch.save({'state_dict': {'unexpected': torch.ones(1)}}, path)
    data = path.read_bytes()
    kwargs = dict(expected_size=len(data), expected_sha256=hashlib.sha256(data).hexdigest())
    with pytest.raises(RuntimeError):
        load_verified_weights(PersonModel(), path, **kwargs)


def test_verified_checkpoint_rejects_nonweights_without_unsafe_pickle(tmp_path):
    path = tmp_path / 'model.pth'
    torch.save({'other': 'not a state dict'}, path)
    data = path.read_bytes()
    kwargs = dict(expected_size=len(data), expected_sha256=hashlib.sha256(data).hexdigest())
    with pytest.raises(ValueError, match='only named tensors'):
        load_verified_weights(PersonModel(), path, **kwargs)


def test_associated_cpu_batch_matches_scalar_inputs_and_features():
    class Measured(PersonModel):
        def forward(self, images, *, foreground_masks, ldmks):
            result=super().forward(images,foreground_masks=foreground_masks,ldmks=ldmks)
            result[:,1]=images.mean(dim=(1,2,3))
            result[:,2]=ldmks[:,0,0]
            return result
    model=Measured();adapter=SapiensIDV1Encoder(model,None,device='cpu',max_batch_size=2)
    with sample(size=(80,145)) as first,sample((160,30,60),(151,80)) as second:
        people=[(first,[[20,20]]*22),(second,[[30,30]]*22)]
        expected=[adapter.embed_person(image,points) for image,points in people]
        actual=adapter.embed_person_batch(people)
        np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=1e-7)
        assert model.call_record[-1]==(2,3,384,384)
        with pytest.raises(ValueError,match='max_batch_size'):adapter.embed_person_batch(people*2)
    adapter.close()


def test_person_alignment_audit_exports_measured_inputs_and_private_pixels(tmp_path):
    import os
    from types import SimpleNamespace
    from stash_ai.recognition.person_collection import audit_input
    from stash_ai.recognition.sapiensid_v1 import prepare_person_input
    class Detector:
        def observation_quality(self,image,face):
            return dict(identity_rejection=None,person=dict(
                bounds=[0,0,image.width,image.height],keypoints=[[20,20]]*17))
        def audit_input(self,image,face):return prepare_person_input(image,[[20,20]]*22)
    with sample() as image:
        result=audit_input(Detector(),image,SimpleNamespace(landmarks=[[20,20]]*5),tmp_path/'face')
        batch,_,_=prepare_person_input(image,[[20,20]]*22)
        expected=((batch[0].permute(1,2,0).numpy()+1)*127.5).clip(0,255).round().astype('uint8')
    assert len(result['normalized_keypoints'])==22
    for key in ('input_file','mask_file','source_file','annotated_input_file'):
        path=tmp_path/result[key]
        with Image.open(path) as image:
            assert image.size==((80,145) if key=='source_file' else (384,384))
            if key=='input_file':np.testing.assert_array_equal(np.asarray(image),expected)
            if key=='annotated_input_file':assert not np.array_equal(np.asarray(image),expected)
        if os.name=='posix':assert path.stat().st_mode & 0o777==0o600


def test_pose_backend_selects_nms_and_preserves_coco17_to_22_point_input(monkeypatch):
    from types import SimpleNamespace
    from stash_ai.recognition import sapiensid_backend as backend
    from stash_ai.recognition.config import defaults
    from stash_ai.recognition.models import checked_detection
    calls=[]
    confidence=torch.ones((1,17));confidence[0,-1]=.1
    pose_points=torch.full((1,17,2),20.)
    pose_points[0,:3]=torch.tensor([[25.,27.],[32.,20.],[18.,20.]])
    pose_points[0,5:7]=torch.tensor([[45.,50.],[12.,50.]])
    result=SimpleNamespace(boxes=SimpleNamespace(xyxy=torch.tensor([[0.,0.,100.,100.]]),conf=torch.tensor([.99])),
                           keypoints=SimpleNamespace(xy=pose_points,conf=confidence))
    def predict(**kwargs):calls.append(kwargs);return [result]
    monkeypatch.setattr(backend,'load_pose',lambda config:SimpleNamespace(predict=predict))
    data=defaults();data['models']['device']='cpu';data['sapiensid']['pose']['nms_threshold']=.42
    data['sapiensid']['collection']['measure_kim_blur'] = False
    detector=backend.SapiensIDFaces(SimpleNamespace(data=data),{},load_identity=False,load_detector=False)
    face=checked_detection([10,10,30,30,18,20,32,20,25,27,19,33,31,33,.99])
    try:
        with Image.new('RGB',(100,100),(80,90,100)) as image:
            assert detector.detect(image,faces=[face])==[face]
            quality=detector.observation_quality(image,face)
            assert quality['identity_rejection'] is None
            assert len(quality['person']['keypoints'])==17
            assert quality['person']['keypoints'][-1]==[-1.,-1.]
            batch,points,mask=detector.audit_input(image,face)
            assert batch.shape==(1,3,384,384) and points.shape==(1,22,2) and mask.shape==(1,384,384)
            assert (points[0,:17]==-1).all(dim=1).sum().item()==1  # Canonicalization can swap paired indices.
            np.testing.assert_allclose(points[0,17:],np.asarray(face.landmarks)/100,atol=1e-7)
        assert calls[0]['nms'] is True and calls[0]['iou']==.42
    finally:detector.close()
