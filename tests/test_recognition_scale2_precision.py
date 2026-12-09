from contextlib import contextmanager
from types import SimpleNamespace
import pytest
from stash_ai.recognition.config import defaults,validate
from stash_ai.recognition.person_signal import contract
from stash_ai.recognition.body_observations import contract as body_contract
from stash_ai.recognition.sapiensid_backend import identity_contract
from stash_ai.recognition import inference_precision


def test_fp32_contracts_unchanged_and_precision_separates_body_inputs():
    data=defaults();pose=data['sapiensid']['pose']
    pose.update(detector='rfdetr_xl',backend='vitpose_plus_large')
    config=SimpleNamespace(data=data)
    signatures=lambda:(contract(config),body_contract(config),identity_contract(config))
    before=signatures()
    for key in ('rfdetr_precision','vitpose_precision'):data['execution'].pop(key)
    assert signatures()==before
    data['execution']['rfdetr_precision']='fp16'
    reduced=signatures();assert all(a!=b for a,b in zip(before,reduced))
    data['execution']['vitpose_precision']='bf16'
    assert all(a!=b for a,b in zip(reduced,signatures()))


@pytest.mark.parametrize('key',['rfdetr_precision','vitpose_precision'])
def test_precision_requires_corresponding_backend_and_cuda(key):
    data=defaults();data['execution'][key]='fp16'
    with pytest.raises(ValueError,match='requires.*backend'):validate(data)
    data['sapiensid']['pose'].update(detector='rfdetr_xl',backend='vitpose_plus_large')
    data['models']['device']='cpu'
    with pytest.raises(ValueError,match='requires CUDA'):validate(data)
    with pytest.raises(ValueError,match='requires a CUDA'):inference_precision.validate('cpu','fp16')


@pytest.mark.parametrize('precision',['fp32','fp16','bf16'])
def test_explicit_autocast_dtype_and_no_silent_fallback(monkeypatch,precision):
    import torch
    calls=[]
    @contextmanager
    def capture(**kwargs):calls.append(kwargs);yield
    monkeypatch.setattr(torch,'autocast',capture)
    with inference_precision.autocast('cuda:0',precision):pass
    assert calls==[dict(device_type='cuda',dtype={'fp16':torch.float16,'bf16':torch.bfloat16}.get(precision),enabled=precision!='fp32')]
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    if precision=='fp32':inference_precision.validate('cuda',precision)
    else:
        with pytest.raises(ValueError,match='requires a CUDA'):inference_precision.validate('cuda',precision)


def test_bf16_checks_the_selected_device(monkeypatch):
    import torch
    from contextlib import nullcontext
    devices=[]
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'device',lambda device:devices.append(device) or nullcontext())
    monkeypatch.setattr(torch.cuda,'is_bf16_supported',lambda:False)
    with pytest.raises(ValueError,match='does not support bf16'):inference_precision.validate('cuda:1','bf16')
    assert devices==['cuda:1']


@pytest.mark.parametrize('backend', ['vitpose_plus_large', 'sapiens', 'rtmo', 'pmpose'])
def test_masked_pose_disk_cache_separates_sam_precisions(tmp_path, backend):
    from PIL import Image
    from stash_ai.recognition import cached_pose, inference_cache
    from stash_ai.recognition.config import effective_data

    pose = {'detector': {'backend': 'rtmo' if backend == 'rtmo' else 'rfdetr_xl'},
            'estimator': {'backend': backend},
            'mask': {'enabled': True, 'recover_prompt_points': False,
                     'apply_to': {'pose_refinement': False}}}
    calls = []
    for precision in ('fp32', 'fp16', 'fp32', 'fp16'):
        _, data = effective_data({'version': 2, 'body': {'enabled': True}, 'pose': pose,
            'execution': {'gpu': {'sam_precision': precision}, 'scan': {'inference_cache_mb': 1}}},
            device='cuda')
        config = SimpleNamespace(data=data, database=tmp_path/'recognition.sqlite')

        def predict(image, bounds):
            calls.append(precision)
            return precision

        with inference_cache.scope(config):
            model = cached_pose.Pose(SimpleNamespace(predict=predict), config, 'cuda')
            assert model.predict(Image.new('RGB', (32, 32)), (2, 2, 24, 28)) == precision
    assert calls == ['fp32', 'fp16']


def test_generic_mask_provenance_refreshes_observations_and_recognizes_old_banks(monkeypatch):
    from stash_ai.recognition import body_observations, pose_refinement_config, split_blur
    from stash_ai.recognition.config import effective_data
    pose = {'detector': {'backend': 'rfdetr_xl'}, 'estimator': {'backend': 'vitpose_plus_large'},
            'mask': {'enabled': True, 'recover_prompt_points': False, 'apply_to': {'pose_refinement': False}}}
    _, data = effective_data({'version': 2, 'pose': pose, 'execution': {'gpu': {'sam_precision': 'fp16'}}},
                             device='cuda')
    config = SimpleNamespace(data=data)
    with monkeypatch.context() as before:
        # The saved collection settings for these versions predate directional detail.
        before.delitem(data['sapiensid']['collection'], 'min_directional_sharpness')
        before.delitem(data['sapiensid']['collection'], 'min_regional_sharpness')
        before.delitem(data['sapiensid']['collection'], 'max_edge_width_px')
        old_sharpness = body_observations.contract(config)
        before.setattr(pose_refinement_config, 'generic_contract',
                       lambda cfg: pose_refinement_config.contract(cfg.data['sapiensid']['pose']['refinement'], generic=True))
        old = body_observations.contract(config)
        before.setattr(split_blur, 'METHOD', split_blur.EQUAL_SPAN_METHOD)
        old_mask_and_fit = body_observations.contract(config)
    current = body_observations.contract(config)
    assert len({current, old_sharpness, old, old_mask_and_fit}) == 4
    assert {old_sharpness, old, old_mask_and_fit} <= set(body_observations.compatible_contracts(config)[1:])
    assert identity_contract(config)['pose_mask']['sam_precision'] == 'fp16'
