"""Only expected diagnostics from the hash-verified body model may be hidden."""
from types import SimpleNamespace
import warnings

import pytest

from stash_ai.recognition import sam_3d_body_notices as notices
from stash_ai.recognition.sam_3d_body_loader import _adapt


def test_private_estimator_notices_leave_other_prints_alone(capsys):
    source = b'''if True:
    print("No human detector is used...")
    print("Mask-condition inference is not supported...")
    print("No FOV estimator... Using the default FOV!")
    print("####### Please make sure the input image is in RGB format")
    print(f"Using provided masks: {masks.shape}")
    print("Unexpected input")
'''
    assert _adapt('other.py', source) == source
    exec(_adapt('sam_3d_body/sam_3d_body_estimator.py', source), {})
    assert capsys.readouterr().out == 'Unexpected input\n'


def test_checkpoint_only_excludes_known_missing_keys_in_non_strict_load():
    source = b'''def report(missing_keys, strict):
    if missing_keys:
        return missing_keys
    return []
'''
    scope = {}
    exec(_adapt('sam_3d_body/utils/checkpoint.py', source), scope)
    expected = ['backbone.encoder.mask_token', 'head_pose.hand_pose_comps_ori',
                'head_pose_hand.hand_pose_comps_ori', 'head_pose.mhr.character_torch.mesh.faces',
                'head_pose_hand.mhr.pose_correctives_model.weight']
    unknown = ['backbone.encoder.cls_token', 'head_pose.hand_pose_comps', 'head_pose.mhr_head.weight']
    assert scope['report'](expected, False) == []
    assert scope['report'](expected + unknown, False) == unknown
    assert scope['report'](expected, True) == expected


def test_dinov3_skips_only_ignored_training_argument():
    code = b'''        self.encoder = torch.hub.load(
            "facebookresearch/dinov3", self.name, source="github",
            pretrained=False,
            drop_path=self.cfg.MODEL.BACKBONE.DROP_PATH_RATE,
        )
'''
    adapted = _adapt('sam_3d_body/models/backbones/dinov3.py', code)
    assert b'drop_path' not in adapted and b'pretrained=False' in adapted


def test_torchscript_notices_are_exact_scoped_and_reported_once(monkeypatch, caplog):
    monkeypatch.setattr(notices, 'sys', SimpleNamespace(version_info=(3, 14)))
    notices._compatibility_notice.cache_clear()
    load = ('`torch.jit.load` is not supported in Python 3.14+ and may break. '
            'Please switch to `torch.export`.')
    script = ('`torch.jit.script` is not supported in Python 3.14+ and may break. '
              'Please switch to `torch.compile` or `torch.export`.')

    def emit(msg, module='torch.jit._serialization', category=FutureWarning):
        warnings.warn_explicit(msg, category, 'jit.py', 1, module=module)

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always')
        with notices.torchscript_notices():
            emit(load)
            emit(script, 'torch.jit._script')
            emit(load, 'another.module')
            emit(load, category=UserWarning)
            emit('different warning')
        with pytest.raises(RuntimeError, match='failed'), notices.torchscript_notices():
            raise RuntimeError('failed')
        emit(load)
        assert [str(w.message) for w in seen] == [load, load, 'different warning', load]
    assert caplog.text.count('SAM 3D Body uses TorchScript') == 1
    notices._compatibility_notice.cache_clear()
