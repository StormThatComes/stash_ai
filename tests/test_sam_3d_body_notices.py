"""Only expected diagnostics from the hash-verified body model may be hidden."""
from concurrent.futures import ThreadPoolExecutor
import logging
from types import SimpleNamespace
import warnings

import pytest

from stash_ai.recognition import sam_3d_body_notices as notices
from stash_ai.recognition.sam_3d_body_loader import _adapt
from stash_ai.runtime import console
from stash_ai.runtime.report import RunReport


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


@pytest.mark.parametrize('verbose', [False, True])
def test_torchscript_notices_are_exact_scoped_and_reported_only_at_import(monkeypatch, caplog, verbose):
    monkeypatch.setattr(notices, 'sys', SimpleNamespace(version_info=(3, 14)))
    messages = []
    report = RunReport(verbose, messages.append)
    monkeypatch.setattr(console, 'current_report', lambda: report)
    load = ('`torch.jit.load` is not supported in Python 3.14+ and may break. '
            'Please switch to `torch.export`.')
    script = ('`torch.jit.script` is not supported in Python 3.14+ and may break. '
              'Please switch to `torch.compile` or `torch.export`.')

    def emit(msg, module='torch.jit._serialization', category=FutureWarning):
        warnings.warn_explicit(msg, category, 'jit.py', 1, module=module)

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always')
        with notices.torchscript_notices(), notices.import_notices():
            emit(load)
            emit(script, 'torch.jit._script')
            emit(load, 'another.module')
            emit(load, category=UserWarning)
            emit('different warning')
        with pytest.raises(RuntimeError, match='failed'), notices.torchscript_notices():
            raise RuntimeError('failed')
        emit(load)
        assert [str(w.message) for w in seen] == [load, load, 'different warning', load]
    assert 'SAM 3D Body uses TorchScript' not in caplog.text
    assert len(messages) == int(verbose)
    if verbose:
        assert 'TorchScript' in messages[0] and '3.14+' in messages[0]


@pytest.mark.parametrize('verbose', [False, True])
def test_flop_counter_filter_is_exact_thread_local_and_removed_on_failure(monkeypatch, caplog, verbose):
    logger = logging.getLogger('torch.utils.flop_counter')
    monkeypatch.setattr(logger, 'handlers', [caplog.handler])
    monkeypatch.setattr(logger, 'propagate', False)
    messages = []
    report = RunReport(verbose, messages.append)
    monkeypatch.setattr(console, 'current_report', lambda: report)
    notice = 'triton not found; flop counting will not work for triton kernels'

    def emit(message=notice, level=logging.WARNING, module='flop_counter', stack=None):
        logger.handle(logging.LogRecord(logger.name, level, module + '.py', 113, message, (), None, sinfo=stack))

    before = list(logger.filters)
    with pytest.raises(RuntimeError, match='bad import'), notices.import_notices():
        emit()
        emit('another warning')
        emit(level=logging.ERROR)
        emit(module='other')
        emit(stack='diagnostic')
        with ThreadPoolExecutor(1) as pool:
            pool.submit(emit).result(timeout=5)
        raise RuntimeError('bad import')
    assert logger.filters == before
    emit()
    assert sum(notice in line for line in messages) == int(verbose)
    assert [(r.levelno, r.getMessage()) for r in caplog.records if r.name == logger.name] == [
        (logging.WARNING, 'another warning'), (logging.ERROR, notice), *[(logging.WARNING, notice)] * 4]
