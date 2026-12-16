"""Expected construction notices must not hide unrelated warnings or failures."""
from concurrent.futures import ThreadPoolExecutor
import logging
import sys
from types import SimpleNamespace

import pytest

from stash_ai.recognition import rfdetr_logging as rf
from stash_ai.runtime import console
from stash_ai.runtime.report import RunReport


POSITIONAL_NOTICE = (
    "Using a different number of positional encodings than DINOv2, which means"
    " we're not loading DINOv2 backbone weights. This is not a problem if"
    " finetuning a pretrained RF-DETR model."
)
PATCH_NOTICE = (
    "Using patch size {} instead of 14, which means we're not loading"
    " DINOv2 backbone weights. This is not a problem if finetuning a pretrained"
    " RF-DETR model."
)


def emit(logger, message, *, level=logging.WARNING, module='dinov2', exc_info=None, stack_info=None):
    logger.handle(logging.LogRecord(logger.name, level, f'/rfdetr/{module}.py', 1,
                                    message, (), exc_info, sinfo=stack_info))


@pytest.fixture
def logger(monkeypatch, caplog):
    selected = logging.getLogger('rf-detr')
    monkeypatch.setattr(selected, 'propagate', True)
    caplog.set_level(logging.DEBUG, logger=selected.name)
    caplog.set_level(logging.DEBUG, logger=rf.__name__)
    return selected


@pytest.mark.parametrize('verbose', [False, True])
@pytest.mark.parametrize('model_name,patch_size', [
    ('RF-DETR-XL', 20), ('RF-DETR-Seg', 12), ('RF-DETR Keypoint Preview', 12),
])
def test_only_expected_warnings_use_verbose_report(monkeypatch, caplog, logger, verbose, model_name, patch_size):
    messages = []
    report = RunReport(verbose=verbose, write=messages.append)
    monkeypatch.setattr(console, 'current_report', lambda: report)
    expected = [POSITIONAL_NOTICE, PATCH_NOTICE.format(patch_size)]
    unexpected_patch = PATCH_NOTICE.format(20 if patch_size == 12 else 12)
    original_filters, handlers, level = list(logger.filters), list(logger.handlers), logger.level
    with rf.backbone_diagnostics(model_name, patch_size=patch_size):
        for message in expected:
            emit(logger, message)
        emit(logger, 'Unexpected checkpoint warning')
        emit(logger, expected[0], level=logging.ERROR)
        emit(logger, expected[1], module='another_backend')
        emit(logger, unexpected_patch)
    assert messages == ([model_name+' initialization: '+m for m in expected] if verbose else [])
    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (logging.WARNING, 'Unexpected checkpoint warning'), (logging.ERROR, expected[0]),
        (logging.WARNING, expected[1]), (logging.WARNING, unexpected_patch)]
    assert logger.filters == original_filters and logger.handlers == handlers and logger.level == level
    emit(logger, expected[0])
    assert caplog.records[-1].levelno == logging.WARNING  # No filtering after construction.


def test_debug_fallback_and_cleanup_after_construction_failure(monkeypatch, caplog, logger):
    monkeypatch.setattr(console, 'current_report', lambda: None)
    before = list(logger.filters)
    message = PATCH_NOTICE.format(12)
    with pytest.raises(RuntimeError, match='model construction failed'):
        with rf.backbone_diagnostics('RF-DETR-Seg', patch_size=12):
            emit(logger, message)
            raise RuntimeError('model construction failed')
    assert logger.filters == before
    assert [(r.name, r.levelno) for r in caplog.records] == [(rf.__name__, logging.DEBUG)]
    emit(logger, message)
    assert caplog.records[-1].levelno == logging.WARNING


def test_same_warning_from_other_thread_stays_visible(monkeypatch, caplog, logger):
    monkeypatch.setattr(console, 'current_report', lambda: None)
    message = PATCH_NOTICE.format(12)
    with rf.backbone_diagnostics('RF-DETR-Seg', patch_size=12), ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(emit, logger, message).result(timeout=5)
    assert [(r.name, r.levelno, r.getMessage()) for r in caplog.records] == [
        ('rf-detr', logging.WARNING, message)]


@pytest.mark.parametrize('details', [
    {'exc_info': (ValueError, ValueError('initialization failed'), None)},
    {'stack_info': 'construction stack'},
])
def test_warning_with_exception_or_stack_stays_visible(caplog, logger, details):
    with rf.backbone_diagnostics('RF-DETR-Seg', patch_size=12):
        emit(logger, POSITIONAL_NOTICE, **details)
    assert [(r.name, r.levelno, r.getMessage()) for r in caplog.records] == [
        ('rf-detr', logging.WARNING, POSITIONAL_NOTICE)]


@pytest.mark.parametrize('backend', ['rfdetr_seg_large', 'rfdetr_seg_xlarge', 'rfdetr_seg_2xlarge'])
@pytest.mark.parametrize('invalid_weights', [False, True])
def test_mask_loader_filters_only_construction_not_weight_loading(
        tmp_path, monkeypatch, caplog, logger, backend, invalid_weights):
    from stash_ai.recognition import mask_backends, rfdetr_masks

    class Model:
        def float(self): return self
        def to(self, device): return self
        def eval(self): return self

    model = Model()
    path = tmp_path / 'weights.pt'
    constructor, _, _, _, size, digest = rfdetr_masks.MODELS[backend]
    original_filters = list(logger.filters)
    calls = []
    messages = []
    report = RunReport(verbose=False, write=messages.append)
    monkeypatch.setattr(console, 'current_report', lambda: report)

    def build(architecture):
        assert architecture.pretrain_weights == str(path.resolve())
        emit(logger, POSITIONAL_NOTICE)
        emit(logger, PATCH_NOTICE.format(12))
        emit(logger, 'Unexpected checkpoint warning')
        calls.append('build')
        return model

    def load_weights(loaded, checkpoint, *, expected_size, expected_sha256):
        assert loaded is model and checkpoint == path
        assert (expected_size, expected_sha256) == (size, digest)
        assert logger.filters == original_filters
        emit(logger, POSITIONAL_NOTICE)
        calls.append('weights')
        if invalid_weights:
            raise ValueError('checkpoint integrity failure')

    architecture = lambda **kwargs: SimpleNamespace(patch_size=12, **kwargs)
    monkeypatch.setitem(sys.modules, 'rfdetr', SimpleNamespace(config=SimpleNamespace(**{constructor: architecture})))
    monkeypatch.setitem(sys.modules, 'rfdetr.models', SimpleNamespace(build_model_from_config=build))
    monkeypatch.setitem(sys.modules, 'stash_ai.recognition.sapiensid_inference',
                        SimpleNamespace(load_verified_weights=load_weights))
    monkeypatch.setattr(rfdetr_masks, 'version', lambda _: rfdetr_masks.VERSION)
    monkeypatch.setattr(mask_backends, 'checkpoint', lambda *args: path)
    config = SimpleNamespace(data={
        'sapiensid': {'pose': {'refinement': {'backend': backend, 'min_mask_score': .5}}},
        'execution': {'sam_precision': 'fp32'},
    })
    if invalid_weights:
        with pytest.raises(ValueError, match='checkpoint integrity failure'):
            rfdetr_masks.load(config, 'cpu')
    else:
        assert rfdetr_masks.load(config, 'cpu').model is model

    assert calls == ['build', 'weights']
    assert messages == []
    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (logging.WARNING, 'Unexpected checkpoint warning'), (logging.WARNING, POSITIONAL_NOTICE)]
    assert logger.filters == original_filters
