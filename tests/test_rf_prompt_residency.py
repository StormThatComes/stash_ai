from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest

from stash_ai.recognition import mask_backends, sam_pose2seg
from stash_ai.recognition.config import load
from stash_ai.recognition.profiling import pipeline_scope, pipeline_snapshot
from stash_ai.recognition.resident_models import scope
from tests.test_rf_negative_mask import SAM, predict, workflow


class TinySAM(SAM):
    def resident_modules(self):
        return [self]

    def parameters(self):
        return [self]

    def buffers(self):
        return []

    def numel(self):
        return 10

    def element_size(self):
        return 4

    def to(self, device):
        self.device = device

    def prepare_residency(self):
        assert not self.active
        self.calls.clear()

    @contextmanager
    def frame(self, image):
        self.active = True
        try:
            with super().frame(image) as decoder:
                yield decoder
        finally:
            self.active = False


def config(limit):
    cfg = load(Path(__file__).resolve().parents[1] / 'facial_recognition.yml')
    execution = dict(cfg.data['execution'], gpu_model_policy='sequential', cpu_residency_bytes=limit)
    return replace(cfg, data=dict(cfg.data, execution=execution))


def run(cfg):
    model = workflow()
    model.config, model.device, model.sam = cfg, 'cuda', None
    try:
        row, = predict(model)
        return row['rf_negative']['digest'], row['mask_pixels'], row['mask_valid']
    finally:
        model.close()


def test_three_windows_preserve_output_and_respect_budget(monkeypatch):
    loaded = []

    def factory(*args):
        model = TinySAM()
        loaded.append(model)
        return model

    monkeypatch.setattr(sam_pose2seg, '_load_sam', factory)
    baseline = None
    for limit, expected in ((0, 3), (39, 3), (40, 1)):
        cfg = config(limit)
        loaded.clear()
        with pipeline_scope(True), scope(cfg) as pool:
            outputs = [run(cfg) for _ in range(3)]
            baseline = baseline or outputs[0]
            assert outputs == [baseline] * 3 and len(loaded) == expected
            assert sum(m.encodings for m in loaded) == 3
            assert pool.used == (40 if limit == 40 else 0)
            if limit == 40:
                assert pipeline_snapshot()['counts']['rf_prompt_sam_restores'] == 2
                assert not loaded[0].calls
        assert pool.used == 0


def test_failed_decoder_not_parked(monkeypatch):
    cfg = config(40)
    def fail(*args):
        raise RuntimeError('decode failed')
    monkeypatch.setattr(TinySAM, 'predict', fail)
    monkeypatch.setattr(sam_pose2seg, '_load_sam', lambda *args: TinySAM())
    with scope(cfg) as pool:
        with pytest.raises(RuntimeError, match='decode failed'):
            run(cfg)
        assert not pool.parked and not pool.used


def test_separate_model_timers(monkeypatch):
    cfg = config(0)
    monkeypatch.setattr(mask_backends, 'load', lambda *args: object())
    with pipeline_scope(True):
        for backend in ('rfdetr_seg_large', 'sam3'):
            data = dict(sapiensid=dict(pose=dict(refinement=dict(backend=backend))))
            sam_pose2seg.load(replace(cfg, data=data), 'cpu')
        stages = pipeline_snapshot()['stages']
        assert stages['rf_model_load']['calls'] == stages['sam_model_load']['calls'] == 1
