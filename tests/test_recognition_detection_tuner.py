"""Desktop event routing and single-owner detection, including a real Tk smoke test."""
from dataclasses import replace
import gc
import os
from pathlib import Path
import threading
import time

import pytest

from stash_ai.recognition.tune_worker import Worker
from tests.test_recognition_detection_audit import Detector, setup


def test_busy_worker_coalesces_requests_and_closes_on_owner_thread():
    worker = Worker('test-owner')
    started, release = threading.Event(), threading.Event()
    calls, displayed = [], []

    def operation(key):
        calls.append((key, threading.get_ident()))
        if key == 0:
            started.set()
            assert release.wait(3)
        return key

    try:
        worker.request(lambda: operation(0), displayed.append, pytest.fail)
        assert started.wait(3)
        for key in range(1, 30):
            worker.request(lambda k=key: operation(k), displayed.append, pytest.fail)
        release.set()
        while worker.future is not None:
            worker.future.result(timeout=3)
            worker.poll()
    finally:
        release.set()
        worker.close(lambda: operation('close'))
    assert [key for key, _ in calls] == [0, 29, 'close']
    assert len({owner for _, owner in calls}) == 1
    assert displayed == [29]


def test_switching_bundled_pmpose_to_vitpose_and_back_keeps_panel_settings():
    pytest.importorskip('tkinter')
    from stash_ai.recognition.config import load
    from stash_ai.recognition.tune_editor import Settings

    config = load(Path(__file__).resolve().parents[1] / 'facial_recognition.yml')
    first, second = Settings(config), Settings(config)
    second.edit('pose.refinement.min_prompt_points', '3')
    second.edit('pose.estimator.backend', 'vitpose_plus_large')
    second.edit('pose.estimator.first_pass.resize', 'native')
    second.edit('pose.estimator.first_pass.padding', 'model_mean')
    second.edit('pose.estimator.first_pass.upscale', 'spline36')
    second.edit('pose.estimator.first_pass.downscale', 'area')
    preview = second.effective().data['sapiensid']
    assert preview['pose']['backend'] == 'vitpose_plus_large'
    assert 'pose.estimator.first_pass' in second.groups()
    assert (preview['pose']['first_pass_resize'], preview['pose']['first_pass_padding']) == ('native', 'model_mean')
    assert (preview['pose']['first_pass_upscale'], preview['pose']['first_pass_downscale']) == ('spline36', 'area')
    assert preview['pose']['refinement']['enabled'] and preview['pose']['deduplication']['enabled']
    assert 'pose.mask' in second.groups()
    assert 'pose.mask.apply_to' in second.groups()
    assert preview['collection']['min_sharpness'] > 0 and preview['identities']['anchor_min_sharpness'] > 0
    assert first.effective() is config

    second.edit('pose.estimator.backend', 'pmpose')
    pose = second.effective().data['sapiensid']['pose']
    assert pose['refinement']['enabled'] and pose['deduplication']['enabled']
    assert pose['refinement']['min_prompt_points'] == 3
    assert config.data['sapiensid']['pose']['refinement']['min_prompt_points'] == 1
    second.edit('pose.refinement.enabled', 'false')
    pose = second.effective().data['sapiensid']['pose']
    assert not pose['refinement']['enabled']
    assert pose['refinement']['masked_identity_crop'] is False


def test_tuner_vitpose_masks_keep_explicit_disable(tmp_path):
    from stash_ai.recognition.config import load
    from stash_ai.recognition.tune_editor import Settings
    path = tmp_path / 'vitpose.yml'
    path.write_text('version: 2\npose:\n  estimator: {backend: vitpose_plus_large}\n'
                    '  refinement: {enabled: true}\n')
    settings = Settings(load(path))
    assert settings.effective().data['sapiensid']['pose']['refinement']['enabled']
    settings.edit('pose.refinement.enabled', 'false')
    assert not settings.effective().data['sapiensid']['pose']['refinement']['enabled']


@pytest.fixture
def root():
    tk = pytest.importorskip('tkinter')
    try:
        window = tk.Tk()
    except tk.TclError as error:
        if os.getenv('STASH_AI_DESKTOP_TEST') == '1':
            pytest.fail(f'Desktop tests require a working display: {error}')
        pytest.skip(f'No graphical desktop: {error}')
    yield window
    window.destroy()
    gc.collect()


def settle(ui):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        ui.root.update()
        if ui.media.future is None and ui.inference.future is None:
            return
        time.sleep(.005)
    pytest.fail('Desktop workers did not finish.')


def test_only_run_button_loads_detectors_and_navigation_clears_annotations(root, tmp_path, monkeypatch):
    from stash_ai.recognition.detection_session import CueDetector
    from stash_ai.recognition.tune_window import Tuner
    case = setup(tmp_path, monkeypatch)
    case.services.assets = lambda *args, **kwargs: {}
    loaded = []
    def factory(cfg, paths):
        loaded.append(Detector())
        return loaded[-1]

    ui = Tuner(root, case.cfg, case.services, detector=CueDetector(case.services, factory=factory))
    try:
        ui.scene_entry.insert(0, '1')
        ui.open_scene()
        settle(ui)
        for index in (1, 0, 2, 1, 2):
            ui.slider.set(index)
        ui.step(-1)
        settle(ui)
        ui.editor.tree.selection_set('face.detector.score_threshold')
        ui.editor.show_value()
        ui.editor.manual.set('0.83')
        ui.editor.apply()
        assert not loaded and ui.frame.index == 1
        ui.run_button.invoke()
        settle(ui)
        assert [item.calls for item in loaded] == [1]
        assert 'Matched faces' in ui.images.panels['A'].caption.get()
        ui.step(1)
        settle(ui)
        assert ui.images.panels['A'].caption.get() == 'Original VTT cue'
        assert [item.calls for item in loaded] == [1]
    finally:
        ui.close()
    assert all(item.closed for item in loaded)
    assert not case.stash.writes


def test_mesh_button_reaches_skips_and_prefers_real_projection_when_available(root):
    from types import SimpleNamespace
    from PIL import Image
    from stash_ai.recognition import detection_phases as phases
    from stash_ai.recognition.tune_phases import PhaseNavigation
    from tests.test_tune_body_mesh import surface
    seen = []
    viewer = SimpleNamespace(show=lambda name, im, caption, **kwargs: seen.append(caption))
    nav = PhaseNavigation(root, viewer)
    nav.pack()
    with Image.new('RGB', (120, 60)) as image:
        for preview in (False, True):
            with phases.capture(image) as history:
                phases.mesh_note(image, 0, (0, 0, 120, 60), 'no contact signals', skipped=True)
                if preview:
                    surface(image)
            nav.set_result('A', phases.DetectionResult(image, dict(faces=[], people=[]), history), image)
            button = nav.bars['A'].mesh
            assert button.instate(['!disabled'])
            button.invoke()
            assert ('Body mesh' if preview else 'Contact Mesh skipped') in seen[-1]
    nav.destroy()


def test_matching_histories_share_one_slider_regardless_of_editor(root, tmp_path, monkeypatch):
    from stash_ai.recognition.detection_session import CueDetector
    from stash_ai.recognition.tune_window import Tuner
    from stash_ai.recognition import detection_phases as phases
    from stash_ai.recognition import detection_phase_timing as timing
    from tests.test_recognition_pose_refinement import BOX, pose_points, prediction
    case = setup(tmp_path, monkeypatch)
    case.services.assets = lambda *args, **kwargs: {}
    now = [0.]
    monkeypatch.setattr(timing, 'perf_counter', lambda: now[0])
    class Phased(Detector):
        def detect(self, image, **kwargs):
            now[0] += .125
            phases.pose(image, 'Before refinement', [BOX], prediction([pose_points()]))
            now[0] += 1.25
            phases.pose(image, 'After refinement', [BOX], prediction([pose_points()+1]))
            now[0] += .25
            return super().detect(image, **kwargs)
    detector = Phased()
    ui = Tuner(root, case.cfg, case.services,
               detector=CueDetector(case.services, factory=lambda *args: detector), compare_config=case.cfg)
    try:
        ui.scene_entry.insert(0, '1')
        ui.open_scene()
        settle(ui)
        bar, other = ui.phases.bars.values()
        assert bar.slider.instate(['disabled']) and not other.winfo_ismapped()
        ui.run_button.invoke()
        settle(ui)
        assert detector.calls == 1 and ui.cache['A'][1] is ui.cache['B'][1]
        assert ui.phases.positions == {'A': 3, 'B': 3}
        assert 'Step: 250.0 ms | Total: 1.625 s' in ui.images.panels['A'].caption.get()
        now[0] += 100  # Navigation must keep the original run's timings.
        assert bar.names == ('A', 'B') and not other.winfo_ismapped()
        bar.slider.set(1)
        root.update()
        assert ui.phases.positions == {'A': 1, 'B': 1}
        assert 'Before refinement' in ui.images.panels['A'].caption.get()
        assert 'Before refinement' in ui.images.panels['B'].caption.get()
        assert 'Step: 125.0 ms | Total: 125.0 ms' in ui.images.panels['B'].caption.get()
        assert 'Step: 125.0 ms | Total: 125.0 ms' in bar.caption.get()
        ui.active.set('A')
        ui.choose_editor()
        bar.next.invoke()
        assert ui.phases.positions == {'A': 2, 'B': 2}
        assert 'After refinement' in ui.images.panels['B'].caption.get()
        assert 'After refinement' in ui.images.panels['A'].caption.get()
        assert 'Step: 1.250 s | Total: 1.375 s' in ui.images.panels['A'].caption.get()
        bar.final.invoke()
        assert ui.phases.positions == {'A': 3, 'B': 3}
        assert all('Final result' in p.caption.get() for p in ui.images.panels.values())
        ui.active.set('B')
        ui.choose_editor()
        ui.edited()
        root.update_idletasks()
        assert other.winfo_ismapped() and other.slider.instate(['disabled'])
        assert bar.slider.instate(['!disabled']) and list(ui.phases.results) == ['A']
        bar.previous.invoke()
        assert ui.phases.positions == {'A': 2}
        assert ui.images.panels['B'].caption.get() == 'Original VTT cue'
        ui.run_button.invoke()
        settle(ui)
        assert not other.winfo_ismapped() and ui.phases.positions == {'A': 2, 'B': 2}
        assert 'After refinement' in ui.images.panels['B'].caption.get()
        ui.step(1)
        settle(ui)
        assert not ui.phases.results and not ui.phases.positions
        assert detector.calls == 1 and not case.stash.writes
    finally:
        ui.close()


def _phase_result(image, titles, elapsed):
    from stash_ai.recognition.detection_phase_timing import Timing
    from stash_ai.recognition.detection_phases import capture, DetectionResult
    with capture(image) as history:
        for title in titles:
            history.save(title, ())
    history.clock.final = Timing(elapsed, elapsed)
    return DetectionResult(image, dict(faces=[], people=[]), history)


@pytest.mark.parametrize('other', [('Pose', 'Boxes'), ('Boxes', 'Mask'), ('Boxes', 'Pose', 'Pose')])
def test_different_histories_have_independent_sliders_and_shortcuts(root, tmp_path, monkeypatch, other):
    from stash_ai.recognition.tune_window import Tuner
    case = setup(tmp_path, monkeypatch)
    ui = Tuner(root, case.cfg, case.services, compare_config=case.cfg)
    try:
        ui.scene_entry.insert(0, '1')
        ui.open_scene()
        settle(ui)
        image = ui.frame.image
        outputs = {'A': _phase_result(image, ('Boxes', 'Pose'), .1), 'B': _phase_result(image, other, .2)}
        ui.detected(dict.fromkeys(outputs, case.cfg), ui.revisions, outputs)
        root.update()
        a, b = ui.phases.bars.values()
        left, right = ui.images.panels.values()
        assert a.slider.winfo_ismapped() and b.slider.winfo_ismapped()
        assert a.caption.get().startswith('Phase A ') and b.caption.get().startswith('Phase B ')
        assert (a.slider.get(), b.slider.get()) == (3, len(other)+1)
        assert ui.active.get() == 'B'
        a.slider.set(1)
        assert 'Boxes' in left.caption.get() and right.image is image
        assert 'Final result' in right.caption.get() and b.final.instate(['disabled'])
        previous = left.image
        b.slider.set(2)
        assert other[1] in right.caption.get() and left.image is previous
        assert ui.phases.positions == {'A': 1, 'B': 2}
        b.slider.focus_force()
        root.update()
        b.slider.event_generate('<Left>')
        assert ui.phases.positions == {'A': 1, 'B': 1} and left.image is previous
        assert other[0] in right.caption.get()
        b.slider.event_generate('<Right>')
        b.final.invoke()
        assert ui.phases.positions == {'A': 1, 'B': len(other)+1}
        assert right.image is image and left.image is previous
        ui.compare.set(False)
        ui.toggle_compare()
        root.update_idletasks()
        assert not b.slider.winfo_ismapped() and a.slider.winfo_ismapped()
        a.next.invoke()
        assert ui.phases.positions == {'A': 2, 'B': len(other)+1}
        ui.compare.set(True)
        ui.toggle_compare()
        root.update_idletasks()
        assert b.slider.winfo_ismapped() and b.slider.get() == len(other)+1
        assert 'Pose' in left.caption.get() and 'Final result' in right.caption.get()
    finally:
        ui.close()


def test_shared_slider_preserves_each_timing_and_rejoins_at_visible_position(root, tmp_path, monkeypatch):
    from stash_ai.recognition.tune_window import Tuner
    case = setup(tmp_path, monkeypatch)
    ui = Tuner(root, case.cfg, case.services, compare_config=case.cfg)
    try:
        ui.scene_entry.insert(0, '1')
        ui.open_scene()
        settle(ui)
        image = ui.frame.image
        outputs = {'A': _phase_result(image, ('Pose',), .1), 'B': _phase_result(image, ('Pose',), .2)}
        ui.detected(dict.fromkeys(outputs, case.cfg), ui.revisions, outputs)
        root.update()
        a, b = ui.phases.bars.values()
        left, right = ui.images.panels.values()
        assert a.slider.winfo_ismapped() and not b.slider.winfo_ismapped()
        assert '100.0 ms' in left.caption.get() and '200.0 ms' in right.caption.get()
        assert '100.0 ms' in a.caption.get() and '200.0 ms' in a.caption.get()
        ui.compare.set(False)
        ui.toggle_compare()
        a.slider.set(1)
        assert ui.phases.positions == {'A': 1, 'B': 2}
        ui.compare.set(True)
        ui.toggle_compare()
        assert ui.phases.positions == {'A': 1, 'B': 1} and 'Pose' in right.caption.get()
        ui.show_raw('A')
        b.previous.invoke()
        assert ui.phases.positions == {'B': 0}
        ui.phases.set_result('A', outputs['A'], image)
        assert ui.phases.positions == {'A': 0, 'B': 0} and a.previous.instate(['disabled'])
        assert 'Original cue' in left.caption.get() and 'Original cue' in right.caption.get()
    finally:
        ui.close()


def test_hover_tracks_phase_zoom_scroll_and_clears_without_model_calls(root, tmp_path, monkeypatch):
    from stash_ai.recognition.detection_session import CueDetector
    from stash_ai.recognition.tune_window import Tuner
    from stash_ai.recognition import detection_phases as phases
    from tests.test_recognition_pose_refinement import BOX, pose_points, prediction
    case = setup(tmp_path, monkeypatch)
    case.services.assets = lambda *args, **kwargs: {}
    case.cfg.data['sapiensid']['pose']['backend'] = 'pmpose'
    class Phased(Detector):
        def detect(self, image, **kwargs):
            value = prediction([pose_points()])
            phases.pose(image, 'First pass', [BOX], value)
            value[1][:] = .72
            phases.pose(image, 'Second pass', [BOX], value)
            return super().detect(image, **kwargs)
    detector = Phased()
    ui = Tuner(root, case.cfg, case.services, detector=CueDetector(case.services, factory=lambda *args: detector),
               compare_config=case.cfg)
    try:
        ui.scene_entry.insert(0, '1')
        ui.open_scene()
        settle(ui)
        ui.run_button.invoke()
        settle(ui)
        ui.phases.bars['A'].slider.set(1)  # Both panels show the first pass.
        root.update()
        panel = ui.images.panels['B']
        def hover():
            x = round(35*panel.zoom-panel.canvas.canvasx(0))
            y = round(20*panel.zoom-panel.canvas.canvasy(0))
            # Dispatch this test's motion synchronously. Only flush layout
            # before asserting: native pointer events can dismiss the tooltip.
            panel.canvas.event_generate('<Motion>', x=x, y=y, when='now')
            root.update_idletasks()
        hover()
        assert 'nose (#0)' in panel.hover.text and '0.9500' in panel.hover.text
        assert panel.hover.window.winfo_viewable()
        assert not ui.images.panels['A'].hover.text
        ui.phases.bars['A'].slider.set(2)
        assert not panel.hover.text
        root.update()
        hover()
        assert 'Score (expected OKS): 0.7200' in panel.hover.text
        ui.zoom.set('400%')
        ui.set_zoom()
        root.update()
        ui.images.pan('x', 'moveto', .02)
        root.update()
        hover()
        assert 'Score (expected OKS): 0.7200' in panel.hover.text
        panel.canvas.event_generate('<Leave>', when='now')
        root.update_idletasks()
        assert not panel.hover.text and not panel.hover.window.winfo_viewable()
        hover()
        ui.edited()
        assert not panel.hover.points and not panel.hover.text
        ui.step(1)
        settle(ui)
        assert all(not p.hover.points for p in ui.images.panels.values())
        assert detector.calls == 1
    finally:
        ui.close()


def test_comparison_reuses_a_retries_b_and_releases_models_on_owner(root, tmp_path, monkeypatch):
    from stash_ai.recognition.detection_session import CueDetector
    from stash_ai.recognition.tune_window import Tuner
    case = setup(tmp_path, monkeypatch)
    case.services.assets = lambda *args, **kwargs: {}
    events = []

    class Owned(Detector):
        def __init__(self, score):
            super().__init__()
            self.score = score
            events.append(('open', score, threading.get_ident()))

        def detect(self, image, **kwargs):
            events.append(('run', self.score, threading.get_ident()))
            if self.score == .77:
                raise RuntimeError('Simulated model failure.')
            return super().detect(image, **kwargs)

        def close(self):
            events.append(('close', self.score, threading.get_ident()))
            super().close()

    def factory(config, paths):
        return Owned(config.data['detection']['score_threshold'])

    ui = Tuner(root, case.cfg, case.services, detector=CueDetector(case.services, factory=factory),
               compare_config=replace(case.cfg, source_path=tmp_path / 'same-settings.yml'))
    try:
        ui.scene_entry.insert(0, '1')
        ui.open_scene()
        settle(ui)
        ui.run_button.invoke()
        settle(ui)
        assert ui.cache['A'][1] is ui.cache['B'][1]
        a = ui.cache['A']
        for score in (.77, .82):
            ui.editor.tree.selection_set('face.detector.score_threshold')
            ui.editor.show_value()
            ui.editor.manual.set(str(score))
            ui.editor.apply()
            assert ui.cache == {'A': a}
            ui.run_button.invoke()
            settle(ui)
            caption = ui.images.panels['B'].caption.get()
            expected = 'Simulated model failure' if score == .77 else 'Matched faces'
            assert expected in caption
            assert ui.cache['A'] is a
        ui.run_button.invoke()
        settle(ui)
        assert [score for action, score, _ in events if action == 'run'] == [.9, .77, .82]
        ui.copy_a()
        ui.run_button.invoke()
        settle(ui)
        assert ui.cache['B'][1] is a[1]
        ui.zoom.set('400%')
        ui.set_zoom()
        root.update()
        ui.images.pan('x', 'moveto', .4)
        root.update()
        panels = ui.images.panels
        assert abs(panels['A'].canvas.canvasx(0) - panels['B'].canvas.canvasx(0)) <= 1
        assert all(panel.photo is not None for panel in panels.values())
        react = tmp_path / 'different.yml'
        react.write_text('version: 2\nface: {detector: {nms_threshold: 1}}\n'
                         'pose: {estimator: {backend: vitpose_plus_large}, refinement: {enabled: true}}\n')
        ui.path.delete(0, 'end')
        ui.path.insert(0, str(react))
        ui.load_yaml()
        assert ui.settings['B'].effective().data['detection']['nms_threshold'] == 1
        ui.settings['B'].edit('face.detector.nms_threshold', '.61')
        assert ui.settings['B'].effective().data['detection']['nms_threshold'] == .61
        assert ui.cache == {'A': a}
    finally:
        ui.close()
    assert [event for event, _, _ in events] == ['open', 'run', 'close'] * 3
    assert len({owner for _, _, owner in events}) == 1
    assert events[0][2] != threading.get_ident()


def test_navigating_during_inference_discards_old_result_and_pending_b(root, tmp_path, monkeypatch):
    from stash_ai.recognition.tune_window import Tuner
    case = setup(tmp_path, monkeypatch)
    started, release = threading.Event(), threading.Event()
    measured = []

    class Slow:
        def render(self, frame, config):
            measured.append(frame.index)
            started.set()
            assert release.wait(5)
            return frame.image.copy(), {'faces': [], 'people': []}

        def close(self):
            pass

    ui = Tuner(root, case.cfg, case.services, detector=Slow(), compare_config=case.cfg)
    try:
        ui.scene_entry.insert(0, '1')
        ui.open_scene()
        settle(ui)
        ui.settings['B'].edit('face.detector.score_threshold', '.82')
        ui.edited()
        ui.run_button.invoke()
        assert started.wait(2)
        ui.step(1)
        deadline = time.monotonic() + 3
        while ui.frame is None and time.monotonic() < deadline:
            root.update()
            time.sleep(.005)
        assert ui.frame.index == 1
        release.set()
        settle(ui)
        assert measured == [0] and not ui.cache
        assert all(panel.caption.get() == 'Original VTT cue' for panel in ui.images.panels.values())
    finally:
        release.set()
        ui.close()


def test_parameter_sidebar_auto_reset_and_diff(root):
    import yaml
    from stash_ai.recognition.config import load
    from stash_ai.recognition.tune_editor import ParameterEditor, Settings

    settings = Settings(load(Path(__file__).resolve().parents[1] / 'facial_recognition.yml'))
    changes = []
    editor = ParameterEditor(root, settings, changes.append, pytest.fail)
    editor.pack()
    assert editor.tree.item('pose.mask.min_island_pixels', 'text') == '★ min_island_pixels'
    assert editor.tree.item('pose.mask.backend', 'text') == 'backend'
    editor.query.set('min_recovery_mask_score')
    root.update()
    path = 'pose.mask.min_recovery_mask_score'
    assert editor.path == path
    assert editor.tree.item(path, 'text') == '★ min_recovery_mask_score'
    assert 'regenerates candidates' in editor.help.get()
    editor.commit('0.71')
    editor.commit('0.71')
    assert changes == [path]
    assert editor.tree.item(path, 'text') == '★ min_recovery_mask_score'
    assert 'changed' in editor.tree.item(path, 'tags')
    editor.copy_diff()
    assert yaml.safe_load(root.clipboard_get()) == {'pose': {'mask': {'min_recovery_mask_score': .71}}}
    editor.auto.invoke()
    assert settings.value(path) is None
    editor.undo()
    assert settings.value(path) == .71
    editor.reset()
    assert settings.value(path) is None


def test_mask_parameter_help_tracks_backend_and_preserves_yaml_description():
    from stash_ai.recognition.config import load
    from stash_ai.recognition.config_help import HELP
    from stash_ai.recognition.tune_editor import Settings, parameter_help

    settings = Settings(load(Path(__file__).resolve().parents[1] / 'facial_recognition.yml'))
    path = 'pose.mask.min_mask_score'
    settings.edit('pose.mask.backend', 'sam3')
    assert 'recorded candidate' in parameter_help(path, settings)
    settings.edit('pose.mask.backend', 'rfdetr_seg_large')
    assert 'full detection' in parameter_help(path, settings)
    assert parameter_help(path, settings).endswith(HELP[path])
    assert 'Run detection' in parameter_help('pose.mask.apply_to.box_expansion', settings)


def test_live_masks_edit_only_b_and_discard_late_preview(root):
    from types import SimpleNamespace
    import numpy as np
    from PIL import Image
    from stash_ai.recognition.config import load
    from stash_ai.recognition.tune_editor import Settings
    from stash_ai.recognition.tune_mask_candidate import MaskSample
    from stash_ai.recognition.tune_mask_view import LiveMasks

    panel = LiveMasks(root, pytest.fail)
    panel.pack(fill='both', expand=True)
    config = load(Path(__file__).resolve().parents[1] / 'facial_recognition.yml')
    a, b = Settings(config), Settings(config)
    raw = np.zeros((40, 80), bool)
    raw[8:26, 12:31] = True
    raw[31:34, 35:39] = True
    own = np.array([[20., 15.]])
    sample = MaskSample('P0', raw.shape, np.packbits(raw).tobytes(), .98, (0, 0, 80, 40),
                        own, own, np.empty((0, 2)), np.empty((0, 2, 2)))
    history = SimpleNamespace(samples=(sample,))
    def finish():
        deadline = time.monotonic() + 5
        while any(w.future is not None for w in panel.workers.values()):
            assert time.monotonic() < deadline
            panel.poll()
            root.update()
            time.sleep(.002)
    try:
        with Image.new('RGB', (80, 40)) as image:
            panel.configure_panel('B', True)
            panel.activate(True)
            for name, cfg in (('A', a), ('B', b)):
                cfg.edit('pose.mask.max_island_gap_fraction', '0')
                panel.set_samples(name, history, cfg, image)
            finish()
            for size in (14, 8, 13):
                b.edit('pose.mask.min_island_pixels', str(size))
                panel.request('B')
            finish()
            assert panel.details['A'][1][32, 36]
            assert not panel.details['B'][1][32, 36]
            panel.request('B')
            panel.clear('B')
            finish()
            assert 'B' not in panel.details
    finally:
        panel.close()


def test_prompt_edits_coalesce_and_full_verification_bypasses_preview(root):
    from types import SimpleNamespace
    from PIL import Image
    from stash_ai.recognition.config import load
    from stash_ai.recognition.tune_window import Tuner

    config = load(Path(__file__).resolve().parents[1] / 'facial_recognition.yml', detection_preview=True)
    calls = []
    token = object()
    class Model:
        def regenerate_masks(self, frame, selection, cfg):
            assert selection is token
            calls.append(('mask', cfg.data['sapiensid']['pose']['refinement']['min_prompt_points']))
            return SimpleNamespace(samples=(), replay_token=token)

        def render(self, frame, cfg):
            calls.append(('full', frame.index))
            return frame.image, dict(faces=[], people=[])

        def close(self):
            pass

    ui = Tuner(root, config, object(), detector=Model())
    try:
        ui.frame = SimpleNamespace(image=Image.new('RGB', (80, 40)), index=7)
        ui.live.set_samples('A', SimpleNamespace(samples=(), replay_token=token), ui.settings['A'], ui.frame.image)
        ui.editor.query.set('pose.mask.min_prompt_points')
        for count in (2, 3, 4):
            ui.editor.commit(str(count))
        ui.generation_due['A'] = 0
        ui.start_generation()
        settle(ui)
        assert calls == [('mask', 4)]
        assert not ui.cache and not ui.generation_due
        ui.verify_masks()
        settle(ui)
        assert calls == [('mask', 4), ('full', 7)]
        assert 'A' in ui.cache
    finally:
        ui.close()


def test_worker_async_close_queues_one_release_behind_running_inference():
    from stash_ai.recognition.tune_worker import Worker
    from threading import Event, get_ident
    entered, unblock = Event(), Event()
    calls = []
    worker = Worker('async-close')
    def infer():
        calls.append(get_ident())
        entered.set()
        assert unblock.wait(5)
    try:
        worker.request(infer, pytest.fail, pytest.fail)
        assert entered.wait(5)
        closed = worker.close(lambda: calls.append(get_ident()), wait=False)
        assert closed is worker.close(pytest.fail, wait=False)
        assert not closed.done()
    finally:
        unblock.set()
    closed.result(timeout=5)
    worker.poll()
    assert len(calls) == 2 and calls[0] == calls[1]


@pytest.mark.parametrize(('path', 'maximum'), [('face.quality.min_sharpness', 100000),
                                               ('body.collection.min_sharpness', 1000000)])
def test_legacy_sharpness_text_and_yaml_share_domain_without_extending_slider(tmp_path, monkeypatch, path, maximum):
    pytest.importorskip('tkinter')
    from stash_ai.recognition.config import load
    from stash_ai.recognition.config_help import HELP
    from stash_ai.recognition.config_layout import get, v2_document
    from stash_ai.recognition.tune_editor import Settings, bounds

    source = tmp_path/'config.yml'
    source.write_text('version: 2\nface: {quality: {sharpness_metric: raw}}\n')
    settings = Settings(load(source))
    monkeypatch.setitem(HELP, path, 'Translated operator help (0..1).')
    assert bounds(path) == (0, 100)
    for value in (150, maximum):
        settings.edit(path, str(value))
        assert get(v2_document(settings.effective().data), path) == value
    with pytest.raises(ValueError):
        settings.edit(path, str(maximum + 1))


def test_all_numeric_tuner_fields_have_typed_domains():
    pytest.importorskip('tkinter')
    from stash_ai.recognition.config import load
    from stash_ai.recognition.parameter_domains import DETECTION_FIELDS
    from stash_ai.recognition.tune_editor import Settings

    settings = Settings(load(Path(__file__).resolve().parents[1] / 'facial_recognition.yml'))
    for path, value in settings.base.items():
        if value is None or type(value) in (float, int):
            assert path in DETECTION_FIELDS


def test_rf_negative_mask_controls_and_yaml_diff(root):
    import yaml
    from stash_ai.recognition.config import load
    from stash_ai.recognition.tune_editor import ParameterEditor, Settings

    settings = Settings(load(Path(__file__).resolve().parents[1] / 'facial_recognition.yml'))
    changes = []
    editor = ParameterEditor(root, settings, changes.append, pytest.fail)
    editor.pack()
    prefix = 'pose.mask.rf_negative_mask.'
    for key in ('enabled', 'mode', 'max_removed_fraction'):
        editor.query.set(prefix + key)
        root.update()
        assert editor.path == prefix + key
        if key == 'enabled':
            editor.toggle.invoke()
        elif key == 'mode':
            assert tuple(editor.value_input.cget('values')) == ('adaptive', 'rejected')
            editor.commit('rejected')
        else:
            assert editor.scale.grid_info()
            editor.commit('0.4')
    editor.copy_diff()
    assert yaml.safe_load(root.clipboard_get()) == {'pose': {'mask': {'rf_negative_mask': {
        'enabled': True, 'mode': 'rejected', 'max_removed_fraction': .4}}}}
    assert settings.effective().data['sapiensid']['pose']['refinement']['rf_negative_max_removed_fraction'] == .4
