"""Profile actual scheduler boundaries without network access or a GPU."""

import json
from types import SimpleNamespace

import pytest

from stash_ai.recognition import profiling
from stash_ai.recognition.adaptive_gpu import Batches
from stash_ai.recognition.command_profile import Capture
from tests.test_recognition_command_profile import Probe


def _histogram(counts):
    return {int(key.removeprefix('sapiens_pose_batch_')): value
            for key, value in counts.items() if key.startswith('sapiens_pose_batch_')}


def test_cli_measures_source_frames_and_actual_model_calls(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    from tests.test_recognition_run import setup
    from stash_ai.recognition import sapiens_pose, sapiensid_backend
    from stash_ai.recognition.cli import main
    from stash_ai.recognition.database import FaceDatabase

    config, _, services, _ = setup(tmp_path, monkeypatch)
    with config.source_path.open('a') as f:
        f.write("""
models: {device: cpu}
execution: {gpu_model_policy: sequential, profile_rebuild: false, checkpoint_cues: 2}
sapiensid:
  enabled: true
  collection: {enabled: true, min_sharpness: 0, measure_kim_blur: false}
  identities: {anchor_min_sharpness: 0}
  pose: {backend: sapiens, batch_size: 4, sapiens_batch_size: 4}
""")
    sizes = []

    def detect(source, **options):
        def boxes(n):
            return SimpleNamespace(boxes=SimpleNamespace(
                xyxy=torch.tensor([[i * 40, 0, i * 40 + 40, 150] for i in range(n)]).reshape(n, 4),
                conf=torch.full((n,), .9)))
        assert len(source) == 3
        return [boxes(n) for n in (0, 2, 3)]

    def network(batch):
        sizes.append(len(batch))
        return torch.zeros(len(batch), 17, 256, 192)

    monkeypatch.setattr(sapiensid_backend, 'load_pose', lambda *_: SimpleNamespace(predict=detect))
    monkeypatch.setattr(sapiens_pose, 'load', lambda *_: sapiens_pose.SapiensPose(
        network, device='cpu', batch_size=4, compact_head=True))
    output = tmp_path / 'report.json'
    args = ['run', '--scene-id', '1', '--face-config', str(config.source_path), '--progress-style', 'off',
            '--profile-json', str(output)]
    assert main(args, services=services) == 0
    data = json.loads(output.read_text())['inference_profile']
    counts, pose = data['counts'], data['sapiens_pose']
    assert sizes == [4, 1]
    assert _histogram(counts) == {1: 1, 2: 0, 3: 0, 4: 1}
    assert counts['sapiens_pose_batches'] == 2 and counts['sapiens_pose_people'] == 5
    assert counts['sapiens_pose_source_frames'] == 3
    assert pose['configured_batch_size'] == 4
    assert pose['mean_detected_boxes_per_frame'] == pose['mean_requested_crops_per_frame'] == round(5 / 3, 6)
    assert pose['mean_processed_crops_per_frame'] == round(5 / 3, 6)
    assert pose['mean_model_calls_per_frame'] == round(2 / 3, 6)
    assert pose['mean_crops_per_model_call'] == 2.5
    assert pose['batch_fill_ratio'] == .625 and pose['partial_batch_calls'] == 1
    window, = pose['collection_windows']
    assert (window['progress_before'], window['progress_after']) == (0, 3)
    assert window['stage_seconds']['body_sqlite_checkpoint'] > 0
    assert window['stage_seconds']['pose_estimation'] > 0
    with FaceDatabase(config.database) as state:
        summary = json.loads(state.connection.execute('SELECT summary FROM runs').fetchone()[0])
        assert 'pipeline_profile' not in summary
    assert pose['settings']['checkpoint_cues'] == 2
    assert pose['by_pass']['first_pass']['model_calls'] == 2
    assert str(tmp_path) not in output.read_text()


def test_completed_forwards_by_stage_and_oom_reductions():
    torch = pytest.importorskip('torch')
    capture = Capture(Probe())
    batches = Batches(4, 'Sapiens Pose')

    def infer(values):
        if len(values) > 2:
            raise torch.cuda.OutOfMemoryError('simulate smaller batches')
        return values

    with capture.recording('test'), profiling.pipeline_scope(True, sapiens_pose_batch_size=4):
        profiling.pipeline_count('sapiens_pose_source_frames', 3)
        with profiling.pipeline_timing('rf_mask_first'):
            batches.run(range(4), list, 'cpu')
            with profiling.pipeline_timing('rf_rotation_predict'):
                assert batches.run(range(5), infer, 'cuda') == list(range(5))
            with profiling.pipeline_timing('rf_temporal_window'):
                batches.run(range(2), list, 'cpu')
        with profiling.pipeline_timing('pmpose_masked_second_pass'):
            batches.run(range(3), list, 'cpu')
        Batches(1, 'SapiensID').run([1], list, 'cpu')
    counts = capture.inference_profile['counts']
    pose = capture.inference_profile['sapiens_pose']
    assert _histogram(counts) == {1: 2, 2: 4, 3: 0, 4: 1}
    assert counts['sapiens_pose_batches'] == 7 and counts['sapiens_pose_people'] == 14
    assert counts['sapiens_pose_oom_retries'] == 1 and counts['sapiensid_batch_1'] == 1
    assert pose['partial_batch_calls'] == 6 and pose['batch_fill_ratio'] == .5
    assert {k: v['model_calls'] for k, v in pose['by_pass'].items()} == {
        'first_pass': 1, 'rotations': 3, 'neighbours': 1, 'masked_second_pass': 2}
    assert pose['by_pass']['rotations']['min_effective_batch_limit'] == 2
    assert pose['by_pass']['rotations']['full_calls_at_reduced_limit'] == 2


@pytest.mark.parametrize('frames, expected', [(0, None), (6, 0.)])
def test_no_work_or_fully_cached_reports_empty_buckets_without_false_calls(frames, expected):
    capture = Capture(Probe())
    with capture.recording('test'), profiling.pipeline_scope(True, sapiens_pose_batch_size=16):
        profiling.pipeline_count('sapiens_pose_source_frames', frames)
        profiling.pipeline_count('inference_pose_hits', frames)
    data = capture.inference_profile
    assert _histogram(data['counts']) == dict.fromkeys(range(1, 17), 0)
    assert data['counts']['sapiens_pose_batches'] == data['counts']['sapiens_pose_people'] == 0
    assert data['sapiens_pose']['mean_model_calls_per_frame'] == expected
    assert data['sapiens_pose']['mean_processed_crops_per_frame'] == expected
    assert data['sapiens_pose']['batch_fill_ratio'] is None
    assert data['sapiens_pose']['mean_crops_per_model_call'] is None


def test_raw_pose_cache_and_neighbours_do_not_inflate_frame_counts(tmp_path, monkeypatch):
    from contextlib import closing
    from PIL import Image
    import numpy as np
    from stash_ai.recognition import sapiens_pose, sapiensid_backend
    from stash_ai.recognition.inference_cache import Store, using
    from tests.test_recognition_sapiens_pose import configuration
    from tests.test_recognition_pose_refinement import pose_points, BOX
    torch = pytest.importorskip('torch')
    config = configuration(tmp_path, sapiens_batch_size=4)
    config.data['sapiensid']['collection']['enabled'] = True
    batches = Batches(4, 'Sapiens Pose')
    def predict(frames):
        batches.run(range(sum(len(boxes) for _, boxes in frames)), list, 'cpu')
        return [(pose_points()[None], np.full((1, 17), .9)) for _ in frames]
    monkeypatch.setattr(sapiens_pose, 'load', lambda *_: SimpleNamespace(predict_many=predict))
    monkeypatch.setattr(sapiensid_backend, 'load_pose', lambda *_: None)
    boxes = SimpleNamespace(xyxy=torch.tensor([BOX]), conf=torch.tensor([.95]))
    capture = Capture(Probe())
    with closing(Store(tmp_path / 'cache', 2**20)) as store, using(store), Image.new('RGB', (160, 100)) as im:
        with closing(sapiensid_backend.SapiensIDFaces(config, {}, load_identity=False, load_detector=False)) as model:
            with capture.recording('test'), profiling.pipeline_scope(True, sapiens_pose_batch_size=4):
                model.detect(im, faces=[], _result=SimpleNamespace(boxes=boxes))
                model.detect(im, faces=[], force_pose=True, _defer=[], _result=SimpleNamespace(boxes=boxes))
                model.pose_refiner.model.predict_many([(im, [BOX])])
    data = capture.inference_profile
    assert data['counts']['sapiens_pose_source_frames'] == data['counts']['sapiens_pose_detected_boxes'] == 1
    assert data['counts']['inference_raw_sapiens_box_hits'] == 1
    assert data['sapiens_pose']['mean_requested_crops_per_frame'] == 2
    assert data['sapiens_pose']['mean_processed_crops_per_frame'] == 1


def test_collection_windows_compare_before_and_after_a_stall_without_splitting_batches(monkeypatch):
    from stash_ai.recognition import command_profile, sapiens_pose_profile
    now = [0.]
    monkeypatch.setattr(sapiens_pose_profile, 'perf_counter', lambda: now[0])
    monkeypatch.setattr(command_profile, 'SAMPLE_SECONDS', 60)
    capture = Capture(Probe())
    with capture.recording('test'), profiling.pipeline_scope(True, sapiens_pose_batch_size=4):
        profile = capture.sapiens_pose
        profile.start_collection(121)
        for i in range(120):
            now[0] += .125 if i < 100 else .5
            profiling.pipeline_count('sapiens_pose_source_frames')
            profiling.pipeline_count('sapiens_pose_requested_crops', 2)
            if i < 100:
                profiling.pipeline_count('inference_raw_sapiens_box_hits', 2)
            else:
                profiling.pipeline_count('inference_raw_sapiens_box_misses', 2)
                profiling.pipeline_count('sapiens_pose_batch_2')
            if i == 98:
                with profiling.pipeline_timing('body_sqlite_checkpoint'):
                    pass
                profile.observe({'torch_reserved_bytes': 400, 'secret': 12})
            profile.advance(queued=(i + 1) % 4 != 0)
        profile.advance(queued=True)
        profiling.pipeline_count('sapiens_pose_source_frames')
        profiling.pipeline_count('sapiens_pose_batch_1')
        now[0] += 1
        profile.end_collection()
        # With detector batches of 8 the profiler must wait for cue 24.
        profile.start_collection(30)
        for i in range(30):
            now[0] += .25
            profile.advance(queued=(i + 1) % 8 != 0)
        profile.end_collection()
    report = capture.inference_profile['sapiens_pose']
    rows = report['collection_windows']
    assert [r['progress_after'] for r in rows] == [20, 40, 60, 80, 100, 120, 121, 24, 30]
    before, after = rows[4:6]
    assert before['cues_per_second'] == 8 and after['cues_per_second'] == 2
    assert before['counts']['inference_raw_sapiens_box_hits'] == 40
    assert before['mean_processed_crops_per_frame'] == 0
    assert before['peak'] == {'torch_reserved_bytes': 400}
    assert 'body_sqlite_checkpoint' in before['stage_seconds']
    assert 'body_sqlite_checkpoint' not in after['stage_seconds'] and 'peak' not in after
    assert after['mean_processed_crops_per_frame'] == 2 and after['mean_model_calls_per_frame'] == 1
    assert after['counts']['inference_raw_sapiens_box_misses'] == 40
    assert after['counts']['sapiens_pose_batch_2'] == 20
    assert rows[6]['counts']['sapiens_pose_batch_1'] == 1
    assert rows[7]['collection'] == 2 and rows[7]['progress_before'] == 0
    assert report['omitted_windows'] == 0


def test_bounded_report_keeps_start_and_interrupted_tail(tmp_path):
    from stash_ai.recognition import command_profile
    from tests.test_recognition_sapiens_pose import configuration
    config = configuration(tmp_path)
    args = SimpleNamespace(command='run', profile_json=tmp_path / 'partial.json')

    def interrupt():
        with profiling.pipeline_scope(True, sapiens_pose_batch_size=4):
            profile = profiling.file_profile.get().sapiens_pose
            profile.start_collection(900)
            try:
                for _ in range(801):
                    profiling.pipeline_count('sapiens_pose_source_frames')
                    profile.advance(queued=False)
                raise KeyboardInterrupt('private')
            finally:
                profile.end_collection()

    with pytest.raises(KeyboardInterrupt):
        command_profile.execute(args, config, interrupt)
    result = json.loads(args.profile_json.read_text())
    assert result['outcome'] == 'interrupted'
    report = result['inference_profile']['sapiens_pose']
    rows = report['collection_windows']
    assert len(rows) == 32 and report['omitted_windows'] == 9
    assert rows[0]['progress_before'] == 0
    assert rows[-1]['progress_after'] == 801 and rows[-1]['incomplete']
    assert result['inference_profile']['counts']['sapiens_pose_source_frames'] == 801
    assert 'private' not in args.profile_json.read_text()
    assert args.profile_json.stat().st_size < 1_000_000
