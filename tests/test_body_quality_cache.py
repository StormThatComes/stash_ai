"""Measure the same masked crop across cold, warm and partially invalidated runs."""
from contextlib import closing
from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import body_collection, body_quality_cache, rf_workflow
from stash_ai.recognition.inference_cache import Store, using
from stash_ai.recognition.profiling import pipeline_scope, pipeline_snapshot
from stash_ai.recognition.rf_instances import Proposal
from stash_ai.recognition.rf_contact_retry import retry
from tests.test_recognition_body_mask_overlap import person
from tests.test_recognition_rf_workflow import pipeline, mask


def test_reopen_after_one_measurement_revision_preserves_other_results(tmp_path, monkeypatch):
    policy = dict(min_person_pixels=1, min_keypoints=1, min_sharpness=0, max_overlap=1)
    region = np.indices((96, 80))[1] < 60
    row = person([0, 0, 80, 96], region)
    details = row['pose_refinement']
    details['encoder_mask'] = details['overlap_mask']
    rgb = np.random.default_rng(42).integers(0, 256, (96, 80, 3), dtype=np.uint8)

    def evaluate(cached=True):
        with Image.fromarray(rgb) as image, pipeline_scope(True):
            if cached:
                with closing(Store(tmp_path/'cache', 16*1024**2)) as cache, using(cache):
                    result = body_collection.quality(image, row, [row], policy)
            else:
                result = body_collection.quality(image, row, [row], policy)
            return result, pipeline_snapshot()

    original, _ = evaluate(False)
    cold, first = evaluate()
    warm, second = evaluate()
    assert original == cold == warm
    assert first['counts']['inference_body_quality_misses'] == 1
    assert second['counts']['inference_body_quality_hits'] == 1
    assert second['counts']['inference_body_quality_signature_hits'] == 1
    assert 'body_quality_prepare' in first['stages'] and 'body_quality_prepare' not in second['stages']
    assert 'body_quality_signature' not in second['stages']

    monkeypatch.setattr(body_quality_cache, 'EDGES', body_quality_cache.EDGES + 1)
    updated, third = evaluate()
    assert updated == original
    assert third['counts']['inference_body_quality_blur_hits'] == 1
    assert 'body_quality_detail' not in third['stages'] and 'body_quality_edges' in third['stages']

    monkeypatch.setattr(body_quality_cache, 'BLUR', body_quality_cache.BLUR + 1)
    updated, fourth = evaluate()
    assert updated == original
    assert fourth['counts']['inference_body_quality_edges_hits'] == 1
    assert 'body_quality_detail' in fourth['stages'] and 'body_quality_edges' not in fourth['stages']

    details['encoder_mask'] = person(row['bounds'], ~region)['pose_refinement']['overlap_mask']
    changed, fifth = evaluate()
    assert changed == evaluate(False)[0]
    assert changed[0]['pixel_digest'] != original[0]['pixel_digest']
    assert changed[0]['source_pixel_digest'] == original[0]['source_pixel_digest']
    for part in ('blur', 'edges', 'signature'):
        assert fifth['counts']['inference_body_quality_' + part + '_misses'] == 1


@pytest.mark.parametrize('case', ['insufficient_free_area', 'no_face_support', 'matched', 'skip_no_free_face'])
def test_targeted_retry_preconditions_and_costs(monkeypatch, case):
    model = pipeline(rf_roi_padding=0., rf_rotation='off')
    collection = dict(enabled=True, measure_kim_blur=True, min_person_pixels=30)
    model.config = SimpleNamespace(data=dict(sapiensid=dict(collection=collection, pose=dict(refinement=model.settings))))
    with Image.new('RGB', (160, 100)) as image, pipeline_scope(True):
        frame = rf_workflow.Frame(model, image, [[20, 10, 60, 90], [55, 10, 105, 90]])
        frame.active = {0, 1}
        peer = Proposal(7, mask(20, 60), .99)
        if case == 'insufficient_free_area':
            peer.mask[10:90, 55:105] = True
            peer.mask[35, 75] = False
        frame.matches, frame.margins = {0: peer}, {0: .5}
        faces = [SimpleNamespace(box=(70, 30, 10, 10))] if case != 'skip_no_free_face' else []
        monkeypatch.setattr(rf_workflow, 'faces_for', lambda im: faces)
        candidate = mask(80 if case == 'no_face_support' else 62, 105)
        monkeypatch.setattr(rf_workflow, 'extract', lambda *args: [Proposal(8, candidate, .99)])
        retry(frame, None)
        assert frame.matches[0] is peer and (1 in frame.matches) == (case == 'matched')
        profile = pipeline_snapshot()
        assert profile['counts']['rf_retry_targeted_contact_' + case] == 1
        assert ('rf_targeted_extract' in profile['stages']) == (case in ('no_face_support', 'matched'))
        assert ('rf_targeted_match' in profile['stages']) == (case == 'matched')


def test_profile_separates_worker_time_from_consumer_wait():
    from stash_ai.recognition.command_profile import Capture
    from stash_ai.recognition.scan_pipeline import CpuStage
    from stash_ai.recognition.profiling import pipeline_timing
    from tests.test_recognition_command_profile import Probe

    def measure(image, sample):
        with pipeline_timing('body_quality_prepare'):
            return sample

    capture = Capture(Probe())
    with capture.recording('test'), pipeline_scope(True), Image.new('RGB', (32, 32)) as image:
        with closing(CpuStage(2, 1024**2)) as stage:
            assert stage.submit(measure, image, 1).result() == 1
    profile = capture.inference_profile
    assert profile['body_quality_worker_stages']['body_quality_prepare']['calls'] == 1
    assert profile['host_stages']['pixel_wait/body_quality']['calls'] == 1
    assert 'body_quality_prepare' not in profile['host_stages']
