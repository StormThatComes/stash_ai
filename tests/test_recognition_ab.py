from pathlib import Path
import pytest
import yaml
from benchmarks.recognition_ab import comparison, generate
from stash_ai.recognition.config import load


def test_policies_are_isolated_and_change_one_control(tmp_path):
    base = Path(__file__).resolve().parents[1]
    source = yaml.safe_load((base/'facial_recognition.yml').read_text(encoding='utf-8'))
    if 'execution_file' in source:
        source['execution'] = yaml.safe_load((base/source.pop('execution_file')).read_text(encoding='utf-8'))['execution']
    source['pose']['estimator']['backend']='pmpose'
    source['pose']['mask'].update(enabled=True,rf_mask_first=True,backend='rfdetr_seg_large')
    path = tmp_path/'seed.yml'
    path.write_text(yaml.safe_dump(source), encoding='utf-8')
    policies = [load(p) for p in generate(path)]
    assert len({c.database for c in policies})==4
    settings = [c.data['execution'] for c in policies]
    assert [s['sequential_scene_batch_size'] for s in settings]==[1,1,1,2]
    assert [s['pmpose_precision'] for s in settings]==['fp32','fp32','fp16','fp32']
    assert all(s['profile_cuda_every']==20 and s['pmpose_fused_flip'] for s in settings)
    assert [c.data['sapiensid']['pose']['refinement']['rf_rotation'] for c in policies]==[
        'adaptive','targeted','adaptive','adaptive']
    with pytest.raises(FileExistsError):
        list(generate(path))


def test_unmatched_workloads_and_missing_telemetry():
    report = dict(plan='goal',missing_labels=0,incomplete=0,metrics={},contact={})
    sample = dict(report=report,source='abc',seconds=10,counts=dict(pose_cues=2,face_cues=2,scenes_processed=1),
                  device_peak_bytes=None,quality={})
    outcome = comparison(sample,dict(sample,seconds=8))
    assert outcome['speedup']==1.25 and outcome['device_peak_delta_bytes'] is None
    for changes in (dict(source='other'),dict(report=dict(report,plan='other')),dict(counts={})):
        with pytest.raises(ValueError):
            comparison(sample,dict(sample,**changes))
