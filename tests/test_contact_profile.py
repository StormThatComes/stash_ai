from contextlib import nullcontext
import json
from zipfile import ZipFile

import pytest

from benchmarks.contact_outcomes import report
from stash_ai.recognition import profiling
from stash_ai.recognition.contact_profile import forward, summary, changed


def test_separate_time_calls_errors_units_and_legacy_runs():
    assert summary(dict(counts=dict(refinement_retry_jobs_rf_contact_mesh=1))) is None
    with profiling.pipeline_scope(True):
        with forward('sam3d', 'cpu'):
            profiling.pipeline_count('refinement_retry_jobs_rf_contact_mesh', 2)
        with pytest.raises(ValueError), forward('rtmo', 'cpu'):
            raise ValueError('failure')
        with forward('parts', 'cpu'):
            pass
        results = summary(profiling.pipeline_snapshot())['models']
    assert results['sam3d']['calls']==1 and results['sam3d']['retry_units']==2
    assert results['sam3d']['thread_cpu_seconds'] >= 0 and results['sam3d']['cuda_samples']==0
    assert results['rtmo']['errors']==1 and results['parts']['calls']==1


def test_sampled_device_and_process_maxima(monkeypatch):
    torch = pytest.importorskip('torch')

    class Event:
        def __init__(self, **kwargs): pass
        def record(self): pass
        def query(self): return True
        def elapsed_time(self, other): return 3.

    monkeypatch.setattr(torch.cuda, 'Event', Event)
    monkeypatch.setattr(torch.cuda, 'device', lambda dev:nullcontext())
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda dev:14)
    monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda dev:15)
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda dev:20)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda dev:(4,40))
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda:pytest.fail('forced synchronization'))
    with profiling.pipeline_scope(True, cuda_sample_every=2):
        for i in range(3):
            with forward('fov', 'cuda'):
                pass
        result = summary(profiling.pipeline_snapshot())['models']['fov']
    assert result['calls']==3 and result['cuda_samples']==2
    assert result['cuda_sample_seconds']==pytest.approx(.006)
    assert result['allocated_sample_max']==14 and result['device_used_sample_max']==36
    assert result['process_allocation_peak']==20


def test_count_selected_mask_once_and_only_credit_explicit_labels(tmp_path):
    ref = dict(mask_valid=True, mask_instance=1, rf_mesh_generation=dict(mesh_backend='sam3d',fov_used=True),
               rf_negative=dict(source='mesh',result='applied',query=1,digest='secret',removed_pixels=8))
    assert changed(dict(ref,mask_conflict=True))=={}
    assert changed(dict(ref,mask_instance=0))=={}
    assert changed(dict(ref,rf_mesh_generation={'mesh_backend':'anny'}))=={}
    masks = changed(ref)
    assert masks==dict(changed_sam3d=True,changed_fov=True)
    for n in (0,1):
        ids = ['new'+str(n),'other','excluded','ambiguous']
        goals = dict(groups=[dict(index=0,members=[dict(identity='a')])],
                     positive_observations=[dict(group=0, physical_sample=[ids[0],ids[3]])],
                     observation_exclusions=[dict(group=0, physical_sample=[ids[2]])])
        rows = [dict(kind='body', id=k, mask_stats=masks if n else {}, member='a' if n else None,
                     control=dict(frame='frame'+str(i),detector=[1,1,6,6])) for i,k in enumerate(ids)]
        if not n:
            rows.append(dict(rows[-1],id='dup'))
        with ZipFile(tmp_path/f'{n}.zip','w') as archive:
            archive.writestr('goals.json',json.dumps(goals))
            archive.writestr('runs.json',json.dumps(dict(retained=[])))
            archive.writestr('observations.jsonl','\n'.join(map(json.dumps,rows)))
    counts = report(tmp_path/'1.zip',tmp_path/'0.zip')['corrections']
    assert counts['sam3d']==counts['fov']
    assert counts['fov']==dict(changed_masks=4, correct=2, excluded=1, unlabelled=1,
                               paired=1,gained_correct=1,lost_correct=0,unscored=3)
