from types import SimpleNamespace
import json

import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import rf_workflow
from stash_ai.recognition.rf_selection import Decoder
from stash_ai.recognition.fragmentation_records import quality_record
from stash_ai.recognition.kim_retry_outcomes import stages
from tests.test_recognition_rf_workflow import BOX, pipeline, mask, rf


@pytest.mark.parametrize('case', ['clean','overlap','negative','lost','contested','no_peer',
                                  'low_peer','foreign_after_cleanup','budget'])
def test_foreign_core_requires_new_isolated_instance(monkeypatch, case):
    settings = pipeline(rf_roi_padding=0., rf_sam_fallback=False).settings
    settings.update(max_retry_jobs_per_cue=0 if case == 'budget' else 1, min_mask_score=.45)
    monkeypatch.setattr(rf_workflow, 'isolated_mask_policy', lambda _: (True,10,3))
    original = rf.Proposal(1, mask(20,100), .7)
    peer = rf.Proposal(2, mask(80,120), .1 if case == 'low_peer' else .9)
    if case == 'contested':
        peer.mask[40,30] = True
    new = mask()
    if case == 'overlap':
        new[41,85] = True
    if case == 'negative':
        new[40,90] = True
    if case == 'lost':
        new[40,30] = False
    calls = []
    def extract(workflow, image, roi):
        calls.append(roi)
        assert image.getpixel((90,40)) == (255,255,255)
        return [rf.Proposal(3, new, .99)]
    monkeypatch.setattr(rf_workflow, 'extract', extract)
    with Image.new('RGB',(160,100)) as image:
        state = SimpleNamespace(bounds=[BOX,[80,10,120,90]], matches={0:original,1:peer},
            settings=settings, image=image, workflow=SimpleNamespace(), pool=[original,peer],
            size=image.size, indices=[0,1], trace=[{},{}])
        if case == 'no_peer':
            del state.matches[1]
        def assess(value):
            pixels, score = value
            reason = 'foreign_core_in_mask' if score < .9 else None
            return (False,score), pixels, BOX, reason, dict(foreign_prompt_hits=int(case=='foreign_after_cleanup'))
        _, checks, _ = Decoder(state).select(0, assess, np.array([[30.,40.],[40.,50.]]),
                np.array([[90.,40.]]), dict(support_indices=[5,11]))
        assert (checks[0][3] is None) == (case == 'clean')
        assert len(calls) == int(case not in ('contested','no_peer','low_peer','budget'))
        assert image.getpixel((90,40)) == (0,0,0) and original.mask[40,90]
        retry = state.trace[0].get('local_retry', {})
        q = quality_record(dict(rf_local_retry=dict(retry, mask_valid=True, kim_available=True),
            rf_quality=dict(foreground=True, kim_retry_skip=state.trace[0].get('kim_retry_skip'))))
        labels = set(stages(dict(kind='body', quality=q)))
        assert ('peer.collected' in labels) == (case == 'clean')
        assert 'supported.attempt' not in labels
        if case == 'no_peer':
            assert 'skip.unresolved_peer' in labels


def test_tight_box_after_failed_padded_instance_search(monkeypatch):
    from stash_ai.recognition.rf_mask_lifecycle import retry_supported
    settings = pipeline(rf_roi_padding=.2, rf_sam_fallback=False).settings
    monkeypatch.setattr(rf_workflow,'isolated_mask_policy',lambda _: (True,10,3))
    calls = []
    def extract(workflow, image, roi):
        calls.append(roi)
        return [rf.Proposal(3,mask(),.99)]
    monkeypatch.setattr(rf_workflow, 'extract', extract)
    with Image.new('RGB',(160,100)) as image:
        state = SimpleNamespace(bounds=[BOX], matches={}, settings=settings, image=image,
            workflow=SimpleNamespace(), size=image.size, trace=[dict(local_retry=dict(kind='isolated',result='unchanged'))])
        result = retry_supported(state,0,np.array([[30.,40.],[40.,50.]]),[],
                                 dict(support_indices=[0,5]),'no_person_instances')
        assert result and calls == [list(BOX)]
        assert result[-1]['prior_result'] == 'unchanged'


def test_absent_probe_is_not_a_vote():
    from stash_ai.recognition.owner_probe import review
    config = SimpleNamespace(data=dict(sapiensid=dict(collection=dict(foreground_probe='audit'))))
    q = dict(foreground_probe=dict(mode='audit',extra_calls=1))
    d = {'x': {}}
    review([dict(id='x',quality=json.dumps(dict(quality=q)))],d,None,config=config)
    assert d['x']['owner_probe'] == dict(status='vector_unavailable')
