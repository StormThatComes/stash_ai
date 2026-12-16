import json
from types import SimpleNamespace
import numpy as np
import pytest

from stash_ai.recognition import bank_evidence as audit
from stash_ai.recognition.body_identity import Scores
from stash_ai.recognition.fragmentation_records import comparison, obs, quality_record


@pytest.mark.parametrize('penalty', [0., .1])
def test_extremes_include_witnesses_beyond_first_eight_without_extra_dots(penalty):
    config = SimpleNamespace(data={'sapiensid': {'identities': {'mixed_mask_score_penalty': penalty},
        'execution': {'max_witness_comparisons': 20, 'reference_bytes': 1<<20}}})
    scores = Scores(config)
    def row(i, score):
        return dict(id='raw-sample-'+str(i), _vector=np.array([score,0],dtype=np.float32),
                    quality='{}', embedding_foreground='masked' if i==8 else 'full')
    query = row(10,1)
    bank = [row(i,.5) for i in range(8)] + [row(8,.1),row(9,.9)]
    frozen = SimpleNamespace(scores=scores,rank=lambda r,g:scores.compare([r], bank))
    primary,trace = audit.rank(query,frozen,None)
    spent = scores.count
    proof = audit.describe(scores, bank, trace)
    assert scores.count == spent and scores.trace is None
    assert proof['weakest_score'] == primary[1] and primary==scores.compare([query], bank)
    exported = comparison(dict(bank_evidence=proof))['bank_evidence']
    assert exported['bank_size']==10 and exported['weakest']==obs(bank[8]['id'])
    assert exported['strongest']==obs(bank[9]['id']) and 'raw-sample' not in json.dumps(exported)


def test_mask_projection_excludes_pixels_and_coordinates():
    record = dict(bounds=[0,3,7,9], detector_bounds=[1,4,6,9], mask_pixels=22,
                  encoder_mask='secret', foreign_prompt_hits=1)
    assert audit.mask_stats({'pose_refinement':record}) == dict(bounds_area=42,
        detector_bounds_area=25,mask_pixels=22,foreign_prompt_hits=1)
    assert quality_record(dict(embedding_foreground='full', embedding_mask_reason='disabled')) == dict(
        embedding_foreground='full',embedding_mask_reason='disabled')
