import json
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from benchmarks.weak_bank_review import review
from stash_ai.recognition.bank_evidence import compare_influence, influence
from stash_ai.recognition.fragmentation_records import comparison
from tests.test_contact_body_claims import body


def test_distinct_support_and_admissibility_are_separate():
    scores = SimpleNamespace(mask_penalty=0, _digest=lambda x: x)
    bank = [dict(body(i, j, 0, pixel_digest=p), _vector=i)
            for j, (i,p) in enumerate(zip('abcd', 'xxzw'))]
    rival = [dict(body('peer', 8, 0), _vector='peer')]
    frozen = SimpleNamespace(scores=scores, settings=dict(min_appearance_distance=0),
                             best_modes={'other':rival}, support={id(bank):3})
    proof = dict(bank_evidence={}, rival='other', runner=.09, required_margin=.01,
                 threshold=.06, required_support=3)
    trace = {(i,None):v for i,v in zip(['a','b','c','d','peer'], [.22,.22,.07,.08,.09])}
    compare_influence(proof, frozen, bank, trace)
    saved = comparison(proof)['bank_evidence']['influence']
    own = saved['winner']
    assert own['without_strongest'] == pytest.approx(.075)
    assert own['remaining_support'] == 2 and own['distinct_votes'] == 3
    assert own['score_passes'] and not own['margin_passes'] and not own['support_passes']
    assert saved['rival']['status'] == 'singleton' and saved['rival']['strongest'] != 'peer'
    assert influence(scores, bank, {}, frozen.settings)['status'] == 'unmeasured'
    assert influence(scores, bank, trace, frozen.settings, minimum=True)['without_strongest'] == .07


def test_unlabelled_examples_are_not_positive_controls(tmp_path):
    path = tmp_path / 'r.zip'
    with ZipFile(path, 'w') as archive:
        archive.writestr('goals.json', json.dumps(dict(observation_exclusions=[dict(physical_sample=['a','c'])])))
        rows = [dict(kind='body', scene='s', cue=n, id=i, decision=dict(status='accepted',
                    reason='frozen_face_body_bank', role='auxiliary', track_blocker=dict(reason='unresolved_partner'),
                    measurements=dict(score=score, rival='other', rival_evidence=dict(owner_admissible=n==0))))
                for n,(i,score) in enumerate(zip('abc', [.12,.09,.18]))]
        archive.writestr('observations.jsonl', '\n'.join(map(json.dumps, rows)))
    result = review(path)
    assert result['counts'] == dict(excluded=1, unreviewed=1)
    assert [r['rival_owner_admissible'] for r in result['flagged']] == [True,False]
    assert not result['controls'][0]['weak']
