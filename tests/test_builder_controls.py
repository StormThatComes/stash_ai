import json
from zipfile import ZipFile

from benchmarks.builder_controls import freeze_builder, evaluate_builder


def test_remap_using_independent_samples_even_when_plan_and_identifiers_change(tmp_path):
    def write(name, owners, goals=None, extra=()):
        rows = [dict(id=str(n), scene='s' if n < 4 else 'outside', cue=n, seconds=n,
                     kind='face', quality=dict(pixels=60), member=p) for n, p in enumerate(owners)]
        with ZipFile(tmp_path/name, 'w') as archive:
            archive.writestr('goals.json', json.dumps(goals or {}))
            archive.writestr('observations.jsonl', ''.join(json.dumps(r)+'\n' for r in rows+list(extra)))
        return tmp_path/name

    frozen = freeze_builder(write('old', 'aabaabb', dict(
        groups=[dict(index=i, members=[dict(identity=p)]) for i, p in enumerate('ab')],
        observation_exclusions=[dict(group=0, scene='s', physical_sample=['0','1'])],
        positive_observations=[dict(group=1, scene='s', physical_sample=['2'])],
        scene_exclusions=[dict(group=0, scene='s')])))
    def outcomes(owners, extra=()):
        result = evaluate_builder(frozen, write('new', owners, extra=extra))
        return [r['outcome'] for r in result['controls']]

    assert outcomes('xxyxxyy') == ['violation', 'satisfied', 'violation']
    assert outcomes('yyyyxyy') == ['satisfied']*3
    assert outcomes('yyxyxyy') == ['satisfied', 'violation', 'violation']
    assert outcomes([None]*4+list('xyy')) == ['unscored']*3
    assert outcomes('yyyyyyy') == ['unscored']*3
    assert outcomes('zzzzxyy') == ['unscored']*3
    new = dict(id='extra', scene='s', cue=99, seconds=99, kind='face', quality=dict(pixels=40), member='x')
    assert outcomes('yyyyxyy', [new])[-1] == 'violation'
