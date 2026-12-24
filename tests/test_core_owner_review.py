import json
from zipfile import ZipFile

from benchmarks.core_owner_review import review


def test_repeated_final_faces_and_stable_exclusions_are_not_cleared(tmp_path):
    path = tmp_path / 'export.zip'
    goals = dict(groups=[dict(index=0, members=[dict(identity=i) for i in ('a', 'b')])],
                 observation_exclusions=[dict(group=0, physical_sample=['3', '4'])])
    rows = []
    for cue in range(6):
        rows.append(dict(scene='s', cue=cue, id=str(cue), kind='body', member='a',
                         decision=dict(role='anchor' if cue < 2 else 'auxiliary',
                         reason='body_scene_core' if cue < 2 else 'body_core_attachment',
                         shot_stability=dict(local=cue == 2, stable=True))))
    for cue in (2, 2, 3):
        rows.append(dict(scene='s', cue=cue, id='f', kind='face', member='b'))
    rows.extend([dict(scene='other', cue=4, id='other', kind='face', member='b'),
                 dict(scene='s', cue=5, id='old', kind='face', member='b', contract_matches_current=False)])
    with ZipFile(path, 'w') as archive:
        archive.writestr('goals.json', json.dumps(goals))
        archive.writestr('observations.jsonl', '\n'.join(map(json.dumps, rows)))
    before = path.read_bytes()
    item, = review(path)
    assert item['review_anchors'] and item['stable_but_excluded'] == 2
    assert [r['cue'] for r in item['anchors']] == [0, 1]
    assert item['collisions'][0]['face_cues'] == [2, 3]
    assert [r['cue'] for r in item['review']] == [2, 3, 4]
    assert item['reasons']['repeated_face_without_local_link'] == 1
    assert item['local_support'] == {'linked': 1, 'absent': 3}
    assert before == path.read_bytes()
