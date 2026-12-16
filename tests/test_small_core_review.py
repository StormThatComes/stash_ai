from types import SimpleNamespace
import pytest
from stash_ai.recognition.small_core_review import review
from stash_ai.recognition.body_identity import defaults
from tests.test_contact_body_claims import body


@pytest.mark.parametrize('case',['continuous','cut','weak_second','rival'])
def test_fanout_depends_on_both_scores_and_track(case):
    rows = [body(str(i),i,55) for i in range(10)]
    d = {r['id']:dict(reason='body_core_attachment',person='B',role='auxiliary',status='accepted')
         for r in rows}
    for r in rows[:2]:
        d[r['id']].update(reason='body_scene_core',role='anchor',independent_support=2)
    if case=='rival':
        rows[-1]['face_person']='F'
        d['9'].update(person='F',reason='measured_face_association')
    def score(row,pair):
        return (.81 if pair[0]['id']=='1' and case=='weak_second' else .99,None)
    review(rows,d,[('B',rows[:2])],SimpleNamespace(compare_query=score),defaults(),
           [(rows,None)],[4] if case=='cut' else [])
    assert (d['8']['status']=='accepted')==(case=='continuous')
    if case=='cut':
        assert d['3']['status']=='accepted'
        assert d['8']['previous_attempts'][0]['reason']=='body_core_attachment'
    assert d['1']['status']=='accepted'
