from types import SimpleNamespace
import pytest
from stash_ai.recognition.body_retry import supplement, commit


@pytest.mark.parametrize('case', ['independent','duplicate','self','auxiliary','unconfirmed','weak'])
def test_frozen_sources(case):
    a,b,q = [dict(id=str(i),scan='s',cue=i,seconds=i,quality='{}') for i in range(3)]
    d = {r['id']:dict(role='anchor',status='accepted',person='a',reason='body_scene_core') for r in (a,b)}
    d['2'] = dict(anonymous_fragment='track')
    if case=='self':
        d['0']['anonymous_fragment']='track'
    if case=='duplicate':
        b['cue']=a['cue']
    if case=='auxiliary':
        d['0']['role']='auxiliary'
    settings = dict(match_threshold=.7,cohesion_threshold=.6,attach_min_support=2,min_appearance_distance=0)
    modes = SimpleNamespace(settings=settings, modes={'a':[[a],[b]]},
        scores=SimpleNamespace(compare=lambda x,y:(.9,.65 if case=='weak' and b in y else .85)))
    ranked = [(.9,.9,'a',[a],False,.9)]
    result = supplement(q,ranked,modes,set() if case=='unconfirmed' else {'a'},d)
    assert result[0][4] == (case=='independent')
    assert result[0][5] == .9


def test_withheld_part_prevents_partial_assignment():
    rows = [dict(id=i, cue=i) for i in range(2)]
    d = {i:dict(status='withheld',reason='fragment_auxiliary_retry',anonymous_fragment='f') for i in range(2)}
    commit(rows,d,{0:dict(person='a')},{},None)
    assert all(r['status']=='withheld' for r in d.values())
