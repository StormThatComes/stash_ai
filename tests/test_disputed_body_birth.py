from types import SimpleNamespace
import pytest
from stash_ai.recognition.disputed_body_birth import dispute


@pytest.mark.parametrize('case',['consensus','missing','one_face','distinct_people','same_cue','face_rival',
                                 'body_rival','weak_minimum','short','unlinked','existing','large'])
def test_minimal_core_requires_both_modalities_before_abstention(case):
    settings=dict(min_support=2, min_appearance_distance=0, attach_min_support=4, match_threshold=.1,
                  cohesion_threshold=.08,ambiguity_margin=.02)
    config=SimpleNamespace(data=dict(sapiensid=dict(identities=settings),clustering=dict(cohesion_threshold=.22),
                                     recognition=dict(match_threshold=.20,ambiguity_margin=.03)))
    def row(i):
        return dict(id=str(i),scan='scan',cue=i,seconds=float(i),quality='{}',face='f'+str(i),_face_vector=i)
    group=[row(0),row(1)]
    seeds=dict(primary=[row(i) for i in range(2,7)],other=[row(i) for i in range(8,12)])
    if case=='unlinked':
        group[0]['face']=None
    if case=='missing':
        group[1]['_face_vector']=None
    if case=='same_cue':
        seeds['primary'][0]['cue']=1
    if case=='existing':
        group[1]['face_person']='other'
    if case=='short':
        seeds['primary']=seeds['primary'][:3]
    if case=='large':
        group.append(row(12))
    def face(query, witness):
        if case=='one_face' and query==1:
            return .20
        if case=='face_rival' and witness==9:
            return .39
        return .4 if witness<8 else .12
    def body(queries,bank):
        if bank[0]['cue']>=8:
            if case=='body_rival':
                return .4,.25
            return (.5,.25) if case=='distinct_people' and queries[0]['cue'] else (.15,.03)
        return .41, .05 if case=='weak_minimum' else .23
    result=dispute(group,seeds,SimpleNamespace(compare=body,face_similarity=face),config)
    if case=='consensus':
        assert len(result)==2 and all(r['query_owner']=='primary' for r in result)
        assert not any('person' in r for r in result)
    else:
        assert result is None
