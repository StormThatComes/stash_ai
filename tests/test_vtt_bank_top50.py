from types import SimpleNamespace
import json
import numpy as np
import pytest
from stash_ai.recognition import episode_claims as claims, owner_probe, vtt_bank_guard
from stash_ai.recognition import separated_probe, body_identity, body_tracklets
from stash_ai.recognition.paired_body_banks import rank, export
from tests.test_paired_body_banks import row


def inputs():
    rows = [row(i,[1,0],[1,0]) for i in range(3)]
    for i, r in enumerate(rows):
        r.update(seconds=i, face_anchor=i!=1, geometry='{"bounds":[0,0,50,100]}',
            quality=json.dumps({'quality':dict(view_shot=0, pixel_digest=str(i),detected_people=1,
                query_only=i==1,query_only_reason='unresolved_single_box',frame_signature='11'*48,
                single_box_review=dict(alternate_requested=i==1,separated=True),
                foreground_probe=dict(status='consistent'))}))
    frozen=SimpleNamespace(modes={'a':[[rows[0],rows[2]]]},settings=dict(body_identity.defaults(),
        min_appearance_distance=0,cohesion_threshold=.5,match_threshold=.5,ambiguity_margin=.1))
    decisions={str(i):dict(person='a',status='accepted',reason='measured_face_association',role='anchor')
               for i in (0,2)}
    decisions['1']=dict(person=None,status='withheld',reason='ambiguous_or_insufficient_face_body_bank', query_owner='a')
    return rows, frozen, decisions


@pytest.mark.parametrize('case',['ok','cut','peer','scan','ambiguous','duplicate','no_vector','other_pose'])
def test_query_only_bracket_is_local_and_never_promoted(case):
    rows, frozen, d=inputs()
    scores=SimpleNamespace(face_similarity=np.dot)
    graph=list(body_tracklets.paths(rows,frozen.settings,scores))
    assert not graph
    if case=='peer':
        d['2']['person']='other'
    if case=='scan':
        graph=[([dict(rows[0],scan='other'),*rows[1:]],None)]
    if case=='ambiguous':
        graph=[(rows,None),([*rows[:2],dict(rows[2],id='other')],None)]
    if case=='duplicate':
        rows[1]['quality']=rows[1]['quality'].replace('"pixel_digest": "1"', '"pixel_digest": "0"')
    if case=='no_vector':
        rows[1].pop('_paired_input')
    if case=='other_pose':
        rows.append(dict(rows[0],id='extra',cue=1))
        d['extra']=dict(person=None)
    separated_probe.verify(rows,d,frozen,frozen.settings,graph,[2] if case=='cut' else [],scores=scores)
    assert (d['1']['status']=='accepted') == (case=='ok')
    assert body_identity.quality(rows[1])['query_only']
    if case=='ok':
        assert d['1']['reference_scope']=='none' and d['1']['role']=='auxiliary'


def test_reuse_only_identical_durable_input_and_frozen_bank(monkeypatch):
    rows, bank, d=inputs()
    d['1'].update(person='a',status='accepted',reason='frozen_face_body_bank',role='auxiliary',score=.9)
    rows[1]['_owner_probe']=rows[1]['_paired_input']
    audited=owner_probe.review(rows,d,bank)
    calls=[]
    def vote(*args):
        calls.append(True)
        return dict(status='same')
    monkeypatch.setattr(owner_probe,'challenge',vote)
    vtt_bank_guard.review(rows,d,bank,audited=audited)
    assert calls==[]
    bank.settings['mixed_mask_score_penalty']=.2
    vtt_bank_guard.review(rows,d,bank,audited=audited)
    assert len(calls)==1


def test_projection_cache_keeps_exclusions_and_missing_support():
    rows, bank, _=inputs()
    query=dict(rows[1],quality='{"quality":{"view_shot":1}}')
    cache={}
    assert claims.external(query,bank,{},cache=cache)==claims.external(query,bank,{})
    assert claims.external(query,bank,{},cache=cache,excluded={'2'})['status']=='no_paired_support'
    assert claims.external(query,bank,{},cache=cache)==claims.external(query,bank,{})
    rows[2].pop('_paired_input')
    details=export(rank(query,bank,{}))['deficiencies']
    assert details['no_alternate']==details['missing_votes']==1


def test_measured_consumers_exclude_skipped_references_and_redact_gaps():
    from stash_ai.recognition.paired_consumers import observe, report
    from stash_ai.recognition.fragmentation_records import obs
    rows,bank,d=inputs()
    with observe() as usage:
        rank(rows[1],bank,{})
    report(rows,d,usage)
    assert [d[r['id']]['paired_use'] for r in rows]==['reference','query','reference']
    rows[2].pop('_paired_input')
    proof=export(rank(rows[1],bank,{}))
    assert proof['missing_references']==[obs('2')]
    assert proof['deficiencies']['examined']==2 and proof['deficiencies']['independent']==1
    rows[2]['cue']=1
    assert not export(rank(rows[1],bank,{})).get('missing_references')


def test_simultaneous_rival_and_mean_deficits():
    d=dict(query_owner='p',score=.15,runner=.16,threshold=.20,required_margin=.05,
           independent_support=2,required_support=2,minimum=.1,cohesion_threshold=.05)
    assert claims.condition(d)['reason']=='mean'
    assert list(claims.deficits(d))==['mean','rival']


def test_quarantine_usage_survives_replanning(monkeypatch):
    from stash_ai.recognition.paired_consumers import compared
    rows, bank, decisions = inputs()

    def plan_once(*args):
        if not args[-1]:
            compared(rows[0])
            return {'0': dict(reason='influential_single_body_anchor')}
        compared(rows[1], ('0',))
        return {}, rows, decisions

    monkeypatch.setattr(body_identity, '_plan_once', plan_once)
    body_identity._plan(None, None, {}, rows, {}, {}, {})
    assert [decisions[str(i)]['paired_use'] for i in range(3)] == ['both', 'query', 'audit']


def test_invalid_mask_is_not_a_backfill_candidate():
    rows, bank, _ = inputs()
    rows[2].pop('_paired_input')
    rows[2]['geometry'] = dict(pose_refinement=dict(mask_conflict=True))
    result = rank(rows[1], bank, {})
    assert result['deficiencies']['invalid_input'] == 1 and not result['missing_references']


def test_trial_backfills_only_one_decisive_reference():
    from benchmarks.vtt_bank_replay import compare
    from stash_ai.recognition.fragmentation_records import obs
    rows, bank, d = inputs()
    others = [row(i, [0, 1], [0, 1]) for i in (3, 4)]
    bank.modes['b'] = [others]

    def compute(omitted):
        refs = [dict(rows[0]), dict(rows[2])]
        if '2' in omitted:
            refs[1].pop('_paired_input')
        bank.modes['a'] = [refs]
        proof = rank(rows[1], bank, {})
        return {'2': dict(paired_use='reference'), '1': dict(paired_banks=proof,
                status='accepted' if proof['complete'] else 'withheld')}

    result = compare(compute, reference=obs('2'))
    assert result['backfilled'] == result['changes_before'] == result['restored_rankings'] == 1
    assert result['changes_after'] == 0
    with pytest.raises(ValueError):
        compare(compute, reference=obs('1'))


def test_audit_deferral_replays_a_read_only_database(tmp_path):
    from benchmarks.vtt_bank_replay import trial
    from stash_ai.recognition.paired_vtt import save
    from tests.test_recognition_body_identity import configuration, scene, FaceDatabase
    cfg = configuration(tmp_path)
    cfg.data['sapiensid']['collection']['foreground_probe'] = 'audit'
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        item, ids = scene(db, cfg)
        for oid, vec in db.execute('SELECT id,embedding FROM body_observations').fetchall():
            save(db, oid, vec, vec)
        db.commit()
    before = cfg.database.read_bytes()
    result = trial(cfg, item['scan'])
    assert result['observations'] == len(ids)
    assert result['changes_after'] == 0 and result['backfilled'] == 0
    assert cfg.database.read_bytes() == before


def test_anchor_influence_queries_are_not_deferred():
    from stash_ai.recognition.paired_consumers import observe, report
    from stash_ai.recognition.anchor_influence import quarantine
    from tests.test_anchor_quarantine import example
    rows, d, bank = example()
    with observe() as usage:
        assert quarantine(rows, d, bank, {})
    report(rows, d, usage)
    assert {oid for oid, v in d.items() if v['paired_use'] == 'query'} == {'0', '3', '4'}
