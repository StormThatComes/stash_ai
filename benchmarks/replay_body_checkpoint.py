"""Isolate body assignment using recorded face decisions, never solver labels."""
import json
from uuid import UUID, uuid5
from zipfile import ZipFile

from stash_ai.recognition.clustering import matching_policy
from stash_ai.recognition.database import encoded
from stash_ai.recognition.inspection_runtime import check_cancelled
from stash_ai.recognition.portable_replay import address
from stash_ai.recognition.run_cache import scope


def restore(db, archive, selected, tokens, config):
    """Project the last pre-body state, excluding later votes and every body assignment."""
    policy = matching_policy(config)
    expected = {item['scene']:item['scan'] for item in selected}
    faces = {tokens[oid]:(oid,scan) for oid,scan in db.execute('SELECT id,scan FROM observations')}
    left = set(faces)
    complete = set()
    frozen = {}
    detail = json.loads(archive.read('summary.json')).get('decision_history',{})
    phases = detail.get('scenes',{})
    if phases.get('recorded',0)!=len(expected) or phases.get('truncated'):
        raise ValueError('Complete recorded face checkpoints are required.')
    path = 'decisions.jsonl'
    if archive.getinfo(path).file_size > config.data['execution']['replay_snapshot_bytes']:
        raise ValueError('Replay decision history exceeds the snapshot budget.')
    with archive.open(path) as stream:
        for record in map(json.loads,stream):
            check_cancelled()
            if record.get('kind')!='checkpoint':
                continue
            scene = record['scene']
            if scene not in expected or scene in complete:
                continue
            scan = expected[scene]
            for change in record.get('evidence_changes',()):
                token = change['observation']
                if token not in faces or faces[token][1]!=scan:
                    continue
                route = change.get('routes',{}).get('final_recovery')
                frozen.pop(token,None)
                if not route or route.get('frozen') is not True:
                    continue
                minimum = route.get('measurements',{}).get('minimum')
                if type(minimum) in (float,int) and -1.001<=minimum<=1.001:
                    frozen[token] = dict(frozen=True,minimum=minimum,**{
                        key:[address(v) for v in route.get(key,())]
                        for key in ('medoids','scoring_references')})
            if record['stage']!='before_body':
                continue
            complete.add(scene)
            for token, owner, status, role, reason in record['assignments']:
                if token not in faces:
                    continue
                oid, origin = faces[token]
                if origin!=scan or token not in left:
                    raise ValueError('Inconsistent Replay face checkpoint.')
                left.remove(token)
                if status is None and owner is None:
                    continue
                if status not in ('accepted','withheld') or (status=='accepted')!=bool(owner):
                    raise ValueError('Invalid Replay face assignment.')
                person = address(owner)
                payload = dict(reason=reason,observation=oid,reference_role=role)
                if token in frozen:
                    payload['final_recovery']=frozen[token]
                yield oid, person, scan, policy, status, payload
    if left or complete!=set(expected):
        raise ValueError('Missing pre-body face checkpoints.')


def rebuild(state, selected, tokens, config, path):
    from stash_ai.recognition.body_identity import rebuild as body_rebuild
    db=state.connection
    counts=dict(accepted=0,withheld=0)
    domain=tuple(db.execute('SELECT scope,namespace FROM scans LIMIT 1').fetchone())
    with ZipFile(path) as archive, db:
        records=list(restore(db,archive,selected,tokens,config))
        people=sorted({r[1] for r in records if r[1]})
        db.executemany('INSERT INTO people VALUES (?,?,?,?,?,?)',
            ((person,*domain,i,None,address('checkpoint-'+person)) for i,person in enumerate(people,1)))
        for oid,person,scan,policy,status,payload in records:
            counts[status]+=1
            if person:
                db.execute('INSERT INTO members VALUES (?,?)',(oid,person))
            db.execute('INSERT INTO candidates VALUES (?,?,?,?,?,?)',
                (str(uuid5(UUID(oid),policy)),scan,policy,person,status,encoded(payload)))
    with scope(config):
        body_rebuild(state,selected,config,{})
    return dict(face_decisions=counts,scope='recorded face assignments, fresh body and global decisions',
                excludes=['face clustering','historical alias proofs','external references'])


def run(path):
    from benchmarks.replay_fragmentation import assignments, baseline, metrics
    from benchmarks.replay_checks import controls
    from stash_ai.recognition.portable_replay import sandbox
    from stash_ai.recognition.group_interventions import changes
    with sandbox(path) as (state,selected,tokens,config):
        output = rebuild(state,selected,tokens,config,path)
        current = assignments(state.connection,tokens)
    scenes={}
    groups,original,goals=baseline(path,scenes=scenes)
    for label,mapping in [('recorded',original),('replayed',current)]:
        output[label]=dict(metrics(groups,mapping),controls=controls(groups,mapping,goals,scenes,original=original))
    output.update(assignments=current,change_from_recorded=changes(original,current),scenes=len(selected))
    return output


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    print(json.dumps(run(parser.parse_args().archive),sort_keys=True))
