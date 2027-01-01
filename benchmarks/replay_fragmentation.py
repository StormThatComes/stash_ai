"""Cold identity rebuild and stage omission experiments on a private ZIP."""
import argparse
from collections import defaultdict
import json
from zipfile import ZipFile

from stash_ai.recognition.portable_replay import sandbox
from stash_ai.recognition.rebuild import rebuild_selected
from stash_ai.recognition.replay_intervention import STAGES, trial
from stash_ai.recognition.review_history import History


def assignments(db,tokens):
    from stash_ai.recognition.fragmentation_records import person
    result=dict.fromkeys(tokens.values())
    for oid,owner in db.execute("SELECT observation,person FROM members UNION ALL "
                                "SELECT observation,person FROM body_members WHERE status='accepted'"):
        if oid in tokens:
            result[tokens[oid]]=person(owner)
    return result


def metrics(groups, mapping):
    targets=defaultdict(set)
    owners=defaultdict(set)
    for oid,label in groups.items():
        targets[label]
        if owner:=mapping.get(oid):
            targets[label].add(owner)
            owners[owner].add(label)
    return dict(assigned=sum(bool(v) for v in mapping.values()), people=len(set(mapping.values())-{None}),
                groups=len(targets),missing=sum(not v for v in targets.values()),
                excess=sum(max(0,len(v)-1) for v in targets.values()),
                mixed=sum(len(v)>1 for v in owners.values()))


def baseline(path, *, scenes=None):
    groups, original={}, {}
    with ZipFile(path) as z:
        goals=json.loads(z.read('goals.json'))
        for row in map(json.loads,z.open('observations.jsonl')):
            if not row.get('contract_matches_current',True):
                continue
            original[row['id']]=row['member']
            if scenes is not None:
                scenes[row['id']]=row['scene']
            if label:=row.get('solver_member'):
                groups[row['id']]=label['group']
    return groups,original,goals


def remove(db,tokens,observation):
    """Withdraw one measurement and dependent projections before any matching."""
    from stash_ai.recognition.portable_replay import address
    oid=address(observation)
    if oid not in tokens:
        raise ValueError('Observation not in the Replay measurements.')
    with db:
        row=db.execute('SELECT face FROM body_observations WHERE id=?',(oid,)).fetchone()
        if row:
            if row[0]:
                db.execute('DELETE FROM person_evidence WHERE observation=?',(row[0],))
            db.execute('DELETE FROM body_observations WHERE id=?',(oid,))
        else:
            db.execute('DELETE FROM person_evidence WHERE observation=?',(oid,))
            db.execute('UPDATE body_observations SET face=NULL WHERE face=?',(oid,))
            db.execute('DELETE FROM observations WHERE id=?',(oid,))
    del tokens[oid]


def run(path, *, omit=(), timeline=False, without=(), leave_one_out=False):
    from benchmarks.replay_checks import controls as checks
    from stash_ai.recognition.group_interventions import changes
    from contextlib import nullcontext
    scenes={}
    groups,original,goals=baseline(path,scenes=scenes)
    def evaluate(mapping):
        return dict(metrics(groups,mapping),controls=checks(groups,mapping,goals,scenes,original=original))
    with ZipFile(path) as z:
        history=json.loads(z.read('summary.json')).get('decision_history',{})
    outside=history.get('external_labelled_references',{})
    output=dict(scope='selected cold rebuild',recorded=evaluate(original),experiments={},
                outside_labelled_references=sum(map(len,outside.values())),withdrawals={})
    for stage in [None,*dict.fromkeys(omit)]:
        with sandbox(path) as (state,selected,tokens,config):
            visits={}
            trace=History(selected,config.data['execution']['rebuild_memory_bytes']//4,tokens.get)
            with trial(stage,visits), trace.track(state.connection) if timeline and not stage else nullcontext():
                rebuild_selected(state,selected,config)
            owners=assignments(state.connection,tokens)
            score=evaluate(owners)
            if stage is None:
                output.update(scenes=len(selected),assignments=owners,baseline=score,
                              change_from_recorded=changes(original,owners),visits=visits)
                if timeline:
                    output.update(history=trace.stages,truncated=trace.truncated)
            else:
                output['experiments'][stage]=dict(result=score,visits=visits,
                    changed=changes(output['assignments'],owners))
    # Each withdrawal starts from the same immutable measurements. Remove the
    # withdrawn row itself from both sides of the collateral change counts.
    controls=output['assignments'] if leave_one_out else dict.fromkeys(without)
    for observation in controls:
        with sandbox(path) as (state,selected,tokens,config):
            remove(state.connection,tokens,observation)
            rebuild_selected(state,selected,config)
            owners=assignments(state.connection,tokens)
            previous=output['assignments'].copy()
            prior=previous.pop(observation)
            output['withdrawals'][observation]=dict(previously_assigned=bool(prior),result=evaluate(owners),
                                                     collateral=changes(previous,owners))
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    parser.add_argument('--omit',action='append',choices=sorted(STAGES),default=[])
    parser.add_argument('--ablate',action='store_true',help='Omit each registered stage separately.')
    parser.add_argument('--timeline',action='store_true',help='Include cold assignment checkpoints.')
    controls=parser.add_mutually_exclusive_group()
    controls.add_argument('--without',action='append',default=[],metavar='OBSERVATION',
                          help='Rebuild once per specified observation without that measurement.')
    controls.add_argument('--leave-one-out',action='store_true',
                          help='Expensive. Run a fresh rebuild per observation and measure collateral changes.')
    args=parser.parse_args()
    print(json.dumps(run(args.archive,omit=sorted(STAGES) if args.ablate else args.omit,
                         timeline=args.timeline,without=args.without,leave_one_out=args.leave_one_out),
                     sort_keys=True))
