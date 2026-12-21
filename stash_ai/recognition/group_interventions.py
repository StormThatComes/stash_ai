"""Follow the same physical group through private RAM rebuilds, without rescanning."""
from collections import Counter, defaultdict
from contextlib import contextmanager, closing
from hashlib import sha256
import json

from .builder_holdout import selection
from .inspection_pair_replay import sources
from .inspection_runtime import open_readonly, check_cancelled
from .replay_intervention import observe, trial
from .replay_simulation import replay


def summary(owners, evidence):
    sizes = Counter(p for p in owners.values() if p)
    def digest(rows):
        return sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
    return dict(assigned=sum(sizes.values()), identities=len(sizes),
                pairs=sum(n*(n-1)//2 for n in sizes.values()), membership=digest(owners),
                evidence=digest(evidence))


def changes(previous,current):
    before, after = defaultdict(set), defaultdict(set)
    for k in previous.keys() & current.keys():
        a,b = previous[k],current[k]
        if a and b:
            before[a].add(b)
            after[b].add(a)
    return dict(splits=sum(len(v)>1 for v in before.values()),
                merges=sum(len(v)>1 for v in after.values()),
                gained=sum(bool(v) and not previous.get(k) for k,v in current.items()),
                lost=sum(bool(v) and not current.get(k) for k,v in previous.items()))


def run(catalogue, group):
    config, scope = catalogue.config, catalogue.scope
    stages = ('global_view_merge','hybrid_merge','global_body_merge')
    history, visits = {}, {}
    with closing(open_readonly(config.database)) as db:
        ids = list(selection(db,catalogue,[group]))
        rows = {k:v for k,v in sources(db,config,scope,ids).items()
                if k not in group.exclude and v['scene'] not in group.excluded_scenes}
        if not rows:
            raise ValueError('Group has no current accepted samples.')
        wanted = json.dumps(sorted(rows))

        def record(name, stage, now):
            sequence = history.setdefault(name,[])
            previous = sequence[-1] if sequence else None
            if previous:
                now['membership_changed'] = previous['membership'] != now['membership']
                now['evidence_changed'] = previous['evidence'] != now['evidence']

            now['stage'] = stage
            sequence.append(now)

        @contextmanager
        def context(name):
            prior = {}
            def collect(stage, private):
                check_cancelled()
                owners, evidence = {}, {}
                for oid, p in private.execute('SELECT observation,person FROM members WHERE observation '
                                              'IN (SELECT value FROM json_each(?))',(wanted,)):
                    owners[oid] = p
                if any(r['kind']=='body' for r in rows.values()):
                    for oid, p, status, proof in private.execute('SELECT observation,person,status,proof FROM '
                            'body_members WHERE observation IN (SELECT value FROM json_each(?))',(wanted,)):
                        if status=='accepted':
                            owners[oid] = p
                        evidence[oid] = proof
                for oid, data in private.execute("SELECT json_extract(payload,'$.observation'),payload FROM candidates "
                        "WHERE json_extract(payload,'$.observation') IN (SELECT value FROM json_each(?)) ORDER BY rowid",(wanted,)):
                    evidence[oid] = data
                now = summary(owners,evidence)
                if history.get(name):
                    now.update(changes(prior,owners))
                prior.clear()
                prior.update(owners)
                record(name,stage,now)
            with trial(None if name=='baseline' else name,visits.setdefault(name,{})), observe(collect):
                yield

        def consume(name, observations, retained, predicted):
            result = summary({k: predicted.get(k) for k in rows}, {})
            result['stages'] = history.get(name, [])
            result['first_change'] = {field:next((s['stage'] for s in result['stages'] if s.get(field)),None)
                for field in ('splits','merges','membership_changed','evidence_changed','gained','lost')}
            result['visits'] = visits[name]
            return dict(group=result)
        return replay(config,{s:config for s in stages},source=db,scope=scope,trial_context=context,consume=consume)
