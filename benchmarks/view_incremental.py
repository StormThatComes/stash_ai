"""Check incremental face-pair reuse against full RAM replay on a frozen selection."""
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import argparse
import json
import math
import time
import tracemalloc

from stash_ai.recognition.config import load, digest
from stash_ai.recognition.replay_simulation import replay
from stash_ai.recognition.resource_errors import ResourceLimit
from stash_ai.recognition.view_pair_cache import measure
from stash_ai.recognition.replay_intervention import trial


class Memory:
    def __init__(self, budget):
        self.limit=budget//512
        self.entries={}
        self.omitted=0

    def get(self, kind, key):
        return self.entries.get((kind,key))

    def put(self, kind, key, values):
        if len(self.entries)<self.limit:
            self.entries[kind,key]=tuple(values)
        elif (kind,key) not in self.entries:
            self.omitted+=1


def compare(config, scenes=None, repeats=3, *, scope=None, budget=None):
    if repeats<1:
        raise ValueError('Specify at least one warm replay.')
    memory=Memory(config.data['execution']['derived_cache_bytes'] if budget is None else budget)
    measurements={}

    @contextmanager
    def context(name):
        counts=Counter(pairs=0,hits=0,candidates=0,blocked=0)
        proof=sha256()
        start=time.perf_counter()
        tracemalloc.reset_peak()
        with measure(memory,counts,name!='baseline',proof),trial(None,{}):
            yield
        measurements[name]=dict(counts,seconds=time.perf_counter()-start,plan_digest=proof.hexdigest(),
                                peak_python_bytes=tracemalloc.get_traced_memory()[1])

    def consume(name,observations,retained,predicted):
        result=sha256()
        for key in sorted(observations):
            result.update(digest([key,predicted.get(key)]).encode())
        measurements[name]['assignment_digest']=result.hexdigest()
        return {}

    tracing=tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    try:
        report=replay(config,{f'warm-{i}':config for i in range(repeats)},scenes=scenes,scope=scope,
                      trial_context=context,consume=consume)
    except ResourceLimit as error:
        return dict(status='inconclusive',reason='resource_limit',error=error.document())
    finally:
        if not tracing:
            tracemalloc.stop()
    baseline=measurements['baseline']
    checks=('assignment_digest','plan_digest','candidates','blocked')
    mismatch=any(row[k]!=baseline[k] for row in measurements.values() for k in checks)
    seconds=sorted(r['seconds'] for name,r in measurements.items() if name!='baseline')
    reason=('different_outputs' if mismatch else 'cache_budget' if memory.omitted else
            'graph_budget' if any(r.get('unavailable_graphs') for r in measurements.values()) else
            'no_reused_pairs' if not any(r['hits'] for r in measurements.values()) else None)
    return dict(status='mismatch' if mismatch else 'inconclusive' if reason else 'equivalent',reason=reason,
                scenes=len(report['selection']),trials=measurements,skipped_cache_entries=memory.omitted,
                warm_p95_seconds=seconds[math.ceil(.95*len(seconds))-1],
                peak_python_bytes=max(r['peak_python_bytes'] for r in measurements.values()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('--scope')
    parser.add_argument('--scenes',nargs='+')
    parser.add_argument('--repeats',type=int,default=5)
    args=parser.parse_args()
    print(json.dumps(compare(load(args.config),args.scenes,args.repeats,scope=args.scope),indent=2))
