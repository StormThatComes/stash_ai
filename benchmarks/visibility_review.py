"""Sample visibility losses separately from KIM failures on the linked body."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from zipfile import ZipFile
from benchmarks.fixed_controls import samples


def review(path, limit=8):
    counts, examples = Counter(), defaultdict(list)
    with ZipFile(path) as archive:
        for row in samples(archive):
            if row['kind']!='face':
                continue
            q = row['quality']
            reason = q.get('visibility_failure')
            if not reason:
                continue
            state = q.get('mesh_retry_result') or q.get('mesh_retry_skip') or 'no_retry'
            label = '.'.join((reason, state, 'rejected' if row['rejection'] else 'retained'))
            counts[label] += 1
            priority = sha256(row['id'].encode()).hexdigest()
            item = dict(scene=row['scene'],cue=row['cue'],observation=row['id'],pixels=q.get('pixels'),
                        presence=q.get('mesh_presence_logit'),coverage=q.get('visibility_source_fraction'))
            bucket = examples[label]
            bucket.append((priority,item))
            bucket.sort(key=lambda t:t[0])
            del bucket[limit:]
    return {k:dict(count=n,examples=[r for _,r in examples[k]]) for k,n in counts.items()}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    print(json.dumps(review(parser.parse_args().archive),indent=2,sort_keys=True))
