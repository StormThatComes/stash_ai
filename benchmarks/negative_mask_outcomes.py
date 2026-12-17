"""Count paired SAM calls, refusals and final ownership in a fragmentation ZIP."""
import argparse
from collections import Counter
import json
from zipfile import ZipFile

from .fixed_controls import samples


def summarize(rows):
    results, sources, choices, transitions = (Counter() for _ in range(4))
    bodies = decoded = 0
    for row in rows:
        if row['kind'] != 'body':
            continue
        bodies += 1
        attempt = row.get('negative_mask')
        if not attempt:
            continue
        decoded += int(attempt.get('scores') is not None)
        results[attempt['result']] += 1
        sources[attempt['source']] += 1
        choices[attempt['final']] += 1
        transitions[attempt['result'] + '/' + attempt['final']] += 1
    return dict(bodies=bodies, recorded=sum(results.values()), paired_decodes=decoded,
                without_record=bodies-sum(results.values()), sources=sources,
                results=results, final=choices, transitions=transitions)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    with ZipFile(parser.parse_args().archive) as archive:
        print(json.dumps(summarize(samples(archive)), indent=2, sort_keys=True))
