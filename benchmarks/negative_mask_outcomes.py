"""Count paired SAM calls, refusals and final ownership in a fragmentation ZIP."""
import argparse
from collections import Counter
import json
from zipfile import ZipFile

from .fixed_controls import samples


def summarize(rows):
    results, sources, choices, transitions = (Counter() for _ in range(4))
    skips, candidates, corrected = Counter(), Counter(), Counter()
    bodies = decoded = calls = decodes = unknown = 0
    for row in rows:
        if row['kind'] != 'body':
            continue
        bodies += 1
        attempt = row.get('negative_mask')
        if not attempt:
            continue
        decoded += int(len(attempt.get('scores') or ()) == 2)
        if attempt.get('skip'):
            skips[attempt['skip']] += 1
        for proposal in attempt.get('attempts', [attempt]):
            calls += int(proposal.get('scores') is not None)
            measured = proposal.get('decoder_calls')
            if measured is None:
                unknown += 1
            else:
                decodes += measured
            label = '/'.join([proposal['source'], *(proposal.get('variant') or [])])
            candidates[label + '/' + proposal['result']] += 1
            if proposal.get('selected', attempt['final'] == 'corrected'):
                corrected[label] += 1
        results[attempt['result']] += 1
        sources[attempt['source']] += 1
        choices[attempt['final']] += 1
        transitions[attempt['result'] + '/' + attempt['final']] += 1
    return dict(bodies=bodies, recorded=sum(results.values()), paired_decodes=decoded,
                without_record=bodies-sum(results.values()), sources=sources,
                results=results, final=choices, transitions=transitions, skips=skips,
                candidate_decodes=calls, decoder_calls=decodes, unknown_calls=unknown, candidates=candidates, corrected_by_variant=corrected)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    with ZipFile(parser.parse_args().archive) as archive:
        print(json.dumps(summarize(samples(archive)), indent=2, sort_keys=True))
