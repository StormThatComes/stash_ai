"""Offline explanations of actual recorded scene/model reuse decisions."""
from collections import Counter
import json

from stash_ai.reports.io import report_stream
from stash_ai.reports.runtime import offline_report, report_history
from stash_ai.storage.store import scope_for


NOTES = [
    'Records explain actual past decisions, not whether current Stash/model assets still match.',
    'Only the most recent run-limit matching runs with recorded decisions are selected.',
    'Reason counts can overlap; one decision is stored per run/scene/model.',
    'historical_identity_unavailable means earlier runs did not capture a comparable proof.',
    'Diagnostic proofs never authorize reuse and are not needed to resume inference.',
]


def _write_decisions(stream, decisions):
    """Keep distinct scene IDs per model and counters, without retaining row payloads."""
    summaries = {}
    count = 0
    encode = json.JSONEncoder(allow_nan=False, sort_keys=True, separators=(',', ':')).encode
    stream.write('{"format":1,"decisions":[')
    for item in decisions:
        if count:
            stream.write(',')
        stream.write('\n' + encode(item))
        count += 1
        row = summaries.get(item['model'])
        if row is None:
            row = summaries[item['model']] = dict(model=item['model'], decisions=0, actions=Counter(),
                statuses=Counter(), reasons=Counter(), scenes=set())
        row['decisions'] += 1
        row['actions'][item['action']] += 1
        row['statuses'][item['status']] += 1
        row['reasons'].update(item['reasons'])
        row['scenes'].add(item['scene'])
    for row in summaries.values():
        row['scenes'] = len(row['scenes'])
    stream.write(']')
    return count, list(summaries.values())


@offline_report('Reuse report')
def run(app, args):
    models = args.models or ([args.run_model] if args.run_model else None)
    if args.models and args.run_model:
        models = [model for model in models if model == args.run_model]
        if not models:
            raise ValueError('--models and --run-model select no common model.')
    corruption = dict(count=0, examples=[])
    # The source guard must exit successfully before publishing the temporary file.
    with report_stream(args.reuse_report) as stream:
        with report_history(args) as store:
            decisions = store.iter_decisions(scope_for(app.STASH_URL), limit=args.run_limit, corruption=corruption,
                scenes=args.scene_id, models=models, command=args.run_command, status=args.run_status)
            count, summaries = _write_decisions(stream, decisions)
        stream.write(',"models":' + json.dumps(summaries, sort_keys=True))
        stream.write(',"notes":' + json.dumps(NOTES))
        if corruption['count']:
            stream.write(',"corrupt_decisions":' + json.dumps(corruption, sort_keys=True))
        stream.write('}\n')
    if corruption['count']:
        print(f"Incomplete reuse history. Skipped {corruption['count']} invalid records.")
    print(f'Reuse decisions: {count}')
    for row in summaries:
        print(f"  {row['model']}: scenes={row['scenes']}, decisions={row['decisions']}; "
              + ', '.join(f'{key}={value}' for key, value in sorted(row['actions'].items())))
        print('    Reasons: ' + ', '.join(f'{key}={value}' for key, value in sorted(row['reasons'].items())))
    print('Report: ' + str(args.reuse_report))
    return 0
