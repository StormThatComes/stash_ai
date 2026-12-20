"""Run final view experiments only in a disposable production replay."""
import argparse
import json

from stash_ai.recognition.config import load
from stash_ai.recognition.final_view_shadow import observe
from stash_ai.recognition.replay_simulation import replay
from stash_ai.recognition.replay_intervention import trial
from contextlib import contextmanager


def review(config, scope=None):
    results = []
    @contextmanager
    def context(_):
        with observe(results), trial(None,{}):
            yield
    report = replay(config,{},scope=scope,trial_context=context)
    return dict(selection=report['selection'],transactions=results,
                status='observed' if results else 'no_global_body_transaction')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('--scope')
    args = parser.parse_args()
    print(json.dumps(review(load(args.config),args.scope),indent=2))
