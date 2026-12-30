"""Run a cold CPU identity rebuild, without Stash access or detector inference."""
import argparse
import json

from stash_ai.recognition.portable_replay import sandbox
from stash_ai.recognition.rebuild import rebuild_selected


def assignments(db,tokens):
    from stash_ai.recognition.fragmentation_records import person
    result=dict.fromkeys(tokens.values())
    for oid,owner in db.execute("SELECT observation,person FROM members UNION ALL "
                                "SELECT observation,person FROM body_members WHERE status='accepted'"):
        if oid in tokens:
            result[tokens[oid]]=person(owner)
    return result


def run(path):
    with sandbox(path) as (state,selected,tokens,config):
        rebuild_selected(state,selected,config)
        return dict(scope='selected cold rebuild',scenes=len(selected),
                    assignments=assignments(state.connection,tokens))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    print(json.dumps(run(parser.parse_args().archive),sort_keys=True))
