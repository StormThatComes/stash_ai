"""Offline gallery comparisons on frozen scores without writing identities.

Run python -m benchmarks.recognition_gallery_trials INPUT.json --threshold .36 --margin .03.
INPUT is a list of independent scenes. Each supplies frames keyed by observation ID,
optional truth used only for metrics, and predicted links [source, target, motion_verified].
Each observation supplies scores by reference ID, geometry with bounds, view_shot, pose.
Never infer links using the truth labels. With --open-set, rerun assignment
without the labelled owner in any frame. Queries already missing that reference
are reported separately.
"""
import argparse
import json
from pathlib import Path
from stash_ai.recognition.gallery_trials import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('--threshold',required=True,type=float)
    parser.add_argument('--margin',required=True,type=float)
    parser.add_argument('--open-set', action='store_true')
    args=parser.parse_args()
    if not 0<=args.margin<=2 or not -1<=args.threshold<=1:
        parser.error('Invalid threshold or margin.')
    for scene in json.loads(args.input.read_text(encoding='utf-8-sig')):
        result=compare(scene['frames'],scene.get('links',[]),args.threshold,args.margin,truth=scene.get('truth'),
                       open_set=args.open_set)
        print(json.dumps(dict(scene=scene['scene'],**result),allow_nan=False))


if __name__=='__main__':
    main()
