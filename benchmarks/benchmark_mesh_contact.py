"""Compare single and reviewed SAM 3D Body fits on annotated pairs of people."""
import argparse
from collections import Counter
from contextlib import closing, nullcontext
import csv
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageOps

from stash_ai.recognition.person_geometry import unpack_mask

SWITCHES = ('mesh_pose_ranking', 'limb_width_check', 'mesh_keypoint_prompt',
            'mesh_rgb_verification', 'mesh_joint_ranking', 'mesh_multi_candidates',
            'parts_limb_check', 'contour_edge_check', 'mesh_temporal')


def annotations(folder):
    pairs = {}
    with (folder / 'points.csv').open(encoding='utf-8-sig', newline='') as file:
        for record in csv.DictReader(file):
            name = record['photo']
            if not name or Path(name).name != name or record['person'] not in ('A', 'B'):
                raise ValueError('Expected an image stem and person A or B.')
            points = pairs.setdefault(name, {'A': {}, 'B': {}})[record['person']]
            index = int(record['n'])
            if index in points:
                raise ValueError(f'Duplicate sample in {name}')
            points[index] = (int(record['x']), int(record['y']))
    if not pairs or any(len(side) != 10 for pair in pairs.values() for side in pair.values()):
        raise ValueError('Expected 10 samples per person in every photo.')
    return {name: np.array([list(side.values()) for side in pair.values()]) for name, pair in pairs.items()}


def score(records, points, size):
    """Match two labelled people to distinct admitted masks. Allow either to be absent."""
    if (points < 0).any() or (points >= size).any():
        raise ValueError('Sample outside the recorded image dimensions.')
    counts = []
    for row in records:
        if not row or not row.get('mask_valid') or not row.get('overlap_mask'):
            continue
        l, t, r, b = row['bounds']
        mask = unpack_mask(row['overlap_mask'], r-l, b-t)
        hits = []
        for side in points:
            x, y = (side - (l, t)).T
            valid = (x >= 0) & (y >= 0) & (x < r-l) & (y < b-t)
            hits.append(int(mask[y[valid], x[valid]].sum()))
        counts.append(hits)

    def evaluate(a, b):
        matches = [counts[i][::step] if i >= 0 else (0, 0) for i, step in ((a, 1), (b, -1))]
        return dict(good=sum(x >= 8 and y <= 1 for x, y in matches), spill=sum(y >= 2 for x, y in matches),
                    own=sum(x for x, _ in matches), foreign=sum(y for _, y in matches),
                    missing=sum(x == 0 for x, _ in matches), assigned=(a >= 0) + (b >= 0))

    indices = [*range(len(counts)), -1]
    result = max((evaluate(a, b) for a, b in product(indices, repeat=2) if a != b or a < 0),
                 key=lambda x: (x['good'], x['own'], -x['foreign'], -x['assigned']))
    return dict(result, pair=int(result['good'] == 2), masks=len(counts))


def profile(config, mode):
    from stash_ai.recognition.detection_parameters import apply_edits
    from stash_ai.recognition.mask_backends import RF_BACKENDS

    if config.data['sapiensid']['pose']['refinement']['backend'] not in RF_BACKENDS:
        raise ValueError('Select an RF-DETR-Seg mask backend in the recognition YAML.')
    options = dict(enabled=True, mode='all', rf_mask_first=True, rf_contact_profile=True,
                   rf_contact_parts=True, rf_contact_parts_candidates=True, rf_contact_rtmo=True,
                   rf_contact_mesh=True, rf_contact_mesh_anny=False, rf_contact_mesh_candidates=True,
                   rf_contact_mesh_mask_conditioning=True, rf_contact_mesh_mode=mode)
    options.update({'rf_contact_' + key: mode != 'single' for key in SWITCHES})
    options.update({'rf_negative_mask.enabled': True, 'rf_negative_mask.mode': 'adaptive',
                    'apply_to.overlap': True})
    return apply_edits(config, {'pose.mask.' + k: v for k, v in options.items()})[0]


def run(folder, pairs, config=None):
    """Only recorded face detections enter the live pipeline. Labels stay outside it."""
    frames, totals, jobs = {}, Counter(), Counter()
    device = config.data['models']['device'] if config else None
    if config:
        import torch
        from stash_ai.recognition.models import Detection
        from stash_ai.recognition.sapiensid_backend import SapiensIDFaces
        if not str(device).startswith('cuda') or not torch.cuda.is_available():
            raise ValueError('Live SAM 3D Body comparison requires CUDA.')
        torch.cuda.reset_peak_memory_stats(device)
        backend = SapiensIDFaces(config, {}, load_detector=False, load_identity=False)
    else:
        backend = None

    start = time.perf_counter()
    with closing(backend) if backend is not None else nullcontext():
        for name, points in pairs.items():
            if backend is None:
                saved = json.loads((folder / 'results' / f'{name}_main.json').read_text(encoding='utf-8'))
                rows, size = saved['records'], saved['dims']
            else:
                meta = json.loads((folder / 'cache' / f'{name}.json').read_text(encoding='utf-8'))
                faces = [Detection(tuple(row)) for row in meta['faces']]
                with Image.open(folder / 'images' / f'{name}.jpg') as raw, ImageOps.exif_transpose(raw) as oriented, \
                        oriented.convert('RGB') as image:
                    image.thumbnail((640, 640), Image.Resampling.LANCZOS)
                    size = image.size
                    if list(size) != meta['dims']:
                        raise ValueError(f'Unexpected image dimensions for {name}')
                    backend.detect(image, faces=faces, force_pose=True)
                    rows = [p.get('pose_refinement', {}) for p in backend.frame_people]
                    allowance = getattr(image, '_recognition_retry_budget', None)
                    if allowance is not None:
                        jobs.update(allowance.used)
            frames[name] = score(rows, points, size)
            totals.update(frames[name])
    if backend is not None:
        torch.cuda.synchronize(device)
    return dict(photos=len(frames), totals=dict(totals), frames=frames, retry_jobs=dict(jobs),
                seconds=round(time.perf_counter()-start, 3),
                peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if backend is not None else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--config', type=Path, help='Run both profiles with the supplied RF recognition policy.')
    choice.add_argument('--reference-only', action='store_true', help='Score the archived masks without inference.')
    parser.add_argument('--mode', choices=('dual', 'adaptive'), default='dual')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    pairs = annotations(args.folder)
    if args.reference_only:
        report = {'archived': run(args.folder, pairs)}
    else:
        from stash_ai.recognition.config import load
        config = load(args.config, device=args.device)
        report = {name: run(args.folder, pairs, profile(config, name)) for name in ('single', args.mode)}
        for key in ('good', 'spill', 'own', 'foreign'):
            report[key + '_delta'] = report[args.mode]['totals'][key] - report['single']['totals'][key]
    data = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(data + '\n', encoding='utf-8')
    else:
        print(data)


if __name__ == '__main__':
    main()
