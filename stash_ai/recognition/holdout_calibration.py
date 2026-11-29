"""Bounded cosine distributions on labelled, retained encoder inputs."""
from collections import Counter, defaultdict
from itertools import combinations
import json
import math
import random

from .database import encoded


def report(db, config, scans, labels, decisions):
    import numpy as np
    from .aura import similarity_matrix
    from .body_observations import contract
    from .clustering import vector as face_vector
    from .body_identity import vector as body_vector
    models = [('observations', str(config.data['models']['recognizer']), face_vector, '', ())]
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='body_observations'").fetchone():
        models.append(('body_observations', 'SapiensID', body_vector, ' AND contract=?', (contract(config),)))
    result = {}
    for table, model, vector, extra, params in models:
        face = table == 'observations'
        dims = ',dimensions' if face else ''
        sql = (f'SELECT id,quality,geometry,embedding{dims} FROM {table} WHERE embedding IS NOT NULL '
               'AND scan IN (SELECT value FROM json_each(?)) AND id IN (SELECT value FROM json_each(?))'
               + extra + ' ORDER BY id')
        buckets, counts, rng = defaultdict(list), Counter(), random.Random(0)
        for row in db.execute(sql, (encoded([s['id'] for s in scans]), encoded(sorted(labels)), *params)):
            quality = json.loads(row['quality'])
            if face:
                size, scale = quality.get('pixels'), None
                geometry = json.loads(row['geometry'])
                if isinstance(geometry, list) and len(geometry) >= 14:
                    try:
                        matrix = similarity_matrix(np.asarray(geometry[4:14]).reshape(5, 2))
                        scale = math.hypot(*matrix[0, :2])
                    except ValueError:
                        pass
            else:
                info = quality.get('quality', {})
                size = min(info.get('sharpness_source_size') or [0]) or None
                scale = info.get('sharpness_scale')
            size_bin = 'unknown' if size is None else '<64' if size < 64 else '64-127' if size < 128 else '128+'
            scale_bin = 'unknown' if scale is None else 'up' if scale > 1.001 else 'down' if scale < .999 else 'native'
            key = size_bin + ' px / ' + scale_bin
            counts[key] += 1
            slot = len(buckets[key]) if counts[key] <= 32 else rng.randrange(counts[key])
            if slot < 32:
                item = row['id'], vector(row)
                if slot == len(buckets[key]):
                    buckets[key].append(item)
                else:
                    buckets[key][slot] = item
        summary = {}
        for key, subset in sorted(buckets.items()):
            scores = defaultdict(list)
            merged = split = 0
            for (a, left), (b, right) in combinations(subset, 2):
                same = labels[a] == labels[b]
                scores['same' if same else 'different'].append(float(left @ right))
                owner, other = (decisions[k]['accepted_identity'] for k in (a, b))
                if owner is not None and other is not None:
                    merged += not same and owner == other
                    split += same and owner != other
            summary[key] = dict(observations=counts[key], sampled=len(subset), false_merge_pairs=merged,
                                false_split_pairs=split, distributions={kind:dict(pairs=len(scores[kind]),
                                p10_p50_p90=np.percentile(scores[kind], [10, 50, 90]).tolist() if scores[kind] else [])
                                for kind in ('same', 'different')})
        result[model] = summary
    return result
