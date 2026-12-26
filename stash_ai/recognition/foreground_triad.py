"""One local query against a confirmed, independent two-view core."""
from itertools import combinations

from .body_identity import independent, quality
from .foreground_clock import separate, step


def _complete(scene, row):
    q = quality(row)
    if (row['proof'].get('reason') != 'body_scene_core' or not scene.eligible(row)
            or q.get('border_edges') != 0 or q.get('mask_overlap_peak') != 0
            or q.get('source_gap') is not False):
        return False
    m = scene.mask(row)
    return (m['frame'] and m['head'] >= 4 and m['torso'] >= 3
            and m['pixels'] >= .10 * m['frame'][0] * m['frame'][1])


def triads(scene):
    """Check all three edges. This cannot merge two accepted owners."""
    roots, queries = [], []
    for owner, group in scene.groups.items():
        if len(group) not in (1, 2) or not all(_complete(scene, r) for r in group):
            continue
        if len(group) == 2 and all(r['status'] == 'accepted' for r in group):
            roots.append((owner, group))
        elif len(group) == 1 and group[0]['status'] == 'provisional' and group[0]['selected']:
            queries.append(group[0])
    for owner, core in roots:
        for query in queries:
            rows = sorted([*core, query], key=lambda r: r['cue'])
            if (len({r['scan'] for r in rows}) != 2 or len({r['cue'] for r in rows}) != 3
                    or any(scene.mask(r)['frame'] != scene.mask(query)['frame'] for r in core)
                    or any(separate(x, y) for x, y in combinations(rows, 2))
                    or any(not step(x, y, 10) for x, y in zip(rows, rows[1:]))
                    or len(independent(rows, scene.settings)) != 3):
                continue
            values = []
            for x, y in combinations(rows, 2):
                score = scene.score(x, y)
                if (score < scene.settings['cohesion_threshold']
                        or score - max(scene.rival(x, y), scene.rival(y, x)) < 2 * scene.margin):
                    break
                values.append(score)
            else:
                values.sort()
                mean = sum(values) / 3
                if (values[1] >= scene.floor + scene.margin and values[2] >= scene.floor + .10
                        and mean >= scene.floor + scene.margin):
                    yield ('mask_core_query', [(owner, rows)],
                           dict(witness_ids=[r['id'] for r in rows], minimum=values[0], mean=mean))
