"""Explicit scene-local edits, independent of stored predictions."""
from stash_ai.evidence.labels import raw_label


def scene_rules(entries):
    if not isinstance(entries, dict):
        raise ValueError('scene_overrides must map scene IDs to rules.')
    result = {}
    for scene, rule in entries.items():
        key = str(scene)
        if not key.isascii() or not key.isdecimal() or int(key) <= 0 or key != str(int(key)) or key in result:
            raise ValueError('Expected unique positive decimal scene IDs.')
        if not isinstance(rule, dict) or set(rule) - {'mute_tags', 'protect_marker_ids'}:
            raise ValueError('Expected mute_tags or protect_marker_ids in scene_overrides.')
        labels, ids = rule.get('mute_tags', []), rule.get('protect_marker_ids', [])
        if not isinstance(labels, list) or not isinstance(ids, list) or any(
                not str(i).isascii() or not str(i).isdecimal() or int(i) <= 0 for i in ids):
            raise ValueError('Expected label list and positive marker ID list.')
        result[key] = dict(mute_tags=sorted(set(map(raw_label, labels))),
                           protect_marker_ids=sorted({str(int(i)) for i in ids}))
    return result


def rule(app, scene_id):
    return getattr(app, 'SCENE_OVERRIDES', {}).get(str(scene_id), {})
