"""Read bounded graph crops on a worker; never construct Tk images or run models."""
from contextlib import closing
from PIL import Image
from hashlib import sha256
from io import BytesIO
from .identity_inspection import TABLES
from .cold_payloads import PREFIX, available
from .database import encoded
from .inspection_runtime import check_cancelled, open_readonly, stamp
from .inspection_graph import MAX_NODES

THUMBNAIL_SIZE = 64


def _image(row, kind):
    crop, data, scene, cue = row
    caption = f'Scene {scene} · cue {cue} · {kind}'
    if crop is None:
        return None, caption + ' · Crop not retained'
    if len(crop) == 69 and crop.startswith(PREFIX):
        if data is None or PREFIX + sha256(data).hexdigest().encode() != crop:
            return None, caption + ' · Retained crop unreadable'
        crop = data
    try:
        with Image.open(BytesIO(crop)) as image:
            return image.convert('RGB'), caption
    except (OSError, Image.DecompressionBombError, ValueError):
        return None, caption + ' · Retained crop unreadable'


def _batch(db, person, nodes, cold):
    result = {}
    for kind, (table, _) in TABLES.items():
        ids = [node['observation'] for node in nodes if node['kind'] == kind
               and node.get('availability') != 'unavailable_in_scope']
        if not ids:
            continue
        join = 'LEFT JOIN crop_payloads p ON length(o.crop)=69 AND p.id=o.crop' if cold else ''
        query = (f"SELECT o.id,o.crop,{'p.data' if cold else 'NULL'},s.scene,o.cue FROM {table} o "
                 f"JOIN scans s ON s.id=o.scan {join} WHERE s.scope=? AND s.namespace=? "
                 "AND o.id IN (SELECT value FROM json_each(?))")
        for row in db.execute(query, (person['scope'], person['namespace'], encoded(ids))):
            check_cancelled()
            image, caption = _image(row[1:], kind)
            if image is not None:
                image.thumbnail((THUMBNAIL_SIZE, THUMBNAIL_SIZE), Image.Resampling.LANCZOS)
            result[kind, row[0]] = image, caption
    return result


def load(config, graph, progress=lambda done,total: None):
    """Decode each retained crop once and discard full-resolution pixels promptly.

    One consistent snapshot, no network reconstruction and no persistent writes.
    Missing/historical sources retain the scoped caption returned by the reader.
    """
    revision = stamp(config.database)
    if revision != graph['revision']:
        raise ValueError('Recognition changed. Refresh the graph before loading thumbnails.')
    nodes = [n for n in graph['nodes'] if n['type']=='observation']
    if len(nodes)>MAX_NODES:
        raise ValueError('Graph thumbnail budget exceeded.')
    images, captions = {}, {}
    progress(0,len(nodes))
    with closing(open_readonly(config.database)) as db:
        cold = available(db)
        for start in range(0, len(nodes), 32):
            chunk = nodes[start:start+32]
            batch = _batch(db, graph['person'], chunk, cold)
            for done, node in enumerate(chunk, start+1):
                check_cancelled()
                image, caption = batch.get((node['kind'], node['observation']),
                                           (None, 'Observation unavailable in this scope and model.'))
                if node.get('availability') == 'unavailable_in_scope':
                    image, caption = None, 'Observation unavailable in this scope and model.'
                if image is not None:
                    images[node['id']] = image
                captions[node['id']] = caption
                progress(done, len(nodes))
    check_cancelled()
    if stamp(config.database)!=revision:
        raise ValueError('Recognition changed during thumbnail loading. Refresh the graph.')
    return dict(images=images,captions=captions,total=len(nodes),missing=len(nodes)-len(images))
