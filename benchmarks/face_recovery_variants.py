"""Generate three isolated v2 scans next to the source policy, preserving relative paths."""
import argparse
from copy import deepcopy
from pathlib import Path
import yaml

from stash_ai.recognition.config import load


def generate(path):
    path = Path(path)
    load(path)
    source = yaml.safe_load(path.read_text(encoding='utf-8-sig'))
    if source.get('version') != 2:
        raise ValueError('Use a v2 policy.')
    for name in ('baseline','mesh_queries','small_28'):
        doc = deepcopy(source)
        quality = doc.setdefault('face',{}).setdefault('quality',{})
        quality.update(mesh_crop_retry=True, mesh_retry_query_only=name=='mesh_queries',
                       min_face_pixels=30, small_query_min_pixels=28 if name=='small_28' else None)
        face = doc.setdefault('matching',{}).setdefault('face',{})
        face.setdefault('samples',{}).setdefault('minimum',{})['min_face_pixels'] = 28 if name=='small_28' else 30
        face.setdefault('anchors',{}).setdefault('quality',{})['min_face_pixels'] = 30
        prefix = 'face_trial_' + name
        doc.setdefault('storage',{}).update(database=prefix+'.sqlite3',output_directory=prefix)
        out = path.with_name(prefix+'.yml')
        if out.with_suffix('.sqlite3').exists() or out.with_suffix('').exists():
            raise FileExistsError(prefix)
        with out.open('x',encoding='utf-8') as stream:
            yaml.safe_dump(doc,stream,sort_keys=False)
        load(out)
        yield out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('policy', type=Path)
    for result in generate(parser.parse_args().policy):
        print(result)
