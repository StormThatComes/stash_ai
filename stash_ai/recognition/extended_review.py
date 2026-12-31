"""Opt-in projections from the same read transaction as the Builder ZIP."""
import json
import re

from .config import defaults, plain

MODES = ('standard', 'extended', 'replay')


def effective(data):
    """Traverse known configuration fields only. Drop local resources entirely."""
    def clean(name, value, schema):
        if isinstance(schema, dict) and isinstance(value, dict):
            return {k: clean(k, value[k], v) for k,v in schema.items() if k in value and
                    k not in ('names', 'database', 'ffmpeg', 'file', 'path', 'directory')
                    and not k.endswith(('_directory', '_path', '_file'))}
        if isinstance(value, (tuple,list)):
            return [clean(name, v, {'group':None,'min':None,'points':None}) for v in value]
        if isinstance(value, str):
            return value if re.fullmatch(r'[A-Za-z0-9_+.-]{1,96}', value) else None
        return value if type(value) in (float,int,bool) else None

    schema=defaults()
    schema['sapiensid']['pose']['vitpose_batch_size']=4
    return clean('',plain(data),schema)


def write_yaml(archive,data):
    """Render policy and execution using public v2 units, without local resources."""
    import yaml
    from .config_layout import PUBLIC_PATHS, get, put, v2_document, VITPOSE_BATCH
    redacted=effective(data)
    public=v2_document(data)
    policy={'version':2,'execution_file':'facial_recognition_execution.yml'}
    put(policy,'pose.point_quality',public['pose']['point_quality'])
    for path,internal in PUBLIC_PATHS.items():
        if path not in ('pose.mask.apply_to.pose_refinement',VITPOSE_BATCH):
            try:
                allowed=get(redacted,internal)
            except KeyError:
                continue
            if allowed is None and get(data,internal) is not None:
                continue
        put(policy,path,get(public,path))
    execution={'version':2,'execution':policy.pop('execution')}
    for name,value in (('facial_recognition.yml',policy),('facial_recognition_execution.yml',execution)):
        archive.writestr('config/'+name,yaml.safe_dump(value,sort_keys=False,allow_unicode=True))


def history(db, scans):
    from .fragmentation_records import key
    retained = {s['rebuild'] for s in scans.values() if s.get('rebuild')}
    if not retained:
        return
    for row in db.execute('SELECT id FROM runs'):
        token = key('r', row[0])
        if token in retained:
            data = db.execute('SELECT config FROM runs WHERE id=?',(row[0],)).fetchone()[0]
            previous = json.loads(data).get('effective')
            yield token, effective(previous) if previous else None


def write(archive, records, scans, labels, summary, comparisons, mode):
    from .fragmentation_review import document

    write_yaml(archive,records.config.data)
    document(archive, 'effective', dict(current=effective(records.config.data),
             retained=dict(history(records.db, scans))))
    from .review_domains import write as variants
    summary['body_variants'] = variants(archive,records,scans)
    from .review_inference import write as inference
    summary['inference'] = inference(archive,records,scans)
    from .review_profile import coverage, kim, profiles
    summary['kim_reasons'] = kim(archive,records,scans)
    summary['profiles'] = profiles(archive,records,scans,summary['inference']['runs'])
    summary['capture_coverage'] = coverage(summary,scans)
    from .review_history import write as decisions
    summary['decision_history'] = decisions(archive,records,scans,comparisons.references())
    from .review_geometry import write as geometry
    summary['relations'] = geometry(archive, records, scans)
    from .review_similarity import write as similarities
    summary['similarity_rows'] = similarities(archive, records, scans)
    if mode=='replay':
        from .portable_inputs import write as replay
        summary['replay'] = replay(archive, records, scans)
    summary['export_mode'] = mode
    summary['pair_selection'] = 'all_labelled_fragments'
    summary['interpretation'] = [s for s in summary['interpretation']
                                 if not s.startswith('Different-group controls')]
    summary['interpretation'].append('Every labelled pair is listed. Missing scores remain unknown.')
