"""Read-only, bounded payload sampling for an explicitly sized VTT library."""
import json
import math
from fractions import Fraction


def estimate(db,config,*,scenes=10000,cues=300,positive_fraction=.7,faces=2.,bodies=2.,sample_scenes=32,overhead=1.35,
             other_faces=None, other_bodies=None):
    from .scan_heads import predicate
    from .cold_payloads import available,length_sql
    tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    from .models import namespace
    selected_namespace=namespace(config)
    if (other_faces is None) != (other_bodies is None):
        raise ValueError('Specify both rates for the remaining cues.')
    if any(v is not None and (not math.isfinite(v) or v < 0) for v in (other_faces, other_bodies)):
        raise ValueError('Remaining cue rates must be finite and nonnegative.')
    # Keep only the sample in Python. Use one read snapshot for the count
    # and rows, including the last scene for every multi-scene sample.
    query = ("SELECT s.id,s.scene,COUNT(*) OVER () FROM scans s WHERE s.status='complete' "
             "AND s.namespace=? AND "+predicate()+" ORDER BY s.scope,CAST(s.scene AS INTEGER),s.scene,s.id")
    selected = []
    total = 0
    for i, (scan, scene, total) in enumerate(db.execute(query, (selected_namespace,))):
        if not i:
            size = min(sample_scenes, total)
            indices = {j*(total-1)//max(1, size-1) for j in range(size)}
        if i in indices:
            selected.append((scan, scene))
    target_frames=scenes*cues
    # Avoid ceiling an extra record for 3,000,000 * (1 - 0.7).
    primary = target_frames * Fraction(str(positive_fraction))
    remainder = target_frames - primary
    report=dict(model_namespace=selected_namespace,assumptions=dict(scenes=scenes,cues_per_scene=cues,positive_fraction=positive_fraction,
                faces_per_positive_cue=faces,bodies_per_positive_cue=bodies,sqlite_overhead_factor=overhead,
                other_faces_per_cue=other_faces,other_bodies_per_cue=other_bodies),
                target_frames=target_frames,sampled_scenes=[r[1] for r in selected],
                current_complete_scans=total, components={},
                unmodelled_frames=math.ceil(remainder) if other_faces is None else 0)
    if {'body_input_pairs','body_observations'} <= tables:
        # Count actual durable payload, independently of estimated SQLite page overhead.
        samples = []
        for scan,_ in selected:
            samples.append(tuple(db.execute(
                'SELECT count(*), coalesce(sum(length(p.alternate)),0) FROM body_observations b '
                'JOIN body_input_pairs p ON p.observation=b.id WHERE b.scan=?',(scan,)).fetchone()))
        payload = sum(b for _,b in samples)
        report['paired_inputs'] = dict(sample_rows=sum(n for n,_ in samples), sample_vector_bytes=payload,
            largest_scene_vector_bytes=max((b for _,b in samples),default=0),
            reference_limit_bytes=config.data.get('sapiensid',{}).get('execution',{}).get('reference_bytes'),
            included_in_body_estimate=True)
    totals=[]
    for table,kind,per_frame in [('observations','faces',faces),('body_observations','bodies',bodies)]:
        other = other_faces if kind == 'faces' else other_bodies
        count = math.ceil(primary * Fraction(str(per_frame)) + remainder * Fraction(str(other or 0)))
        if table not in tables and count:continue
        crop=length_sql('o.crop') if available(db) else 'length(o.crop)'
        mask="COALESCE((SELECT length(mask) FROM body_quality_masks WHERE observation=o.id),0)" if kind=='bodies' and 'body_quality_masks' in tables else '0'
        fields=['COALESCE(length(o.embedding),0)',f'COALESCE({crop},0)',mask,
                'length(CAST(o.geometry AS BLOB))+length(CAST(o.quality AS BLOB))']
        if kind == 'bodies' and 'body_input_pairs' in tables:
            fields[0] += '+COALESCE((SELECT length(alternate)+32 FROM body_input_pairs WHERE observation=o.id),0)'
        # Include every stored face-conditioned projection. A shared
        # address is charged at pointer size, without duplicating body data.
        if kind == 'faces' and 'person_evidence' in tables:
            projection_crop = length_sql('p.crop') if available(db) else 'length(p.crop)'
            fields.append('(SELECT COALESCE(SUM(length(CAST(p.metadata AS BLOB)) + '
                          f'COALESCE(length(p.embedding),0) + COALESCE({projection_crop},0)),0) '
                          'FROM person_evidence p WHERE p.observation=o.id)')
        else:
            fields.append('0')
        rows=[]
        scene_means=[]
        for scan,_ in selected if table in tables else ():
            # Rank only narrow keys. Resolve at most 1000 payloads per scan,
            # including both ends even if the number of people per cue varies.
            sample=list(db.execute(f'''
                WITH ranked AS (
                  SELECT id, row_number() OVER (ORDER BY cue,id)-1 AS i, count(*) OVER () AS n
                  FROM {table} WHERE scan=?
                )
                SELECT {",".join(fields)} FROM ranked r JOIN {table} o ON o.id=r.id
                WHERE n<=1000 OR i=0 OR i*999/(n-1)>(i-1)*999/(n-1)
            ''',(scan,)))
            rows.extend(sample)
            if sample:
                scene_means.append(sum(r[1] for r in sample)/len(sample))
        parts={name:sum(r[i] for r in rows)/len(rows) for i,name in enumerate(('embedding','crop','mask','metadata','person_evidence'))} if rows else None
        mean=sum(parts.values()) if parts else None
        projected=0 if not count else math.ceil(count*mean*overhead) if mean is not None else None
        report['components'][kind]=dict(sample_rows=len(rows),target_rows=count,mean_payload_bytes=parts,
            sampling='evenly_spaced_rows_per_scene', empty_crop_fraction=sum(not r[1] for r in rows)/len(rows) if rows else None,
            scene_mean_crop_range=[min(scene_means),max(scene_means)] if scene_means else None,
            projected_bytes=projected,projected_at_largest_sample_bytes=0 if not count else math.ceil(count*max(map(sum,rows))*overhead) if rows else None)
        if projected is not None:totals.append(projected)
    complete=db.execute("SELECT COUNT(*) FROM scans WHERE status='complete' AND namespace=?",(selected_namespace,)).fetchone()[0]
    history=max(1.,complete/max(1,total))
    report['observed_scan_history_factor']=history
    report['projected_current_evidence_bytes']=sum(totals) if len(totals)==2 else None
    report['projected_with_observed_history_bytes']=math.ceil(sum(totals)*history) if len(totals)==2 else None
    report['projected_all_frames_bytes'] = (None if report['unmodelled_frames'] else
                                            report['projected_current_evidence_bytes'])
    ex=config.data['execution']
    report['configured_reserves_bytes']={k:ex.get(k,0) for k in ('rebuild_scratch_bytes','rebuild_checkpoint_bytes','inference_cache_bytes','derived_cache_bytes','media_cache_bytes','disk_free_bytes')}
    report['limits']=['Payload estimates include rejected rows and resolve cold crop addresses; duplicate crops may overestimate storage.',
        'Sampled scenes may not represent the library. Largest-sample values are sensitivity scenarios, not confidence intervals.',
        'SQLite overhead is an explicit assumption. Identity indices, model assets, publications, WAL peak and extra history require separate headroom.',
        'Configured cache/scratch reserves are ceilings, not measured simultaneous usage. No runtime or GPU throughput is inferred.']
    if report['unmodelled_frames']:
        report['limits'].append('Rows and bytes are subtotals. Rates for the remaining frames are unknown.')
    return report


def execute(args,config):
    from .db_maintenance import _path,_connect,_header,_files
    path=_path(config.database)
    with _connect(path) as db:
        db.execute('BEGIN');_header(db)
        report=estimate(db,config,scenes=args.target_scenes,cues=args.cues_per_scene,
            positive_fraction=args.positive_fraction,faces=args.faces_per_cue,bodies=args.bodies_per_cue,
            other_faces=args.other_faces_per_cue, other_bodies=args.other_bodies_per_cue,
            sample_scenes=args.sample_scenes,overhead=args.sqlite_overhead)
        report['current_files_bytes']=_files(path)
    print(json.dumps(report,indent=2))
    return 0
