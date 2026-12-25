"""Offline export of all current identity members and their recorded decisions.

Read one consistent SQLite snapshot. Never infer assignments from present-day
similarities, fetch media, load models, or modify recognition/Stash state.
"""
from collections import Counter, defaultdict
from contextlib import closing
from io import BytesIO
import json
from pathlib import Path

from .alignment_audit import _png, _private_directory, _write_json
from .clustering import _groups, matching_policy, strict_reference_admission
from .reference_compatibility import fallback_sql
from .config import plain
from .fragmentation_report import _open_readonly
from .models import namespace
from .pose_policy import is_anchor
from .retention_crops import StaleFaceCrop
from .scanning import scan_identity
from . import admission_report, admission_panel, assignment_explanation


from .decision_evidence import REASONS, DECISION_FIELDS, recorded, explanation

QUALITY_FIELDS = (
    'pixels', 'pose_deviation', 'roll_deviation', 'pose_contract', 'sharpness', 'exposure', 'clipped_fraction',
    'visible_face_fraction', 'landmarks_inside', 'complete', 'alignment_valid',
    'crop_bounds', 'crop_encoding',
)


def _object(raw):
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError('Invalid retained identity report metadata; expected a JSON object.')
    return value


def _select(db, model_namespace, identity_id, performer_id, scope):
    if (identity_id is None) == (performer_id is None):
        raise ValueError('Select exactly one --identity-id or --performer-id.')
    column, value = ('id', identity_id) if identity_id is not None else ('performer', performer_id)
    rows = db.execute(f'SELECT id,scope,namespace,created,performer FROM people WHERE {column}=? AND namespace=? '
                      'AND (? IS NULL OR scope=?) ORDER BY scope,id',
                      (str(value), model_namespace, scope, scope)).fetchall()
    if not rows:
        raise ValueError('No identity found for this selector, recognizer namespace and scope.')
    if len(rows) != 1:
        raise ValueError('Identity selector is ambiguous; specify --scope or --identity-id.')
    requested = person = dict(rows[0])
    seen = set()
    while True:
        if person['id'] in seen:
            raise ValueError('Identity merge history contains a cycle.')
        seen.add(person['id'])
        merge = db.execute('SELECT target FROM identity_merges WHERE source=?', (person['id'],)).fetchone()
        if merge is None:
            return requested, person
        row = db.execute('SELECT id,scope,namespace,created,performer FROM people WHERE id=?',
                         (merge['target'],)).fetchone()
        if row is None or row['scope'] != requested['scope'] or row['namespace'] != model_namespace:
            raise ValueError('Identity merge history crosses scope/namespace or has a missing target.')
        person = dict(row)


def _merges(db, person):
    rows = db.execute(
        'WITH RECURSIVE family(id) AS (SELECT ? UNION SELECT m.source FROM identity_merges m '
        'JOIN family f ON m.target=f.id) '
        'SELECT m.* FROM identity_merges m JOIN family f ON m.source=f.id ORDER BY m.created,m.source',
        (person['id'],)).fetchall()
    identifiers = {person['id']} | {row['source'] for row in rows}
    for identifier in identifiers:
        row = db.execute('SELECT scope,namespace FROM people WHERE id=?', (identifier,)).fetchone()
        if row is None or (row['scope'], row['namespace']) != (person['scope'], person['namespace']):
            raise ValueError('Identity merge history contains incompatible people.')
    return identifiers, [dict(source=row['source'], target=row['target'], created=row['created'],
                               status=row['status'], evidence=_object(row['evidence'])) for row in rows]


def _decisions(db, person, family, policy, *, observation=None, observation_ids=None):
    from .reference_roles import observation_sql
    from .decision_contexts import unpack, unpack_many
    source, args = 'observations o', []
    if observation_ids is not None:
        # Drive indexed lookups from the page even for a very large identity.
        source = 'json_each(?) page CROSS JOIN observations o ON o.id=page.value'
        args.append(json.dumps(observation_ids))
    condition = ''
    args.append(person['id'])
    if observation is not None:
        condition = " AND o.id=?"
        args.append(observation)
    result = defaultdict(list)
    rows = db.execute(f'SELECT c.* FROM {source} JOIN candidates c ON o.scan=c.scan '
        f"AND o.id={observation_sql('c')} "
        'JOIN members m ON m.observation=o.id WHERE m.person=?' + condition + ' ORDER BY c.policy,c.id', args)
    if observation_ids is None:
        decisions = ((row, unpack(db, row['payload'])) for row in rows)
    else:
        page = list(rows)
        decisions = zip(page, unpack_many(db, (row['payload'] for row in page)))
    for row, payload in decisions:
        result[payload['observation']].append({
            'candidate_id': row['id'], 'policy': row['policy'],
            'matches_current_policy': row['policy'] == policy,
            'person_id': row['person'], 'status': row['status'],
            'supports_membership': row['status'] == 'accepted' and row['person'] in family,
            'recorded': recorded(payload),
            'explanation': explanation(payload),
        })
    return result


def _assignment(decisions):
    supporting = [item for item in decisions if item['supports_membership']]
    current = [item for item in supporting if item['matches_current_policy']]
    selected = current or supporting
    categories = {REASONS.get(item['recorded'].get('reason'), ('unknown', ''))[0] for item in selected}
    category = next(iter(categories)) if len(categories) == 1 else 'unknown'
    return {
        'category': category,
        'role': ('anchor' if category.startswith('anchor') else
                 'auxiliary' if category.startswith('auxiliary') else
                 'attachment' if category in ('hybrid-attachment', 'body-merge-attachment') else 'unknown'),
        'evidence_status': ('recorded_current_policy' if current else
                            'recorded_other_policy' if supporting else 'membership_only'),
        'reason_codes': sorted({item['recorded']['reason'] for item in selected if item['recorded'].get('reason')}),
        'explanation': ('The members table assigns this observation to the reported identity. '
                        'The decisions below are recorded evidence, not a reconstruction of the original matching run.'
                        if selected else
                        'The members table assigns this observation to the reported identity, but no accepted '
                        'decision for this identity or a merged predecessor is retained; the reason is unknown.'),
    }


def _image(blob, path, *, annotate=None):
    from PIL import Image, UnidentifiedImageError
    if blob is None:
        return {'status': 'missing_crop', 'file': None}
    try:
        with Image.open(BytesIO(blob)) as original:
            rgb = original.convert('RGB')
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
        return {'status': 'invalid_crop', 'file': None}
    # Keep writes outside the decode error handler: disk/permission failures
    # must abort the export rather than masquerade as invalid retained pixels.
    with rgb:
        pixels = list(rgb.size)
        _png(rgb, path)
        annotations = annotate(rgb, path) if annotate is not None else None
    return {'status': 'exported', 'file': path.name, 'pixels': pixels,
            'source': 'retained_recognition_crop',
            **({'annotations': annotations} if annotations is not None else {})}


def export(config, output_dir, *, identity_id=None, performer_id=None, scope=None, client=None, source_factory=None,
           stream=False):
    """Publish one complete directory; failed exports leave the destination available."""
    import tempfile
    from contextlib import nullcontext
    directory = Path(output_dir).expanduser()
    if directory.exists():
        raise FileExistsError(f'Identity report output directory already exists: {directory}')
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.identity-export-', dir=directory.parent) as temporary:
        stage = _private_directory(Path(temporary) / 'export')
        with (stage / 'manifest.json').open('x', encoding='utf8') if stream else nullcontext() as sink:
            if sink:
                import os
                if os.name == 'posix':
                    os.fchmod(sink.fileno(), 0o600)
            report = _export(config, stage, identity_id, performer_id, scope, client, source_factory, sink)
        if directory.exists():
            raise FileExistsError(f'Identity report output directory already exists: {directory}')
        stage.rename(directory)
        return report


def _export(config, directory, identity_id, performer_id, scope, client, source_factory, sink):
    policy, model_namespace = matching_policy(config), namespace(config)
    from .demand_crops import Crops
    from .media import SpriteInput
    with closing(_open_readonly(config.database)) as db, closing(Crops(db,config,client,source_factory or SpriteInput)) as crops:
        requested, person = _select(db, model_namespace, identity_id, performer_id, scope)
        policies = admission_report.Policies(db, config, person['scope'], model_namespace)
        family, merges = _merges(db, person)
        merge_index = {row['source']: row for row in merges}
        invalid = db.execute('SELECT 1 FROM members m JOIN observations o ON o.id=m.observation '
            'JOIN scans s ON s.id=o.scan WHERE m.person=? AND (s.scope<>? OR s.namespace<>?) LIMIT 1',
            (person['id'], person['scope'], model_namespace)).fetchone()
        if invalid:
            raise ValueError('Identity has incompatible retained membership evidence.')
        from .body_report_policy import profile, retained
        report = {
            'format': 1, 'kind': 'recognition_identity',
            'requested_identity': requested, 'identity': person,
            'retained_body_configurations': retained(db,config,person['scope'],model_namespace,[person['id']]),
            'current_configuration': {
                'sapiensid': profile(config),
                'recognizer': config.data['models']['recognizer'], 'matching_policy': policy,
                **{key: plain(config.data[key]) for key in ('detection', 'recognition', 'clustering')},
            },
            'cue_index_base': 0, 'identity_merges': merges,
            'limitations': [
                'All current members are included without detection filtering or a sample cap; this is not a rescan.',
                'PNGs decode retained recognition crops (normally JPEG), not original thumbnails or aligned model inputs.',
                'Annotated copies show retained source landmarks mapped to crop pixels; missing geometry is not inferred.',
                'Threshold companions compare retained measurements with hash-verified scan settings when available; '
                'otherwise they explicitly use current settings only. Anchor/auxiliary gates always use current settings.',
                'Per-gate threshold boundaries do not reconstruct NMS, missing keypoint confidence or identity matching.',
                'Missing or unreadable crops cannot be recovered offline and remain explicit entries.',
                'Recorded decisions may be absent, from other policies, or overwritten by later rechecks/rebuilds.',
                'Scores are cosine similarities, not probabilities. Historical reference members, individual cohesion '
                'scores and runner-up identity IDs are not always retained; none are inferred here.',
                'Current anchor/reference eligibility describes this snapshot under the supplied configuration, '
                'not the original matching run. Original identity IDs are historical labels, not matching proof.',
            ],
            'samples': [],
        }
        detection_policy = scan_identity(config, model_namespace)
        grouping = config.data['clustering']
        compatibility = fallback_sql(db, config, model_namespace)
        reference_filter = strict_reference_admission(grouping, scan_policy=detection_policy, compatibility=compatibility)
        try:
            groups = _groups(db, person['scope'], model_namespace, grouping, people=[person['id']],
                             scan_policy=detection_policy, compatibility=compatibility)
            selected_ids = {oid for group in groups for oid in group.sample_ids}
        except ValueError as error:
            # A damaged retained vector or an exceeded budget must leave the audit readable.
            selected_ids = None
            report['current_reference_selection_error'] = str(error)
        rows = db.execute(
            'SELECT o.id,o.cue,o.seconds,o.source,o.rect,o.geometry,o.quality,o.rejected,o.crop,s.scope,s.input_sha,'
            f"({reference_filter} AND s.status='complete') AS reference_eligible, "
            's.id AS scan_id,s.scene,s.status AS scan_status,s.policy_sha AS detection_policy '
            'FROM observations o JOIN members m ON m.observation=o.id JOIN scans s ON s.id=o.scan '
            'WHERE m.person=? ORDER BY CAST(s.scene AS INTEGER),s.scene,o.cue,o.seconds,o.geometry,o.embedding,o.id',
            (person['id'],))
        def pages():
            while batch := rows.fetchmany(32):
                ids = [row['id'] for row in batch]
                decisions = _decisions(db, person, family, policy, observation_ids=ids)
                origins = defaultdict(list)
                for oid, owner in db.execute('SELECT observation,person FROM identity_origins WHERE observation '
                        'IN (SELECT value FROM json_each(?)) ORDER BY observation,person', (json.dumps(ids),)):
                    origins[oid].append(owner)
                for row in batch:
                    yield row, decisions.get(row['id'], []), origins[row['id']]
        counts = Counter()
        if sink:
            sink.write('{"samples":[')
        def append(sample):
            if sink:
                if counts['members']:
                    sink.write(',')
                json.dump(sample, sink, ensure_ascii=False, allow_nan=False)
            else:
                report['samples'].append(sample)
            counts['members'] += 1
        for index, (row, recorded, origins) in enumerate(pages(), 1):
            scene, cue = row['scene'], row['cue']
            if (not scene.isascii() or not scene.isdecimal() or int(scene) <= 0
                    or type(cue) is not int or cue < 0):
                raise ValueError('Invalid retained scene/cue identifier.')
            quality = _object(row['quality'])
            assignment = _assignment(recorded)
            name = f'scene-{int(scene)}_cue-{cue:06d}_{assignment["category"]}_face-{index:06d}.png'
            geometry = json.loads(row['geometry'])
            from .retained_annotations import export as annotate
            try:
                blob, reconstructed = crops.face_row(row, quality)
            except StaleFaceCrop as error:
                image = {'status': 'invalid_crop', 'file': None, 'reason': str(error)}
            else:
                quality = reconstructed or quality
                image = _image(blob, directory / name,
                               annotate=lambda rgb, path: annotate(rgb, path, geometry, quality.get('crop_bounds')))
                if reconstructed and image['status'] == 'exported':
                    image['source'] = 'verified_vtt_crop'
            eligible = assignment['category'] not in ('hybrid-attachment', 'body-merge-attachment') and row['rejected'] is None and row['scan_status'] == 'complete' and is_anchor(quality, config.data['clustering'])
            reference_eligible = bool(row['reference_eligible'])
            selected = row['id'] in selected_ids if selected_ids is not None else None
            sample = {
                'observation_id': row['id'], 'scene_id': scene, 'scan_id': row['scan_id'],
                'scan_status': row['scan_status'], 'cue_index': cue, 'seconds': row['seconds'],
                'detection_policy': row['detection_policy'],
                'detection_policy_matches_current': row['detection_policy'] == detection_policy,
                'retained_rejection': row['rejected'],
                'quality': {key: quality[key] for key in QUALITY_FIELDS if key in quality},
                'geometry': geometry, 'source_rect': json.loads(row['rect']),
                'assignment': assignment, 'decisions': recorded,
                'explanation': assignment_explanation.face(recorded, assignment, merge_index, person['id']),
                'original_identity_ids': origins,
                'current_anchor_eligible': eligible,
                'current_reference_eligible': reference_eligible,
                'current_reference_selected': reference_eligible and selected,
                'image': image,
            }
            from .person_collection import retained_report
            sample['person_evidence'] = retained_report(db,row['id'],config,directory,name,geometry=geometry,crops=crops if client else None)
            sample['admission'] = admission_report.face(quality, geometry, config, policies, row['detection_policy'])
            image['thresholds'] = admission_panel.export(image, sample['admission'], directory, name,
                observation=row['id'], role=assignment['role'], rejection=row['rejected'])
            evidence = sample['person_evidence']
            if 'image' in evidence:
                from .face_landmark_fallback import face_record
                evidence['admission'] = admission_report.person(evidence['metadata'], config, policies, evidence['contract'],face_evidence=face_record(row))
                evidence['image']['thresholds'] = admission_panel.export(evidence['image'], evidence['admission'], directory, 'person-'+name,
                    observation=row['id'], role='face-associated '+assignment['role'],
                    rejection=evidence['metadata'].get('identity_rejection'))
            append(sample)
            counts[image['status']] += 1
            counts[assignment['role']] += 1
        from .body_reports import iter_export_members
        for sample in iter_export_members(db,config,person,directory,policies=policies,crops=crops,merges=merge_index):
            append(sample)
            counts[sample['image']['status']]+=1
            counts[sample['assignment']['role']]+=1
        report['summary'] = {
            'members': counts['members'], 'pngs_exported': counts['exported'],
            'missing_crops': counts['missing_crop'], 'invalid_crops': counts['invalid_crop'],
            'roles': {role: counts[role] for role in ('anchor', 'auxiliary', 'unknown')+
                      (('attachment',) if counts['attachment'] else ())},
            'complete': counts['exported'] == counts['members'],
        }
        if sink:
            sink.write(']')
            for key, value in report.items():
                if key != 'samples':
                    sink.write(',' + json.dumps(key) + ':')
                    json.dump(value, sink, ensure_ascii=False, allow_nan=False)
            sink.write('}\n')
        else:
            _write_json(directory / 'manifest.json', report)
        return report


def execute(args, config):
    from contextlib import nullcontext
    import os
    from .stash import RecognitionStash
    client=(RecognitionStash(url=os.getenv('STASH_URL','http://localhost:9999'),api_key=os.getenv('STASH_API_KEY',''))
            if getattr(args,'restore_crops',False) else None)
    with closing(client) if client is not None else nullcontext():
        result = export(config, args.output_dir, identity_id=args.identity_id,
                        performer_id=args.performer_id, scope=args.scope,client=client,stream=True)
    summary = result['summary']
    print(f'Identity report written: {Path(args.output_dir).expanduser() / "manifest.json"} '
          f'({summary["pngs_exported"]}/{summary["members"]} sample PNGs)')
    return 0 if summary['complete'] else 1
