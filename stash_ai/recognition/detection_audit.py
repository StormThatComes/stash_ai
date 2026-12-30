"""Fresh, read-only full-cue face/pose detection exports for visual tuning."""
from contextlib import ExitStack, contextmanager
from pathlib import Path

from stash_ai.runtime.cleanup import closing
from .alignment_audit import _png, _private_directory, _write_json
from .config import plain
from .detection_session import detector_factory as default_detector, load_detector, open_scene, audit_context, temporal_enabled
from .detection_associations import REASON_LABELS, explain_associations, face_label
from .detection_callouts import draw_leaders, label_height, layout_faces
from .body_collection import public_person
from .detection_masks import MaskOptions, append_details, draw_masks, draw_prompts
from .person_audit import BOX_COLOR, _draw
from .person_association import head_error_limit, policy as association_policy
from .pose_mask_capture import capture_masks
from . import pose_deduplication_audit as dedup_audit
from . import landmark_repair_audit


PERSON_COLORS = ((128, 0, 128), (0, 128, 0), (0, 0, 255))  # purple, green, blue
OVERFLOW_COLOR = (255, 0, 0)  # red for every subsequent person
UNMATCHED_FACE_BOX_COLOR = (255, 0, 0)


def _person_color(index):
    return PERSON_COLORS[index] if index < len(PERSON_COLORS) else OVERFLOW_COLOR


def _label(image, bounds, text, *, color):
    from PIL import ImageDraw
    painter = ImageDraw.Draw(image)
    box = painter.textbbox((0, 0), text)
    height = label_height(painter, text)
    x = max(0, min(bounds[0], image.width - (box[2] - box[0]) - 2))
    y = max(0, min(bounds[1] - height, image.height - height))
    painter.text((x, y), text, fill=color, stroke_width=1, stroke_fill=(0, 0, 0))


@contextmanager
def render_frame(image, detector, scene_id, index, cue, *, mask_options=None, quality_settings=None):
    """Draw one fresh detection using the same annotations in scene and sweep audits."""
    mask_options = mask_options or MaskOptions()
    with landmark_repair_audit.capture() as landmark_reports, dedup_audit.capture(image) as dedup_reports, capture_masks(
            image, enabled=mask_options.view != 'off') as masks, detector.prepared_frame(image):
        from .contact_measurements import capture
        with capture() as trials:
            faces = detector.detect(image, force_pose=True)
        from .detection_phases import active, finish, mesh_note
        history = active(image)
        if quality_settings is not None and history is not None and not history.samples_only:
            policy = quality_settings.get('sapiensid', {}).get('pose', {}).get('refinement', {})
            requested = policy.get('rf_contact_mesh') or policy.get('rf_contact_mesh_preview') == 'always'
            if requested and not any(p.title.startswith(('Body mesh |', 'Contact Mesh')) for p in history.phases):
                reason = ('enable masks and rf_mask_first' if not (policy.get('enabled') and policy.get('rf_mask_first'))
                          else 'no people' if not detector.frame_people else 'RF mask-first did not run')
                mesh_note(image, None, None, reason, skipped=True)
        finish(image)
        people = detector.frame_people
        deduplication = dedup_reports[0] if dedup_reports else None
        person_colors = [_person_color(i) for i in range(len(people))]
        explanations = explain_associations(faces, people, detector.face_matches, head_error_limit(getattr(detector, 'config', None)))
        face_labels = [face_label(i, face, match, explanation)
                       for i, (face, match, explanation) in enumerate(zip(
                           faces, detector.face_matches, explanations))]
        layouts, output_size = layout_faces(image, faces, people, face_labels)
        name = f'scene-{scene_id}_cue-{index:06d}.png'
        record = dict(shot=getattr(image,'_recognition_cue_signature',(None,None))[1], previous_cue_available=bool(getattr(image,'_previous_cue_available',False)),cue_index=index, start_seconds=float(cue.start), end_seconds=float(cue.end),
                      source_rect=list(cue.rect), source_dimensions=list(image.size),
                      output_dimensions=list(output_size), file=name, faces=[], people=[])
        if trials:
            record['contact_trials'] = dict(attempts=trials, seconds=sum(t['seconds'] for t in trials))
        if quality_settings is not None:
            from .tune_sharpness import preview
            if measurements := preview(image, faces, people, quality_settings):
                record['sharpness_preview'] = measurements
        if landmark_reports:
            record['face_landmark_repairs'] = landmark_reports
        from PIL import Image, ImageDraw
        with Image.new('RGB', output_size, (24, 24, 24)) as annotated:
            annotated.paste(image, (0, 0))
            with annotated.crop((0, 0, *image.size)) as mask_overlay:
                draw_masks(mask_overlay, people, masks, mask_options, _person_color)
                dedup_audit.draw_removed(mask_overlay, deduplication)
                annotated.paste(mask_overlay, (0, 0))
            draw_leaders(annotated, faces, layouts, image.size)
            # Render pose over leaders, clipped to the source cue even
            # when overflow face annotations need a larger canvas.
            with annotated.crop((0, 0, *image.size)) as source_overlay:
                draw_prompts(source_overlay, people, mask_options)
                for person_index, person in enumerate(people):
                    color = person_colors[person_index]
                    refinement = person.get('pose_refinement', {})
                    if refinement.get('box_expanded'):
                        ImageDraw.Draw(source_overlay).rectangle(refinement['detector_bounds'],
                                                                 outline=(160, 160, 160), width=1)
                    drawn = _draw(source_overlay, person['bounds'], person['keypoints'],
                                  box_color=color, point_color=color)
                    record['people'].append(dict(person_index=person_index, **public_person(person),
                        drawn_indices=drawn, annotation_color=list(color)))
                for person_index, person in enumerate(people):
                    left, _, _, bottom = person['bounds']
                    _label(source_overlay, (left, bottom), f'P{person_index} {person["score"]:.3f}',
                           color=person_colors[person_index])
                annotated.paste(source_overlay, (0, 0))
            for face_index, face in enumerate(faces):
                layout = layouts[face_index]
                person_index = detector.face_matches[face_index]
                box_color = UNMATCHED_FACE_BOX_COLOR if person_index is None else BOX_COLOR
                drawn = _draw(annotated, layout['bounds'], layout['landmarks'],
                              face_only=True, box_color=box_color, point_color=BOX_COLOR)
                record['faces'].append(dict(face_index=face_index, box=list(face.box), score=face.score,
                    landmarks_available=getattr(face, 'landmarks_available', True),
                    landmarks=[list(point) for point in face.landmarks], drawn_indices=drawn,
                    annotation_color=list(BOX_COLOR), box_color=list(box_color),
                    display_offset=layout['offset'],
                    display_bounds=layout['bounds'], display_landmarks=layout['landmarks'],
                    person_index=person_index, association=explanations[face_index]))
                _label(annotated, layout['bounds'], face_labels[face_index], color=BOX_COLOR)
            with append_details(image, annotated, people, masks, mask_options, _person_color) as (output, details):
                record['mask_visualization'] = details
                with dedup_audit.append_explanations(output, deduplication) as final:
                    record['output_dimensions'] = list(final.size)
                    if deduplication is not None:
                        record['pose_deduplication'] = deduplication
                    yield final, record


def audit_scene(source, detector, scene_id, directory, *, progress=None, cue_index=None, mask_options=None):
    """Keep full source coordinates and all post-NMS detections, including faceless people."""
    frames = []
    counts = dict(cues_exported=0, faces_detected=0, people_detected=0, cues_without_detections=0)
    temporal = temporal_enabled(getattr(detector,'config',None))
    indices = ([cue_index-1,cue_index] if temporal and cue_index else [cue_index])
    selected = source.frames() if cue_index is None else source.frames_indices(indices)
    shot = None
    with closing(selected, name='close detection audit frames') as images:
        for index, cue, image in images:
            # SpriteInput owns its images; the nested close also supports injected
            # sources and covers detection/export failures before the next yield.
            with closing(image, name='close detection audit image'):
                shot = audit_context(image,detector,scene_id,index,cue,shot)
                if cue_index is not None and index != cue_index:
                    with detector.prepared_frame(image):
                        detector.detect(image,force_pose=True)
                    continue
                with render_frame(image, detector, scene_id, index, cue, mask_options=mask_options) as (annotated, record):
                    _png(annotated, directory / record['file'])
                frames.append(record)
                counts['cues_exported'] += 1
                counts['faces_detected'] += len(record['faces'])
                counts['people_detected'] += len(record['people'])
                counts['cues_without_detections'] += int(not record['faces'] and not record['people'])
                if progress is not None:
                    progress.advance(faces=counts['faces_detected'], people=counts['people_detected'])
    expected = len(source.cues) if cue_index is None else 1
    if counts['cues_exported'] != expected:
        raise ValueError('Detection audit did not export every selected VTT cue.')
    return dict(scene_id=scene_id, counts=counts, frames=frames,
                vtt_source_fingerprint=source.fingerprint, vtt_coverage=dict(source.coverage))


def execute(args, config, *, services=None, detector_factory=None):
    """Load only detector models; never open identity state or publish to Stash."""
    from tqdm import tqdm
    from stash_ai.runtime.console import present, activity
    from stash_ai.runtime.report import RunReport
    from .progress import WorkProgress
    from .run import Services

    directory = Path(args.output_dir).expanduser()
    if directory.exists():
        raise FileExistsError(f'Detection audit output directory already exists: {directory}')
    cue_index = getattr(args, 'cue_index', None)
    sweep = getattr(args, 'sweep', None)
    mask_options = MaskOptions.from_args(args)
    if cue_index is not None and (type(cue_index) is not int or cue_index < 0):
        raise ValueError('Detection audit cue index must be a nonnegative integer.')
    variants = None
    if sweep is not None:
        if cue_index is None:
            raise ValueError('Detection audit --sweep requires --cue-index.')
        from .detection_sweep import load_variants
        variants = load_variants(sweep, config)
    services = services or Services()
    detector_factory = detector_factory or default_detector
    report = RunReport(args.progress_style == 'verbose', tqdm.write)
    with present(report, args.progress_style, status_position=1):
        with ExitStack() as stack:
            with activity(report, 'Load scene VTT and sprites'):
                source = stack.enter_context(open_scene(services, config, args.scene_id))
            if cue_index is not None and cue_index >= len(source.cues):
                raise ValueError(f'Cue index {cue_index} is outside this scene; valid indices: 0..{len(source.cues)-1}.')
            if variants is not None:
                from .detection_sweep import audit_sweep
                directory = _private_directory(directory)
                result = audit_sweep(source, variants, args.scene_id, cue_index, directory,
                                     services, detector_factory, report, mask_options=mask_options)
            else:
                with activity(report, 'Load face and pose detectors'):
                    detector = load_detector(services, config, detector_factory, report.write)
                with closing(detector, name='close detection audit detectors'):
                    directory = _private_directory(directory)
                    total = len(source.cues) if cue_index is None else 1
                    with WorkProgress(report, 'Export detection audit', total, unit='cue', key='cues') as progress:
                        result = audit_scene(source, detector, args.scene_id, directory, progress=progress,
                                             cue_index=cue_index, mask_options=mask_options)
            manifest = dict(
                format=4 if variants is not None else 3,
                kind='recognition_detection_sweep' if variants is not None else 'recognition_detection_audit',
                cue_index_base=0,
                configuration={
                    'models': plain(config.data['models']),
                    'detection': plain(config.data['detection']),
                    'pose': plain(config.data['sapiensid']['pose']),
                    'sapiensid_enabled': config.data['sapiensid']['enabled'],
                    'collection_enabled': config.data['sapiensid']['collection']['enabled'],
                    'configured_max_cues': config.data['execution']['max_cues'],
                },
                execution=dict(max_cues=0, force_pose=True, embeddings=False),
                annotations=dict(person_colors=[list(c) for c in PERSON_COLORS],
                    sam_masks=mask_options.metadata(),
                    pose_deduplication='Optional first-pass PMPose core agreement suppresses duplicate candidates '
                        'before SAM and face association. D indices refer to candidates after detector box NMS/score '
                        'filtering; P indices refer to surviving people. Gray dashed boxes are removed candidates. '
                        'Deduplication legend_offset is frame-local; add source_offset in sweeps.',
                    person_color_names=['purple', 'green', 'blue'], overflow_color=list(OVERFLOW_COLOR),
                    face_color=list(BOX_COLOR),
                    unmatched_face_box_color=list(UNMATCHED_FACE_BOX_COLOR),
                    association_reasons=REASON_LABELS,
                    face_person_association=association_policy(config),
                    color_assignment='Per cue, pose colors follow person detection order; fourth and later '
                                     'people are red. Face points and labels are yellow. Face boxes are '
                                     'red when person_index is null, otherwise yellow; each face records box_color.',
                    pose_point_order='COCO17 (0..16)',
                    face_point_order='five face-detector landmarks (0..4)',
                    labels='F=index and score of face; -> P=index of matched person or unmatched; '
                           'unmatched faces add a reason below, with P/F candidate or competitor indices; '
                           'P=index and score of person; pose labels match boxes; face labels are yellow',
                    face_layout='Face boxes and landmarks are translated together to free space or a right '
                                'gutter. Faint dashed leaders and hollow origins link valid source landmarks '
                                'to display landmarks. Pose is drawn above leaders.',
                    coordinates='box/landmarks and person bounds/keypoints use cue-local source pixels; '
                                'face boxes are xywh, bounds are xyxy. display_offset is [dx,dy]; '
                                'display_bounds/display_landmarks use PNG pixels. Boxes are clipped to the '
                                'source before translation; omitted display landmarks are [-1,-1]. '
                                'The source stays unscaled at [0,0]; output_dimensions includes any gutter.'),
                limitations=[
                    'Both detectors run on every selected cue/trial, even when sapiensid/independent collection is disabled.',
                    'Configured score/NMS/result-count and pose-keypoint thresholds apply, including PMPose presence/visibility. Suppressed detections are unavailable.',
                    'All returned detections are drawn, without face/person quality, anchor or identity filtering.',
                    'With mask refinement, gray outlines show original expanded detector boxes; JSON records refinement decisions. '
                    'Mask overlays use cleaned masks when available, otherwise raw SAM masks; rejected results use dashed contours. '
                    'Mask panels and legends are appended below the unchanged source/face layout.',
                    'Missing/low-confidence/out-of-bounds keypoints are omitted, never inferred.',
                    'PNG pixels come from VTT sprites, not decoded video. No resizing or identity inference is performed.',
                    'Colors are local to each cue, not persistent identities across cues.',
                ],
                scene=result)
            if cue_index is not None:
                manifest['execution']['cue_index'] = cue_index
            if variants is not None:
                manifest['annotations']['coordinates'] += (
                    ' In sweep format 4, display geometry and frame output_dimensions are panel-local; '
                    'add each frame source_offset to obtain combined PNG coordinates. panel_offset '
                    'includes the header; scene.output_dimensions describes the complete stacked PNG.')
                manifest['execution']['independent_trials'] = True
            _write_json(directory / 'manifest.json', manifest)
            report.console.finish_rendering()
            report.write(f'Detection audit: {directory} | scene {args.scene_id} | ' +
                         ' '.join(f'{key}={value}' for key, value in result['counts'].items()))
    return 0
