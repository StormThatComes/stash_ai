"""Opt-in CPU snapshots of one cue's actual inference stages, for the desktop tuner."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import wraps
import sys

from .pose_refinement_config import retained_head_retry
from .detection_phase_timing import Clock, Timing


_CURRENT = ContextVar('detection_phases', default=None)
MAX_BYTES = 64 * 1024**2
MAX_PHASES = 256


@dataclass(frozen=True)
class Person:
    label: str
    bounds: tuple
    points: tuple = ()
    mask: object = None  # (shape, packed bytes), shared between immutable snapshots
    positive: tuple = ()
    negative: tuple = ()
    note: str = ''
    rejected: bool = False
    scores: tuple = ()
    probabilities: tuple = ()
    score_kind: str = 'confidence'
    probability_kind: str = 'unavailable'
    raw_points: tuple = ()
    states: tuple = ()
    point_reasons: tuple = ()
    alignment: tuple = ()
    mesh: tuple | None = None  # sampled screen triangles and a packed silhouette
    projection: tuple | None = None  # final comparison, at rasterizer resolution
    limb_gaps: tuple = ()


@dataclass(frozen=True)
class Phase:
    title: str
    people: tuple
    timing: Timing | None = None


class DetectionResult(tuple):
    """Keep the existing (image, JSON record) API; history is never serialized."""
    def __new__(cls, image, record, phases):
        value = super().__new__(cls, (image, record))
        value.phases = phases
        return value


class History:
    def __init__(self, image, backend=None, *, samples_only=False):
        self.image = image
        self.backend = backend
        self.phases = []
        self.samples_only = samples_only
        self.mesh_preview = None
        self.samples = []
        self.samples_omitted = 0
        self.people = ()
        self.bytes = self.omitted = 0
        self.clock = Clock()
        self.save('Original cue', ())
        self.clock.start()

    def save(self, title, people):
        with self.clock.snapshot():
            self._save(title, people)

    def _save(self, title, people):
        # Count even shared tuples/masks again: a conservative bound also covers
        # unusually large sets of negative prompts, not just typical COCO17 rows.
        def size(value):
            return sys.getsizeof(value) + (sum(size(v) for v in value) if isinstance(value, tuple) else 0)
        charge = 256 + size(title) + sum(512 + sum(size(v) for v in vars(p).values()) for p in people)
        if self.omitted or len(self.phases) >= MAX_PHASES or self.bytes + charge > MAX_BYTES:
            self.omitted += 1
            return
        self.people = tuple(people)
        self.phases.append(Phase(title, self.people, self.clock.checkpoint()))
        self.bytes += charge

    def render(self, source, index):
        from .detection_phase_render import render
        return render(source, self.phases[index])


@contextmanager
def capture(image, *, enabled=True, backend=None, samples_only=False):
    history = History(image, backend, samples_only=samples_only) if enabled else None
    token = _CURRENT.set(history)
    try:
        yield history
    finally:
        _CURRENT.reset(token)
        if history is not None:
            history.clock.finish()
            history.image = None  # No inference image or GPU owner survives the run.


def active(image):
    history = _CURRENT.get()
    return history if history is not None and history.image is image else None


def observing(image):
    return active(image) is not None or getattr(image, '_review_phases', None) is not None


def finish(image):
    """Freeze the final interval before audit annotations or UI rendering begin."""
    history = active(image)
    if history is not None:
        history.clock.finish()


def _snapshot(function):
    @wraps(function)
    def call(image, *args, **kwargs):
        history = active(image)
        if history is None and (trace := getattr(image, '_review_phases', None)) is not None:
            # Activate only inside the snapshot, never inside inference or cache checks.
            token = _CURRENT.set(trace)
            try:
                with trace.clock.snapshot():
                    return function(image, *args, **kwargs)
            finally:
                _CURRENT.reset(token)
        if history is None or history.samples_only or history.clock.final is not None:
            return
        with history.clock.snapshot():
            return function(image, *args, **kwargs)
    return call


def _xy(points):
    return tuple(tuple(float(v) for v in xy) for xy in points)


def _contact_details(record):
    trace = record.get('rf_pose', {})
    report = record.get('rf_contact_check') or {}
    fields = []
    if retry := retained_head_retry(record):
        fields.append(f"head retry={retry['result']} ({retry.get('source', 'skipped')})")
        if retry.get('crop_skipped') == 'budget':
            fields.append('head crop skipped=budget')
    if event := trace.get('pose_ownership'):
        from .pose_anchor_rules import POINTS
        joints = ', '.join(POINTS[k] for k in event.get('shared', ()))
        fields.append(f"pose {event['result']} vs D{event['peer_index']} ({joints})")
        if event.get('retry_reason'):
            fields.append(f"pose retry={event['retry_reason']}")
        if record.get('pose_ownership_blocked'):
            fields.append('body embedding withheld')
    reasons = report.get('signals') or trace.get('contact_signals')
    if reasons:
        fields.append('contact=' + ', '.join(reasons))
    if profile := trace.get('leg_profile'):
        fields.append(f"leg bands={profile['peak']} across {profile['consecutive']} rows")
    for width in trace.get('limb_width', ()):
        fields.append(f"limb {width['segment']} width={width['width']} px offset={width['offset']:.0%}")
    if 'contact_unsupported' in trace:
        fields.append(f"outside pose={trace['contact_unsupported']:.1%}")
    if parts := trace.get('part_regions'):
        fields.append(f"parts feet={parts['feet']} heads={parts['heads']}")
    if extra := trace.get('extra_limb_regions'):
        fields.append('surplus parts=' + ', '.join(hit['part'] for hit in extra))
    if trace.get('rtmo_crop'):
        fields.append(f"RTMO crop={trace['rtmo_crop']}")
    if 'rtmo_rivals' in trace:
        fields.append(f"RTMO rival views={len(trace['rtmo_rivals'])}")
    if segments := trace.get('temporal_segments'):
        fields.append('adjacent joints=' + ','.join(str(s['joint']) for s in segments))
    if skipped := record.get('rf_negative_skip'):
        fields.append('Negative Mask skipped, ' + skipped)
    if 'contact_reserved_jobs' in trace or 'reserved' in report:
        fields.append(f"reserved jobs={report.get('reserved', trace.get('contact_reserved_jobs'))}")
    if report:
        decision = 'accepted' if report['result'] == 'recovered' else 'kept original'
        fields.append(f"local pair {decision} ({report['result']})")
        fields.append(f"people={report['people']} queries={report['local_candidates']}")
        if views := report.get('views'):
            fields.append('crop views=' + ', '.join(f"{v['angle']}° ({v['count']})" for v in views))
        if hint := report.get('expanded_crop'):
            fields.append('wider view from ' + ('weak detection' if 'box' in hint else 'nearby face'))
        if 'previous_support' in report:
            fields.append(f"joint support={report['previous_support']} to {report['proposed_support']}")
        if ranked := report.get('ranked'):
            fields.append(f'ranked pairs={len(ranked)}')
        if attempts := report.get('attempts'):
            fields.append('trials=' + ', '.join(f"{a['angle']}° {a['result']}" for a in attempts))
        if 'angle' in report:
            fields.append(f"selected={report['angle']}° IoU={report['support_iou']:.3f}")
        if report.get('limited'):
            fields.append('crop search limited by budget')
        if 'remaining' in report:
            fields.append(f"jobs left={report['remaining']}")
    for candidate in record.get('rf_contact_candidates', ()):
        fields.append(f"{candidate['source']} proposal={candidate['result']}")
    if generation := record.get('rf_mesh_generation'):
        fields.append(f"mesh prompts={generation['peer']} ({generation.get('mesh', 'unavailable')})")
    if anatomy := record.get('rf_mesh_anatomy'):
        from .rf_mesh_anatomy import describe
        fields.append(describe(anatomy))
    mesh = report.get('mesh') or record.get('rf_negative_check', {}).get('mesh')
    if mesh:
        fields.append(f'3D fit={mesh}')
    for fit in (generation, report, record.get('rf_negative_check')):
        if fit and fit.get('mesh_conditioning') and fit.get('mesh') not in ('budget', 'other_pair'):
            mode = fit['mesh_conditioning']
            fields.append('3D input=RF masks' if mode == 'rf' else f'3D input=boxes ({mode})')
            break
    return ''.join(' | ' + value for value in fields)


def _details(person, record):
    note = record.get('reason') or record.get('status', '')
    if note == 'rejected' and not record.get('reason'):
        note = 'validated candidate'
    if trace := record.get('rf_pose'):
        note += f" | roll={trace.get('angle', 0)}°"
        if 'margin' in trace:
            note += f" | RF margin={trace['margin']:.3f}"
        for limb, angle in trace.get('limb_angles', {}).items():
            note += f" | {limb}={angle}°"
        trial = trace.get('selected') or next(
            (v for v in trace.get('variants', ()) if v['angle'] == trace.get('angle')), None)
        if trial:
            note += (f" | supported={trial['supported']} foreign={trial['foreign']}"
                     f" verified={trial['verified']} adjacent={len(trial['adjacent_limbs'])}")
        if record.get('rf_roi'):
            note += " | local RF crop"
        if record.get('rf_sam'):
            note += " | SAM fallback"
        if correction := record.get('rf_negative') or record.get('rf_negative_check'):
            note += f" | Negative Mask {correction['source']} {correction['result']}"
            if side := correction.get('limb_support'):
                note += f" | limb prompts={side}"
            if 'rf_negative' in record:
                note += f" (-{correction['removed_pixels']} px)"
        if record.get('rf_limb_prompts'):
            note += " | measured limb prompts"
        if 'rf_seed' in record:
            note += " | mask only, geometric seed"
    note += _contact_details(record)
    if 'rf_seg_angle' in record:
        note += f" | RF-Seg={record['rf_seg_angle']}°"
    trace = record.get('rf_pose', {})
    if 'unsupported_fraction' in trace:
        note += f" | unexplained={trace['unsupported_fraction']:.1%}"
    if 'merged_signal' in trace:
        note += f" | merge risk={trace['merged_signal']}"
    for field, label in (('rf_pair_retry', 'pair'), ('rf_detector_retry', 'detector'),
                         ('rf_limb_check', 'limbs')):
        if report := record.get(field):
            note += f" | {label}={report['result']}"
            for hit in report.get('conflicts', ()):
                note += f" P{hit['owner']} joint {hit['joint']} ({hit['foreign']}/9, {hit['evidence']})"
    if 'mask_score' in record:
        note += f" | mask score={record['mask_score']:.3f}"
    if 'mask_variant' in record:
        note += f" | candidate={record['mask_variant']}"
    if 'mask_instance' in record:
        note += f" | instance={record['mask_instance']}"
    if 'rf_core_hits' in record:
        original = record.get('rf_pose', {}).get('query')
        note += (f" | RF rerank from {original}, core={record['rf_core_hits']}"
                 f" spill={record['rf_spill']}")
    for field in ('component_edits', 'bridge_cuts'):
        if record.get(field):
            note += f" | {field}: {len(record[field])}"
    for field in ('restored_first_pass_joints', 'withheld_rival_joints', 'mask_ownership_withheld'):
        if record.get(field):
            note += f" | {field}: {record[field]}"
    if record.get('mask_usage'):
        note += ' | mask uses: ' + ', '.join(k for k, v in record['mask_usage'].items() if v)
    if record.get('mask_applied'):
        note += ' | applied: ' + (', '.join(k for k, v in record['mask_applied'].items() if v) or 'none')
    return replace(person, positive=_xy(record.get('prompt_points', ())),
                   negative=_xy(record.get('negative_points', ())), note=note,
                   rejected=bool(record.get('mask_conflict') or
                                 record.get('reason') and not record.get('overlap_mask')))


@_snapshot
def boxes(image, bounds):
    history = active(image)
    if history is not None:
        history.save('Person boxes (after detector NMS)',
                     [Person(f'D{i}', tuple(b)) for i, b in enumerate(bounds)])


def _quality_mask(image, person, record):
    if not record.get('overlap_mask') or record.get('mask_conflict'):
        return person
    import numpy as np
    from .person_geometry import unpack_mask
    left, top, right, bottom = (int(v) for v in person.bounds)
    pixels = np.zeros((image.height, image.width), dtype=bool)
    pixels[top:bottom, left:right] = unpack_mask(record['overlap_mask'], right-left, bottom-top)
    return replace(person, mask=(pixels.shape, np.packbits(pixels, axis=None).tobytes()))


@_snapshot
def pose(image, title, bounds, prediction, *, records=None, indices=None, labels=None, reset=False):
    history = active(image)
    if history is None:
        return
    if history.omitted:
        history.omitted += 1
        return
    import numpy as np
    from .detection_point_details import score_kind, probability_kind
    points, scores = prediction[:2]
    probabilities = prediction[2] if len(prediction) > 2 else {}
    rows = [] if reset else list(history.people)
    slots = list(range(len(bounds))) if indices is None else indices
    for offset, (i, box) in enumerate(zip(slots, bounds)):
        person = rows[i] if i < len(rows) else Person(f'P{i}', tuple(box))
        xy = np.where((scores[offset] > 0)[:, None], points[offset], -1)
        person = replace(person, bounds=tuple(box), points=_xy(xy),
                         label=labels[offset] if labels is not None else person.label,
                         scores=tuple(float(v) for v in scores[offset]),
                         probabilities=tuple((key, tuple(float(v) for v in probabilities[key][offset]))
                                             for key in ('presence', 'visibility', 'flip_agreement') if key in probabilities),
                         score_kind=score_kind(history.backend),
                         probability_kind=probability_kind(history.backend, probabilities),
                         raw_points=_xy(points[offset]), states=(), point_reasons=())
        if records is not None:
            person = _details(person, records[offset])
            person = _quality_mask(image, person, records[offset])
        if i < len(rows):
            rows[i] = person
        else:
            rows.append(person)
    history.save(title, rows)


@_snapshot
def notes(image, title, records):
    history = active(image)
    if history is not None:
        history.save(title, [_details(p, r) for p, r in zip(history.people, records)])


def masked_pose(image, jobs, prediction):
    if observing(image):
        pose(image, 'Masked pose pass (before acceptance / joint fusion)',
             [box for _, box, _, _ in jobs], prediction, indices=[i for i, _, _, _ in jobs])


def refined_pose(image, title, prediction, records):
    if observing(image):
        pose(image, title, [r['bounds'] for r in records], prediction, records=records)


@_snapshot
def output_people(image, people, *, prediction=None, settings=None):
    history = active(image)
    if history is not None:
        from .detection_point_details import output_person
        rows = [output_person(p, i, raw=prediction[0][i] if prediction is not None else None,
                              settings=settings) for i, p in enumerate(people)]
        # Reuse only the corresponding mask, never another candidate's points/scores.
        for i, row in enumerate(rows):
            if i < len(history.people):
                old = history.people[i]
                if old.bounds == row.bounds and old.raw_points == row.raw_points:
                    row = replace(row, mask=old.mask, label=old.label)
            rows[i] = _quality_mask(image, row, people[i].get('pose_refinement', {}))
        history.save('After output keypoint filters', rows)


@_snapshot
def mask(image, title, index, pixels, record, *, positive=None, negative=None, rejected=None):
    history = active(image)
    if history is None:
        return
    if history.omitted:
        history.omitted += 1
        return
    import numpy as np
    rows = list(history.people)
    if index >= len(rows):
        return
    person = _details(rows[index], record)
    packed = None if pixels is None else (pixels.shape, np.packbits(pixels, axis=None).tobytes())
    person = replace(person, mask=packed)
    if positive is not None:
        person = replace(person, positive=_xy(positive), negative=_xy(negative))
    if rejected is not None:
        person = replace(person, rejected=rejected)
    rows[index] = person
    history.save(f'{person.label} | {title}', rows)


def _preview(history, title, rows):
    # A probe can have a different person count and order. The next mask
    # snapshot must still refer to the current detector/pose slots.
    saved = history.people
    if history.mesh_preview is not None:
        title += f' | Preview only P{history.mesh_preview}'
    try:
        history.save(title, rows)
    finally:
        history.people = saved


@_snapshot
def rf_pool(image, angle, pool, chosen, *, description):
    """Show an RF segmentation view even when the detector returned no boxes."""
    import numpy as np
    history = active(image)
    if history.omitted:
        history.omitted += 1
        return
    rows = []
    for p in pool:
        selected = p.query in chosen
        status = description if selected else 'outside shortlist'
        note = f'{status} | RF score={p.score:.3f}'
        rows.append(Person(f'Q{p.query}', p.extent(), note=note, rejected=not selected,
                           mask=(p.mask.shape, np.packbits(p.mask, axis=None).tobytes())))
    _preview(history, f'RF-Seg {angle}° | {description} | {len(rows)} proposals', rows)


@_snapshot
def rf_candidate(image, index, query, pixels, score, reason):
    import numpy as np
    history = active(image)
    if history.omitted:
        history.omitted += 1
        return
    note = f'{reason or "eligible for ranking"} | RF score={score:.3f}'
    row = Person(f'Q{query}', (0, 0, image.width, image.height), note=note,
                 mask=(pixels.shape, np.packbits(pixels, axis=None).tobytes()), rejected=bool(reason))
    if index < len(history.people):
        row = replace(row, bounds=history.people[index].bounds, points=history.people[index].points)
    _preview(history, f'P{index} | RF candidate Q{query} | {reason or "eligible"}', [row])


@_snapshot
def rf_skip(image, index, reason):
    history = active(image)
    if index < len(history.people):
        person = history.people[index]
        note = f'Negative Mask skipped | {reason}'
        _preview(history, f'{person.label} | {note}', [replace(person, note=note)])


@_snapshot
def mesh_note(image, index, box, message, *, skipped=False, mask=None, plane=None, gaps=()):
    import numpy as np
    history = active(image)
    if history.omitted:
        history.omitted += 1
        return
    label = f'P{index}' if index is not None else 'Frame'
    title = 'Contact Mesh skipped' if skipped else 'Contact Mesh anatomy'
    def pack(pixels):
        return (pixels.shape, np.packbits(pixels).tobytes()) if pixels is not None else None
    row = Person(label, tuple(box if box is not None else (0, 0, *image.size)), note=message,
                 mask=pack(mask), projection=pack(plane), limb_gaps=tuple(_xy(segment) for segment in gaps))
    _preview(history, f'{title} | {label} | {message}', [row])


@_snapshot
def rf_mesh_inputs(image, boxes, masks):
    import numpy as np
    history = active(image)
    if history.omitted:
        history.omitted += 1
        return
    rows = [Person(f'M{i}', tuple(box), note='RF mask supplied to SAM 3D Body',
                   mask=(plane.shape, np.packbits(plane).tobytes()))
            for i, (box, plane) in enumerate(zip(boxes, masks, strict=True))]
    _preview(history, 'SAM 3D Body | RF mask inputs', rows)


@_snapshot
def rf_trial(image, pair):
    rows = [Person(f'D{i}', tuple(box), note=f'RF detector score={score:.3f}')
            for i, (box, score) in enumerate(pair)]
    _preview(active(image), 'RF detector | weaker contact candidates', rows)


@_snapshot
def rf_result(image, row):
    if len(row) < 4:
        return
    records = row[3]
    if records and not any(r.get('rf_limb_check') or r.get('rf_detector_retry') or r.get('rf_pair_retry')
                           or r.get('rf_seg_angle') or r.get('rf_pose', {}).get('seg_rotation')
                           or r.get('rf_pose', {}).get('merged_signal') or _contact_details(r)
                           for r in records):
        return
    title = 'RF ownership decision' if records else 'RF ownership decision | no confirmed pair'
    pose(image, title, [r['bounds'] for r in records], row, records=records, reset=True)


@_snapshot
def mesh_review(image, boxes, poses, candidates, faces, camera, label=''):
    import numpy as np
    from .detection_body_mesh import pack
    history = active(image)
    if history.omitted:
        history.omitted += 1
        return
    rows = []
    for i, (box, pose, fit) in enumerate(zip(boxes, poses, candidates, strict=True)):
        wire = None if fit.plane is None or not fit.plane.any() else pack(fit.xy, faces, fit.plane, image.size)
        points, valid = pose
        links = ()
        if fit.joints is not None:
            ok = valid & np.isfinite(fit.joints).all(1) & (np.abs(fit.joints) < 8 * max(image.size)).all(1)
            links = tuple(zip(_xy(points[ok]), _xy(fit.joints[ok])))
        values = ' '.join(f'{k}={v:.2f}' for k, v in fit.metrics.items())
        score = 'rejected' if fit.score is None else f'score={fit.score:.3f}'
        rows.append(Person(f'M{i}', tuple(box), note=f'{fit.source} {score} {values}', mesh=wire, alignment=links))
    title = 'Body mesh | SAM 3D Body | ' + (label or candidates[0].source)
    _preview(history, title + (f' | {camera}' if camera else ''), rows)


@_snapshot
def rf_mesh(image, boxes, points, faces, shapes, backend, *, camera=''):
    from .detection_body_mesh import pack
    history = active(image)
    if history.omitted:
        history.omitted += 1
        return
    rows = []
    for i, (box, xy, plane) in enumerate(zip(boxes, points, shapes, strict=True)):
        wire = None if plane is None or not plane.any() else pack(xy, faces, plane, image.size)
        note = 'invalid projection' if wire is None else 'body projection before ownership checks'
        if camera:
            note += ' | ' + camera
        rows.append(Person(f'M{i}', tuple(box), note=note, mesh=wire))
    _preview(history, f'Body mesh | {backend}', rows)


@_snapshot
def rf_generated(image, index, box, report, pixels):
    import numpy as np
    history = active(image)
    if history.omitted:
        history.omitted += 1
        return
    mask = None if pixels is None else (pixels.shape, np.packbits(pixels).tobytes())
    note = report['result']
    if report.get('seam'):
        note += f" | edge agreement={report['seam']['alignment']:.0%}"
    if report.get('mesh_variant'):
        note += ' | fit=' + '/'.join(report['mesh_variant'])
    if report.get('scores'):
        note += f" | SAM={report['scores'][0]:.3f}"
    if 'removed_fraction' in report:
        note += f" | removed={report['removed_fraction']:.1%}"
    row = Person(f'P{index}', tuple(box), positive=_xy(report['own']), negative=_xy(report['rival']),
                 mask=mask, note=note, rejected=report['result'] != 'applied')
    _preview(history, f"P{index} | {report['source'].title()} candidate | {report['result']}", [row])
