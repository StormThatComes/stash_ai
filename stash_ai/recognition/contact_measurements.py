"""Cue-local review evidence. No admission, matching or KIM fallback here."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter
import hashlib

from .face_pose_points import pose_points


_audit = ContextVar('contact_audit', default=None)


@contextmanager
def capture():
    rows = []
    token = _audit.set(rows)
    try:
        yield rows
    finally:
        _audit.reset(token)


@contextmanager
def timed_trial(owners, angle):
    rows = _audit.get()
    if rows is None:
        yield
        return
    start = perf_counter()
    try:
        yield
    finally:
        rows.append(dict(owners=list(owners), angle=angle, seconds=perf_counter()-start))


def silhouette_signals(person, mask):
    """Optional offline risk audit reusing final crop-local foreground, without inference."""
    import numpy as np
    from .rf_limb_width import profile
    from .rf_contact_signals import leg_profile
    from .rf_pose_risk import unsupported
    points = np.asarray(person['keypoints'], dtype=float)
    valid = (points >= 0).all(axis=1)
    xy = points - np.asarray(person['bounds'][:2])
    legs = leg_profile(mask, xy, valid)
    fraction = unsupported(mask, xy, valid)
    signals = []
    if legs and legs['flagged']:
        signals.append('extra_leg_bands')
    if profile(mask, xy, valid):
        signals.append('wide_limb')
    if fraction is not None and fraction >= .15:
        signals.append('unsupported_area')
    return signals


def describe(person, people, masks, quality, settings, linked):
    from .kim_policy import CAPS
    from .mask_usage import uses
    refinement = person.get('pose_refinement', {})
    trace = refinement.get('rf_pose', {})
    own = masks.get(id(person))
    x, y, u, v = person['bounds']
    peers = Counter()
    for other in people:
        if other is person:
            continue
        peers['total'] += 1
        mask = masks.get(id(other))
        peers['masks'] += int(mask is not None)
        reliable = pose_points(other)
        core = {i:p for i,p in reliable.items() if i in (5,6,11,12)}
        if not (core.keys() & {5,6} and core.keys() & {11,12}):
            continue
        peers['torsos'] += 1
        peers['complete'] += int(mask is not None)
        if own is not None:
            hits = sum(int(own[0][int(b)-y, int(a)-x]) for a,b in core.values() if x<=a<u and y<=b<v)
            peers['max_peer_core_hits'] = max(peers['max_peer_core_hits'],hits)
    signals = set(trace.get('contact_signals') or ())
    if settings.get('foreground_probe') == 'audit' and own is not None:
        signals.update(silhouette_signals(person, own[0]))
    if trace.get('merged_signal'):
        signals.add(trace['merged_signal'])
    if (trace.get('contact_unsupported') or 0) >= .15:
        signals.add('unsupported_area')
    if peers['max_peer_core_hits'] >= 2:
        signals.add('foreign_torso')
    corroboration = signals & {'foreign_torso','extra_head','multiple_face_regions','converging_tracks'}
    weak = signals - corroboration
    risk = ('corroborated' if (corroboration and weak) or len(corroboration)>1 else
            'review' if signals else 'unknown' if not peers['complete'] or own is None else 'no_signal')
    record = quality.get('kim_blur') or {}
    return dict(peers={k:peers[k] for k in ('total','masks','torsos','complete','max_peer_core_hits')},
        partner_data='complete' if peers['total'] and peers['complete']==peers['total'] else
                     'partial' if peers['total'] else 'no_partner_data',
        separation='validated_mask' if refinement.get('mask_valid') and refinement.get('separated') else
                   'reported' if refinement.get('separated') else 'unconfirmed',
        priority='first' if ('extra_leg_bands' in signals or len(signals)>=2) else
                 'review' if signals else 'normal',
        risk=risk, signals=sorted(signals), linked_face=bool(linked),
        review_before_promotion=bool(corroboration or weak), role_changed=False,
        needs_independent_shot_or_face=risk=='corroborated',
        overlap=quality.get('overlap_basis'), uses_mask_for_overlap=bool(own is not None and uses(person,'overlap')),
        encoder=quality.get('embedding_foreground'), kim_region=record.get('region'),
        kim_status=record.get('status') or ('unavailable' if settings.get('measure_kim_blur') else 'disabled'),
        kim_limits={key:settings.get(key) for key in CAPS},
        stages=dict(raw_query=trace.get('query'), selected_query=refinement.get('mask_instance'),
                    validated=bool(refinement.get('mask_valid')), final_mask=own is not None,
                    stopped_at=(quality.get('rf_quality') or {}).get('stage', refinement.get('reason'))))


def roles(person):
    from .face_pose_points import point_conflicts
    from .person_geometry import body_points
    from .pose_anchor_rules import POINTS
    if len(person.get('keypoints', ())) != 17 or len(person.get('bounds', ())) != 4:
        return []
    encoder = body_points(person, anatomical=True)
    strict = pose_points(person)
    conflicts = point_conflicts(person)
    record = person.get('pose_refinement', {})
    temporal = dict(record.get('temporal_prompts', ()))
    face = record.get('face_prompt') or (None,)
    visibility = person.get('keypoint_visibility')
    return [dict(joint=name, source='temporal_prompt' if i in temporal else
                 'face_prompt' if i==face[0] else 'pose' if min(person['keypoints'][i])>=0 else 'missing',
                 state=conflicts.get(i), visibility=visibility[i] if visibility is not None and i<len(visibility) else None,
                 encoder=min(encoder[i])>=0, head_check=i<3 and i in strict)
            for i,name in enumerate(POINTS)]


def fingerprint(pair):
    """Call-local key. Model, image, workflow settings and original rivals stay fixed."""
    import numpy as np
    state = hashlib.sha256()
    state.update(repr((pair.angle,pair.roi)).encode())
    for p in pair.proposals:
        state.update(repr((p.query,float(p.score))).encode())
        for data in (p.mask,p.probability):
            if data is None:
                state.update(b'absent')
                continue
            state.update(repr((data.dtype.str,data.shape)).encode())
            state.update(np.ascontiguousarray(data))
    return state.digest()


def compare(inputs):
    """Pair aligned KIM measurements, accounting for both missing and disabled channels."""
    from .kim_policy import CAPS,score
    counts, regions, failures = Counter(), Counter(), Counter()
    for a,b in inputs:
        counts['pairs'] += 1
        regions[(a.get('kim_region'),b.get('kim_region'))] += 1
        counts['region_changes'] += int(a.get('kim_region') != b.get('kim_region'))
        for label,record in [('a',a),('b',b)]:
            counts[label+'_'+record.get('kim_status','unknown')] += 1
            for setting,channel in CAPS.items():
                limit = record['kim_limits'].get(setting)
                value = score(record.get('kim'),channel)
                if limit and value is not None and value > limit:
                    failures[label+'_'+channel] += 1
        first,second = (score(r.get('kim'),'blur') for r in (a,b))
        if first is None or second is None:
            counts['unavailable'] += 1
        else:
            counts['measured'] += 1
            if abs(first-second) > .10:
                counts['a_lower' if first<second else 'a_higher'] += 1
    return dict(counts=dict(counts), exceedances=dict(failures),
                regions=[dict(a=a,b=b,count=n) for (a,b),n in regions.items()])
