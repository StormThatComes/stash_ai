"""Contain weak singleton births after local confirmation has finished."""
from collections import Counter

from .body_identity import quality
from .contact_face_evidence import retained
from .foreground_identity import change


def defer(scene):
    counts = Counter(d['person'] for d in scene.decisions.values() if d.get('person'))
    if scene.settings['min_support'] < 2:
        return
    for cue, rows in scene.by_cue.items():
        for row in rows:
            d = scene.decisions[row['id']]
            owner = d.get('person')
            if (not owner or owner in scene.protected or counts[owner] != 1
                    or d.get('status') != 'provisional' or not scene.unclaimed(row)
                    or d.get('reason') not in ('body_scene_core', 'contact_birth_pending')
                    or not scene.mask(row) or row.get('face_anchor')):
                continue
            q = quality(row)
            link = retained(row, q)
            signals = (q.get('contact_review') or {}).get('signals', ())
            cropped = ('incomplete_close_view' in signals and q.get('border_edges')
                       and link.get('reason') == 'mask_upper_body_gap')
            blocked = (d.get('track_blocker') or {}).get('reason') == 'unresolved_partner'
            # The face was unavailable or observed just once across a gap.
            # Do not let an anonymous singleton compete with a supported turn.
            disrupted = (blocked and (q.get('box_overlap') or 0.) > 0
                         and (q.get('source_gap') or (row.get('face_rejected') and d['role'] == 'anchor'))
                         and any(scene.decisions[peer['id']].get('status') == 'accepted'
                                 and counts[scene.decisions[peer['id']]['person']] > 1 for peer in rows))
            if cropped or disrupted:
                change(d, None, 'unresolved_mask_singleton', status='withheld',
                       mask_pending=dict(upper_body_gap=bool(cropped), disputed_partner=bool(disrupted),
                                         source_gap=bool(q.get('source_gap'))))
