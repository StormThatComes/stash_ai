"""A single bounded counterfactual on a frozen VTT scene."""
from collections import defaultdict

from .body_numeric import domain
from .owner_probe import challenge, _prepared_bank, _prepared_row

REASON = 'influential_single_body_anchor'


def _both(vote):
    if vote.get('status') == 'same':
        return vote['full'], vote['masked']
    return ()


def quarantine(rows, decisions, frozen, previous):
    """Require independent reversals and agreement on a confirmed alternative.

    Only reproducible paired inputs qualify. No face assignment changes here.
    """
    from .body_identity import independent
    if not frozen or len(frozen.modes) < 2 or any(p.get('reason') == REASON for p in previous.values()):
        return {}
    paired = [r for r in rows if r.get('_paired_input') and domain(r) in ('full','masked')]
    if len(paired) < 3:
        return {}
    anchors = defaultdict(list)
    for row in rows:
        d = decisions[row['id']]
        if d.get('role') == 'anchor' and d['status'] == 'accepted':
            anchors[d['person']].append(row)
    singles = {p: refs[0] for p,refs in anchors.items() if len(refs)==1 and
               refs[0].get('_paired_input') and p in frozen.modes}
    if not singles:
        return {}
    bank = _prepared_bank(frozen)
    floor = max(bank.settings['match_threshold'], bank.settings['cohesion_threshold'])
    gap = max(.05, bank.settings['ambiguity_margin'])
    from .paired_consumers import compared
    def votes(row):
        compared(row)
        return _both(challenge(_prepared_row(row), row['_paired_input'], bank))

    suspect = {}
    for owner, row in singles.items():
        d = decisions[row['id']]
        if (d['reason'] != 'measured_face_association' or row.get('_contact_correction')
                or row.get('face_rejected') or domain(row) not in ('full','masked')):
            continue
        sides = votes(row)
        if not sides or any(v['score'] < floor or (v['margin'] is not None and v['margin'] <= gap)
                            for v in sides):
            continue
        other = sides[0]['owner']
        if other == owner or other not in frozen.seeds:
            continue
        refs = [r for r in frozen.seeds[other] if r['cue'] != row['cue'] and
                decisions[r['id']]['reason'] == 'measured_face_association' and
                decisions[r['id']].get('person') == other and decisions[r['id']]['role'] == 'anchor']
        if len(independent(refs, bank.settings)) >= max(2, bank.settings['attach_min_support']):
            suspect[owner] = other
    if not suspect:
        return {}
    flips = defaultdict(list)
    for r in paired:
        if r.get('face_person') or decisions[r['id']].get('role') == 'anchor':
            continue
        sides = votes(r)
        if not sides or (owner := sides[0]['owner']) not in suspect:
            continue
        witness = singles[owner]['id']
        if all(v['without_anchor']['witness'] == witness and
               v['without_anchor']['owner'] == suspect[owner] and
               v['without_anchor']['score'] >= floor for v in sides):
            flips[owner].append(r)
    result = {}
    for owner, group in flips.items():
        count = len(independent(group, bank.settings))
        if count >= 2:
            result[singles[owner]['id']] = dict(reason=REASON, reversals=count,
                                                rival=suspect[owner], original=owner)
    return result
