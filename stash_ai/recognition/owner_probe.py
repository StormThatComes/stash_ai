"""Run-local counterfactual body rankings. Never publish alternate vectors."""
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
import numpy as np

from .body_numeric import domain, domain_adjusted_score, pixel
from .body_plan_timing import timed

_active = ContextVar('owner_probes', default=None)


@contextmanager
def scope(config):
    body = config.data.get('sapiensid', {})
    if body.get('collection', {}).get('foreground_probe') != 'audit':
        yield
        return
    limit = min(64 << 20, body['execution']['reference_bytes']//8)
    token = _active.set((limit//17408, {}))
    try:
        yield
    finally:
        _active.get()[1].clear()
        _active.reset(token)


def remember(oid, original, alternate):
    state = _active.get()
    if state is None or len(state[1]) >= state[0]:
        return
    state[1][oid] = sha256(original.astype('<f4', copy=False)).digest(), alternate.astype('<f4').tobytes()


def supply(row):
    state = _active.get()
    if state and (value := state[1].get(row['id'])) and sha256(row['embedding']).digest() == value[0]:
        row['_owner_probe'] = value[1]


def challenge(row, alternate, frozen):
    """Vote on the same frozen appearance modes, excluding this cue and duplicate crops."""
    domains = [domain(row), 'full' if domain(row)=='masked' else 'masked']
    vectors = [row['_vector'], np.frombuffer(alternate, '<f4')]
    penalty = frozen.settings.get('mixed_mask_score_penalty', 0.)
    ranks = [{}, {}]
    # Strict and expanded modes can share the same physical witness.
    # Retain contributions only for each side's current leader, then subtract
    # that pixel from every one of its modes without repeating a dot product.
    leaders = [None, None]
    query_pixel = pixel(row)
    mixed_groups = conflict_groups = 0
    for owner, modes in frozen.modes.items():
        tables = [[], []]
        for mode in modes:
            by_crop = {}
            for ref in mode:
                digest = pixel(ref) or ref['id']
                if ref['cue'] == row['cue'] or digest == query_pixel:
                    continue
                by_crop.setdefault(digest, []).append(ref)
            if not by_crop:
                continue
            from .paired_consumers import reserve
            # One physical vote. Prefer the matching foreground domain.
            # Conflicting duplicates within that domain use the lower score,
            # including any unknown-domain duplicates. Charge every dot product.
            conflicts = {}
            work = 2 * len(by_crop)
            for digest, copies in by_crop.items():
                if len(copies) < 2:
                    continue
                kinds = {domain(ref) for ref in copies}
                mixed_groups += int({'full','masked'} <= kinds)
                selected = []
                for target in domains:
                    group = [ref for ref in copies if domain(ref) == target]
                    if not group or kinds - {'full','masked'}:
                        group = copies
                    selected.append(group)
                    work += len(group)-1
                conflict_groups += int(any(len(group)>1 for group in selected))
                conflicts[digest] = selected
            if not reserve(work):
                return dict(status='comparison_budget')
            for i, vector in enumerate(vectors):
                values = {}
                for digest, copies in by_crop.items():
                    if digest not in conflicts:
                        ref = copies[0]
                        score = domain_adjusted_score(float(vector @ ref['_vector']), domains[i], domain(ref), penalty)
                        values[digest] = score, ref['id']
                    else:
                        values[digest] = min((domain_adjusted_score(float(vector @ ref['_vector']),
                            domains[i],domain(ref),penalty),ref['id']) for ref in conflicts[digest][i])
                total = sum(v[0] for v in values.values())
                mean = total / len(values)
                tables[i].append((total, values))
                if owner not in ranks[i] or mean > ranks[i][owner]:
                    ranks[i][owner] = mean
        for i, table in enumerate(tables):
            if table and (leaders[i] is None or (-ranks[i][owner],owner) < leaders[i][:2]):
                leaders[i] = -ranks[i][owner], owner, table
    result = dict(penalty=penalty)
    if mixed_groups or conflict_groups:
        result.update(mixed_groups=mixed_groups,conflict_groups=conflict_groups)
    for i, (name, votes) in enumerate(zip(domains, ranks)):
        if not votes:
            return dict(status='no_references')
        order = sorted(votes, key=lambda k: (-votes[k], k))
        winner = order[0]
        rival = order[1] if len(order)>1 else None
        result[name] = dict(owner=winner, rival=rival, score=votes[winner],
                            margin=votes[winner]-votes[rival] if rival is not None else None)
        table = leaders[i][2]
        _, strongest = max(table, key=lambda item:item[0]/len(item[1]))
        key = max(strongest, key=lambda k:strongest[k][0])
        witness, count = strongest[key][1], len(strongest)
        reduced = max(((total - values.get(key,(0.,))[0]) / (len(values)-int(key in values))
                       for total, values in table if len(values)>int(key in values)), default=None)
        # Preserve the original ordering, all other modes and every competitor.
        after = dict(votes)
        if reduced is None:
            del after[winner]
        else:
            after[winner] = reduced
        new = min(after, key=lambda k: (-after[k], k), default=None)
        result[name]['without_anchor'] = dict(witness=witness, support=count, owner=new,
                                               score=after.get(new), changed=new != winner)
    result['status'] = 'same' if result['full']['owner']==result['masked']['owner'] else 'changed'
    return result


def _prepared_row(ref):
    return dict(id=ref['id'], cue=ref['cue'], _vector=ref['_vector'],
                embedding_foreground=domain(ref), pixel_digest=pixel(ref))


def _prepared_bank(frozen):
    """Decode immutable domain and pixel metadata once per scene, sharing vectors."""
    from types import SimpleNamespace
    return SimpleNamespace(settings=frozen.settings, modes={
        owner: [[_prepared_row(ref) for ref in mode] for mode in modes]
        for owner, modes in frozen.modes.items()})


@timed('body_owner_audit')
def review(rows, decisions, frozen, *, seeds=None, config=None):
    unavailable = 'no_references'
    if frozen is None and seeds and any('_owner_probe' in row for row in rows):
        # A face-only scene may have evidence but no production bank queries.
        # Build diagnostic modes *after* identity decisions, with a separate budget.
        from .body_identity import Scores
        from .body_seed_modes import FrozenSeeds
        from .resource_errors import ResourceLimit
        try:
            frozen = FrozenSeeds(seeds, Scores(config), config.data['sapiensid']['identities'])
        except ResourceLimit:
            unavailable = 'comparison_budget'

    original_bank = frozen
    reusable = {}
    if frozen and sum('_owner_probe' in row for row in rows) > 1:
        frozen = _prepared_bank(frozen)
    for row in rows:
        value = row.get('_owner_probe')
        if value is not None:
            decisions[row['id']]['owner_probe'] = (challenge(_prepared_row(row), value, frozen) if frozen
                and domain(row) in ('full','masked') else dict(status=unavailable))
            if (decisions[row['id']]['owner_probe']['status']!='comparison_budget'
                    and original_bank is not None and value is row.get('_paired_input')
                    and decisions[row['id']].get('reason')=='frozen_face_body_bank'):
                reusable[row['id']] = (row, value, row['_vector'], decisions[row['id']]['owner_probe'])
        elif config and config.data['sapiensid']['collection'].get('foreground_probe') == 'audit':
            from .body_identity import quality
            probe = quality(row).get('foreground_probe') or {}
            if probe.get('mode') == 'audit':
                reason = 'vector_unavailable' if probe.get('extra_calls') else 'input_unavailable'
                decisions[row['id']]['owner_probe'] = dict(status=reason)

    from .paired_body_banks import disputed
    disputed(rows, decisions, original_bank)
    for row in rows:
        row.pop('_owner_probe', None)
    if original_bank is not None:
        return original_bank, original_bank.settings.get('mixed_mask_score_penalty',0.), reusable


def export(proof):
    from .fragmentation_records import code, numbers, person, obs
    result = dict(status=code(proof.get('status')), **numbers(proof, ('penalty','mixed_groups','conflict_groups')))
    for k in ('full','masked'):
        if isinstance(v := proof.get(k), dict):
            result[k] = dict(owner=person(v.get('owner')), rival=person(v.get('rival')),
                             **numbers(v, ('score','margin')))
            if isinstance(test := v.get('without_anchor'), dict):
                result[k]['without_anchor'] = dict(witness=obs(test.get('witness')), owner=person(test.get('owner')),
                                                   **numbers(test, ('support', 'score', 'changed')))
    return result
