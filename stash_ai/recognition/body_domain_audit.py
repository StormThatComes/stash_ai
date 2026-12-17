"""Explain one scored body minimum, without changing any admission or nomination."""
import numpy as np

from .body_numeric import domain, domain_adjusted_score, pixel


def explain(left, right, score, penalty):
    a, b = domain(left), domain(right)
    deduction = -domain_adjusted_score(0., a, b, penalty)
    return dict(left=left['id'], right=right['id'], left_input=a, right_input=b,
                adjusted=score, raw=score+deduction, deduction=deduction)


def _view(row, target):
    value = domain(row)
    if value == target:
        return row['_vector']
    if value in ('full', 'masked') and row.get('_owner_probe') is not None:
        return np.frombuffer(row['_owner_probe'], dtype='<f4')


def uniform(query, bank, target):
    """Use one fixed input for the whole bank. Never cherry-pick or drop a missing veto."""
    vector = _view(query, target)
    if vector is None:
        return dict(status='query_unavailable')
    total, low, seen = 0., float('inf'), set()
    for ref in bank:
        other = _view(ref, target)
        if other is None:
            return dict(status='bank_incomplete')
        score = float(np.dot(vector, other))
        low = min(low, score)
        crop = pixel(ref) or ref['id']
        if crop not in seen:
            total += score
            seen.add(crop)
    return dict(status='measured', mean=total/len(seen), minimum=low, support=len(seen))


def local(proof, query, bank, penalty):
    if not proof:
        return
    ref = next(r for r in bank if r['id']==proof['weakest_id'])
    proof['input_pair'] = explain(query, ref, proof['weakest_score'], penalty)
    # Alternate vectors only live in an audit run. A scan without them leaves the
    # production minimum intact and never estimates the missing domain.
    if query.get('_owner_probe') is not None and proof['input_pair']['deduction'] > 0:
        proof['uniform'] = {name:uniform(query, bank, name) for name in ('full','masked')}


def global_minimum(evidence, left, right, minimum, remaining):
    """Locate a tied extreme in its original block. Bound extra work in detailed reports."""
    from .inspection_runtime import check_cancelled
    for a in left:
        check_cancelled()
        if remaining[0] <= 0:
            return dict(status='budget')
        vector = evidence.feature(a)
        for b in right:
            if remaining[0] <= 0:
                return dict(status='budget')
            remaining[0] -= 1
            raw = float(np.dot(vector,evidence.feature(b)))
            value = domain_adjusted_score(raw,domain(a),domain(b),evidence.mask_penalty)
            if value == minimum:
                return dict(status='measured', **explain(a,b,value,evidence.mask_penalty))
    return dict(status='not_reproduced')


def export(pair, *, reverse=False):
    from .fragmentation_records import obs, numbers, code
    result = dict(status=code(pair.get('status','measured')),
                  **numbers(pair, ('raw','adjusted','deduction')))
    for target, source in zip(('left','right'), ('right','left') if reverse else ('left','right')):
        if pair.get(source):
            result[target] = obs(pair[source])
            value = pair.get(source+'_input')
            result[target+'_input'] = value if value in ('full','masked') else 'unknown'
    return result
