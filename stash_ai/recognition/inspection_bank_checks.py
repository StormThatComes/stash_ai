"""Show the thresholds used by a recorded frozen face/body bank comparison."""
import math


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _value(value):
    return format(value, '.8g') if _number(value) else 'not recorded'


def _attempt(proof, prefix=''):
    if proof.get('reason') not in ('ambiguous_or_insufficient_face_body_bank', 'frozen_face_body_bank'):
        return []
    score, runner = proof.get('score'), proof.get('runner')
    lead = score - runner if _number(score) and _number(runner) else None
    checks = []
    for label, parameter, measured, required in (
        ('Body similarity', 'match_threshold', score, proof.get('threshold')),
        ('Weakest reference', 'cohesion_threshold', proof.get('minimum'), proof.get('cohesion_threshold')),
        ('Independent references', 'attach_min_support', proof.get('independent_support'), proof.get('required_support')),
        ('Lead over rival', 'ambiguity_margin', lead, proof.get('required_margin')),
    ):
        value = f'{_value(measured)} / required {_value(required)}'
        if parameter == 'ambiguity_margin' and runner == -1 and proof.get('rival') is None:
            status = 'n/a'
            value = f'No competing identity / required {_value(required)}'
        elif _number(measured) and _number(required):
            status = 'pass' if measured >= required else 'fail'
            value += f' (Δ {measured - required:+.4g})'
        else:
            status = 'unknown'
        checks.append(dict(label=prefix + label, status=status, value=value, note=parameter))
    return checks


def bank_checks(proof):
    rows = _attempt(proof)
    for index, previous in enumerate(proof.get('previous_attempts', ()), 1):
        rows.extend(_attempt(previous, f'Previous attempt {index} · '))
    for item in [*proof.get('previous_attempts', ()), proof]:
        if item.get('local_anchor_reason'):
            rows.append(dict(label='Local anchor gate', status='fail',
                value=item['local_anchor_reason'], note='Rebuild outcome · '+str(item.get('reason') or 'unknown')))
    return rows
