"""Positive solver boundaries measured on compatible retained goal samples."""
from dataclasses import replace
from itertools import islice
import json

from .database import encoded
from .merge_report_policy import parameter
from .sharpness_gates import directional_score, estimated, gate_quality, valid
from .threshold_boundaries import RESOLUTION, at_or_below

MINIMUM = 1 / RESOLUTION


def with_measured_floors(config, db, goals, scans):
    from .body_reports import observation_contract
    from .person_signal import available, contract
    from .merge_solver_domains import registry

    domains = {key: domain for key, domain in registry(config).items()
               if key.endswith('sharpness') and parameter(config.data, key) is not None}
    if not domains:
        return config

    selected = {row['id'] for row in scans}
    ids = (row['id'] for group in goals['groups'] for member in group['members']
           for row in member['observations'] if row['scan'] in selected)
    if goals.get('performer_splits'):
        from itertools import chain
        from .performer_splits import addresses
        ids = chain(ids, addresses(goals))
    measurements = {}
    parameters = {'body': [], 'face': []}
    for key in domains:
        field = next((name for name in ('focus_sharpness', 'motion_sharpness', 'directional_sharpness') if key.endswith(name)), 'sharpness')
        kind = 'body' if key.startswith('sapiensid.') else 'face'
        mode = None
        if kind == 'face':
            role = 'auxiliary' if 'auxiliary' in key else 'anchor'
            mode = config.data['clustering'].get(role+'_sharpness_mode')
        else:
            mode = config.data['sapiensid']['identities'].get('anchor_sharpness_mode')
        if field == 'sharpness' and mode == 'detail':
            field = 'detail_sharpness'
        parameters[kind].append((key, field, mode))

    def record(kind, rows):
        for raw, in rows:
            try:
                payload = json.loads(raw)
            except (TypeError, ValueError):
                continue
            if not isinstance(payload, dict):
                continue
            quality = payload.get('quality') if kind == 'body' else payload
            if not isinstance(quality, dict):
                continue
            for key, field, mode in parameters[kind]:
                selected = gate_quality(quality, mode)
                if field in ('focus_sharpness', 'motion_sharpness') and not estimated(selected):
                    continue
                value = directional_score(quality) if field == 'directional_sharpness' else selected.get(field)
                if valid(value) and value >= MINIMUM:
                    measurements[key] = min(measurements.get(key, value), value)

    body = observation_contract(db, config)
    hybrid = config.data['sapiensid']['enabled'] and available(db)
    hybrid_contract = contract(config) if hybrid else None
    selected_ids = ' IN (SELECT value FROM json_each(?))'
    while batch := list(islice(ids, 512)):
        keys = encoded(batch)
        record('face', db.execute('SELECT quality FROM observations WHERE rejected IS NULL AND id' + selected_ids, (keys,)))
        if body:
            record('body', db.execute('SELECT quality FROM body_observations WHERE rejected IS NULL AND contract=? AND id'
                                      + selected_ids, (body, keys)))
        if hybrid:
            record('body', db.execute("SELECT metadata FROM person_evidence WHERE status='ready' AND contract=? AND observation"
                                      + selected_ids, (hybrid_contract, keys)))

    bounds = {}
    for key, domain in domains.items():
        current = parameter(config.data, key)
        measured = measurements.get(key, current or MINIMUM)
        low = min(measured, current) if current > 0 else measured
        bounds[key] = max(domain.low, at_or_below(min(domain.high, low)))
    query, anchor = 'clustering.min_auxiliary_sharpness', 'clustering.min_anchor_sharpness'
    if (config.data['clustering'].get('anchor_sharpness_mode') == config.data['clustering'].get('auxiliary_sharpness_mode')
            and query in bounds and anchor in bounds and parameter(config.data, query) < MINIMUM):
        bounds[query] = max(domains[query].low, min(bounds[query], bounds[anchor]))
    return replace(config, solver_sharpness_floors=tuple(bounds.items()))
