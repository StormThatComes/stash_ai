"""Retained-evidence parameter domains shared by all proposal lanes."""
from dataclasses import dataclass, replace
import math

from .merge_report_policy import parameter
from .sharpness_gates import SPLIT_MODES, policy, supported_floors
from .solver_sharpness import MINIMUM


@dataclass(frozen=True)
class Domain:
    kind: type = float
    low: float = 0.
    high: float = 1.
    relax: int = -1
    zero_replacement: float | None = None

    def project(self, value):
        if self.kind is bool:
            if type(value) is not bool:
                raise ValueError('Boolean solver parameters require boolean values.')
            return value
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError('Solver parameters must be finite numbers.')
        if self.zero_replacement is not None and value < MINIMUM:
            value = self.zero_replacement
        value = min(self.high, max(self.low, value))
        from .threshold_boundaries import at_or_below, at_or_above
        rounded = at_or_below(value) if self.relax < 0 else at_or_above(value)
        return int(round(value)) if self.kind is int else min(self.high, max(self.low, rounded))


UNIT = ('recognition.match_threshold', 'recognition.ambiguity_margin',
        'recognition.cooccurrence_merge_threshold', 'clustering.cohesion_threshold',
        'clustering.view_match_threshold', 'clustering.view_cohesion_threshold',
        'clustering.view_ambiguity_margin', 'sapiensid.matching.face_floor',
        'sapiensid.matching.person_threshold', 'sapiensid.matching.ambiguity_margin')
SUPPORT = ('recognition.min_identity_support', 'recognition.min_merge_support',
           'clustering.same_scene_min_support', 'clustering.auxiliary_min_support',
           'clustering.view_min_support', 'clustering.view_attach_min_support', 'sapiensid.matching.min_support')
MIN_SUPPORT = 2
MAX_SUPPORT = 8


def registry(config, changes=None):
    result = {k: Domain() for k in UNIT}
    result.update({k: Domain(int, MIN_SUPPORT, MAX_SUPPORT) for k in SUPPORT})
    result['clustering.same_scene_match_bonus'] = Domain(high=.1, relax=1)
    result['clustering.anchor_view_matching'] = Domain(bool, relax=1)
    detection = config.data['detection']
    pose = detection['max_pose_deviation']
    result['clustering.max_anchor_pose_deviation'] = Domain(high=1. if pose is None else pose, relax=1)
    if (config.data['clustering']['max_anchor_pose_deviation'] is not None
            and config.data['clustering'].get('small_anchor_max_pose_deviation') is not None):
        result['clustering.small_anchor_max_pose_deviation'] = Domain(relax=1)
    for role in ('anchor', 'auxiliary'):
        role_settings = policy(config.data['clustering'], role+'_', 'min_'+role+'_sharpness')
        for key, _, _ in supported_floors(role_settings):
            result['clustering.'+role+'_'+key] = Domain(high=100.)
        if config.data['clustering'].get(role+'_sharpness_mode') in SPLIT_MODES:
            for kind in ('focus','motion'):
                key = 'clustering.'+role+'_min_'+kind+'_sharpness'
                result[key] = Domain(high=100.)
        for suffix, source, high in (('face_pixels', 'min_face_pixels', 4096),
                                     ('sharpness', 'min_sharpness', 100000),
                                     ('visible_face_fraction', 'min_visible_face_fraction', 1.)):
            low = detection[source]
            if suffix == 'sharpness' and (detection.get('sharpness_mode') != config.data['clustering'].get(role+'_sharpness_mode') or detection.get('sharpness_mode') in SPLIT_MODES):
                low = 0
            if suffix == 'sharpness' and role_settings['sharpness_mode'] == 'detail':
                continue
            result[f'clustering.min_{role}_{suffix}'] = Domain(low=low, high=high)
    if not config.data['sapiensid']['enabled']:
        result = {k: v for k, v in result.items() if not k.startswith('sapiensid.')}
    from .body_parameters import EDGE_WIDTH, active
    settings_discount=config.data['sapiensid']['identities'].get('turn_similarity_discount',.06)
    from .parameter_domains import EDGE_WIDTH as WIDTH_DOMAIN
    special={
        EDGE_WIDTH: Domain(low=.000001, high=WIDTH_DOMAIN.high, relax=1),
        'sapiensid.identities.scene_match_bonus':Domain(high=.1,relax=1),
        'sapiensid.identities.turn_similarity_discount':Domain(high=max(.1,settings_discount),relax=1),
        'sapiensid.identities.min_support': Domain(int, MIN_SUPPORT, MAX_SUPPORT),
        'sapiensid.identities.attach_min_support': Domain(int, MIN_SUPPORT, MAX_SUPPORT),
        'sapiensid.identities.min_appearance_distance':Domain(int,0,64),
        'sapiensid.identities.anchor_min_keypoints':Domain(int,1,17),
        'sapiensid.identities.anchor_min_sharpness':Domain(high=1000000),
        'sapiensid.identities.anchor_min_person_pixels':Domain(int,1,8192),
        'sapiensid.global_matching.min_support': Domain(
            int, MIN_SUPPORT, min(MAX_SUPPORT, config.data['sapiensid']['global_matching']['max_references'])),
    }
    for key in active(config):
        result[key] = Domain(high=100.) if key.endswith(('focus_sharpness','motion_sharpness','directional_sharpness','regional_sharpness')) else special.get(key,Domain())
    if (changes or {}).get('sapiensid.global_matching.enabled') and config.data['sapiensid']['enabled']:
        from .body_parameters import GLOBAL
        result.update((key,special.get(key,Domain())) for key in GLOBAL)
    key = 'sapiensid.global_matching.min_support'
    if key in result and result[key].high < MIN_SUPPORT:
        raise ValueError('Solver requires matching.body.global.max_references >= 2 '
                         'when global body matching is enabled (minimum support is 2).')
    floors = dict(getattr(config, 'solver_sharpness_floors', ()))
    for key, domain in result.items():
        if key.endswith('sharpness'):
            low = max(domain.low, MINIMUM)
            result[key] = replace(domain, low=low, zero_replacement=max(low, floors.get(key, low)))
    return result


def support_baseline_changes(config):
    """Bring active support counts from older YAMLs into the solver's search space."""
    return {key: domain.project(parameter(config.data, key)) for key, domain in registry(config).items()
            if key.endswith('_support') and not domain.low <= parameter(config.data, key) <= domain.high}


def normalize(config, changes):
    domains = registry(config, changes)
    # A mechanism proposal can enable a route absent from the bounded baseline.
    # Include its inherited support gate even when the proposal only flips a switch.
    if changes.get('sapiensid.global_matching.enabled') and config.data['sapiensid']['enabled']:
        key = 'sapiensid.global_matching.min_support'
        changes = {key: parameter(config.data, key), **changes}
    from .mechanism_scenarios import SWITCHES, INHERITED_SWITCHES, order_patch
    order = 'sapiensid.identities.body_first_matching'
    if order in changes and changes[order] != parameter(config.data, order):
        changes = dict(order_patch(config, changes[order]), **changes)
    from .scene_strategy_validation import STRATEGY_KEYS
    categories = {k:v for k,v in changes.items() if k in STRATEGY_KEYS[:4] and config.data['sapiensid']['enabled']}
    categories.update((k,v) for k,v in changes.items() if k in SWITCHES and
                      (not k.startswith('sapiensid.') or config.data['sapiensid']['enabled']))
    if any(type(v) is not bool and not (k in INHERITED_SWITCHES and v is None)
           for k,v in categories.items() if k in SWITCHES):
        raise ValueError('Mechanism switches require boolean values.')
    if any(type(v) is not bool for k,v in categories.items() if k.endswith(('tracklet_matching','body_first_matching'))) or any(
            v is not None and type(v) is not bool for k,v in categories.items() if k.endswith('endpoint_matching')) or any(
            v not in ('fixed','evidence') for k,v in categories.items() if k.endswith('scene_bonus_mode')):
        raise ValueError('Invalid scene strategy.')
    if set(changes)-domains.keys()-categories.keys():
        raise ValueError('Solver proposals may only change registered retained-evidence parameters.')
    patch = {}
    for key, value in changes.items():
        if key in categories:
            continue
        current = parameter(config.data, key)
        repair_zero = key.endswith('sharpness') and type(value) in (float, int) and value < MINIMUM
        if key.endswith('_support') or value != current or repair_zero:
            value = domains[key].project(value)
        patch[key] = value
    patch.update(categories)
    def value(key):
        return patch.get(key, parameter(config.data, key))
    def ordered(lower, upper):
        a, b = value(lower), value(upper)
        if a is not None and b is not None and a > b:
            if lower in patch and upper not in patch:
                patch[upper] = a
            else:
                patch[lower] = b
    ordered('clustering.cohesion_threshold', 'recognition.match_threshold')
    grouping = config.data['clustering']
    for suffix in ('face_pixels', 'sharpness', 'visible_face_fraction'):
        if suffix == 'sharpness' and (grouping.get('anchor_sharpness_mode') == 'detail' or
                                      grouping.get('anchor_sharpness_mode') != grouping.get('auxiliary_sharpness_mode')):
            continue
        ordered('clustering.min_auxiliary_'+suffix, 'clustering.min_anchor_'+suffix)
    key = 'clustering.anchor_view_matching'
    if key in patch:
        from .pose_policy import restricted
        grouping = dict(config.data['clustering'], **{k.split('.')[1]: v for k, v in patch.items() if k.startswith('clustering.')})
        if patch[key] and not restricted(grouping):
            patch[key] = False
        elif not patch[key] and any(grouping[k] for k in (
                'anchor_outlier_quarantine', 'strict_appearance_matching', 'context_view_enrichment')):
            patch[key] = True
    from .merge_report_policy import pins_inherited_value
    return {k: v for k, v in patch.items()
            if v != parameter(config.data, k) or pins_inherited_value(config.data,k,v,patch)}


def dimensions(config, options, active, sequence, width=8):
    domains = registry(config)
    keys = sorted((k for k in options if k in domains and parameter(config.data, k) is not None),
                  key=lambda k: (-active.get(k, 0), not k.startswith('sapiensid.'), k))
    if len(keys) <= width:
        return keys
    fixed = width//2
    head, tail = keys[:fixed], keys[fixed:]
    offset = ((sequence//5)*(width-fixed)) % len(tail)
    return head+(tail[offset:]+tail[:offset])[:width-fixed]
