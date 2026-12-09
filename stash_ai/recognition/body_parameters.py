"""Retained body matching parameters shared by tuning and solver exploration."""
from .person_anchor import PIXEL_PARAMETER

LOCAL = tuple('sapiensid.identities.'+key for key in (
    'match_threshold','cohesion_threshold','scene_match_bonus','track_similarity_threshold','turn_similarity_discount','ambiguity_margin','min_support',
    'attach_min_support','min_appearance_distance','anchor_min_keypoints','anchor_min_sharpness','anchor_min_person_pixels'))
GLOBAL = tuple('sapiensid.global_matching.'+key for key in (
    'match_threshold','cohesion_threshold','ambiguity_margin','min_support'))
QUALITY=tuple('sapiensid.identities.'+key for key in ('anchor_min_keypoints','anchor_min_sharpness'))
SPLIT = tuple('sapiensid.identities.anchor_min_'+k+'_sharpness' for k in ('focus','motion'))
DIRECTIONAL = ('sapiensid.identities.anchor_min_directional_sharpness',)
EDGE_WIDTH = 'sapiensid.identities.anchor_max_edge_width_px'
PARAMETERS = frozenset(LOCAL+GLOBAL+SPLIT+DIRECTIONAL+(EDGE_WIDTH,))


def active(config):
    from .body_identity import enabled
    settings=config.data['sapiensid']
    # Null is an explicit opt-out, like the optional face admission gates.
    pixel=(PIXEL_PARAMETER,) if settings['enabled'] and settings['identities']['anchor_min_person_pixels'] is not None else ()
    if not settings['enabled']:return ()
    from .sharpness_gates import policy, supported_floors
    identity = policy(settings['identities'], 'anchor_', 'anchor_min_sharpness')
    extra = SPLIT if identity['sharpness_mode'] == 'split' else ()
    extra += tuple('sapiensid.identities.anchor_'+key for key, _, _ in supported_floors(identity))
    local = tuple(k for k in LOCAL if k != PIXEL_PARAMETER) if enabled(config) else QUALITY
    if identity['sharpness_mode'] in ('detail', 'edge_width'):
        local = tuple(k for k in local if not k.endswith('anchor_min_sharpness'))
        if identity['sharpness_mode'] == 'edge_width' and identity.get('max_edge_width_px'):
            extra += (EDGE_WIDTH,)
    global_keys = GLOBAL if enabled(config) and settings['global_matching']['enabled'] else ()
    return local+pixel+extra+global_keys
