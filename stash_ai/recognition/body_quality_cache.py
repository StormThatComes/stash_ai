"""Independently version the expensive body measurements and the masked signature."""
from . import inference_cache as cache
from .profiling import pipeline_timing


INPUT = 1
BLUR = 14
EDGES = 1
SIGNATURE = 1
PORTRAIT = 1


def aggregate(resize, masked):
    # Keep warm v14 entries readable. A future revision invalidates the combined
    # row but can still reuse the unaffected portions of newer measurements.
    kind = 'masked-' if masked else ''
    key = f'body-pixels-v14-{kind}directional-loss'
    revisions = (INPUT, BLUR, EDGES, PORTRAIT)
    if revisions != (1, 14, 1, 1):
        key = [key, revisions]
    return [key, resize.contract()] if masked or resize.contract() else key


def parts(image, mask, encoder_mask, resize, blur, edges):
    """Reuse either result on a combined miss, sharing one exact crop fingerprint."""
    if cache.current() is None:
        return blur(), edges()
    identity = cache.fingerprint((image, mask, encoder_mask))
    def once(stage, version, calculate):
        contract = [INPUT, resize.contract(), version]
        return cache.many('body_quality_' + stage, contract, [identity],
                          lambda values: [calculate() for _ in values], key=lambda value: value)[0]
    return once('blur', BLUR, blur), once('edges', EDGES, edges) if mask is not None else edges()


def portrait(gray, mask, score):
    # Portrait sharpness always sees the unmodified source, even on an encoder switch.
    def compute(values):
        with pipeline_timing('body_quality_portrait'):
            return [score(a,b) for a,b in values]
    return cache.many('body_quality_portrait', PORTRAIT, [(gray,mask)], compute)[0]


def outline(gray, real, silhouette, compute):
    # The edge width on the outer contour depends on real RGB, original silhouette
    # and padding, but never on the eroded interior of an encoder mask.
    return cache.many('body_quality_outline', [INPUT, EDGES], [(gray,real,silhouette)],
                      lambda values: [compute() for _ in values])[0]


def signature(image, bounds, packed, source_digest, pixels):
    from .person_geometry import encoder_crop
    def compute(values):
        outputs = []
        with pipeline_timing('body_quality_signature'):
            for _, mask in values:
                with encoder_crop(image, bounds, mask) as crop:
                    outputs.append(pixels(crop, (0, 0, *crop.size), measure=False)[1:])
        return outputs
    # The source digest includes RGB size and samples, independent of the box
    # location. Include the encoder's exact bitmap even if sharpness is unmasked.
    return cache.many('body_quality_signature', SIGNATURE, [(source_digest, packed)], compute)[0]
