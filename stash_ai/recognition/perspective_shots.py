"""Scene-local shot boundaries from retained, low-frequency VTT pixels."""
import numpy as np


def measurements(previous, current):
    residual = current - previous
    difference = np.abs(residual).mean()
    structure = np.abs(residual - residual.mean(axis=0)).mean()
    colour = np.ptp(residual.mean(axis=0))
    return difference,structure,colour


def camera_shift(previous,current):
    """A textured 4x4 thumbnail can certify a one-cell pan in a single axis."""
    a,b = previous.reshape(4,4,3),current.reshape(4,4,3)
    if min(a.std(axis=(0,1)).mean(),b.std(axis=(0,1)).mean())<12:
        return None
    trials = []
    for dx,dy in ((0,0),(-1,0),(1,0),(0,-1),(0,1)):
        first = a[max(0,-dy):4-max(dy,0),max(0,-dx):4-max(dx,0)]
        second = b[max(0,dy):4-max(-dy,0),max(0,dx):4-max(-dx,0)]
        trials.append((float(np.abs(first-second).mean()),dx,dy))
    (best,dx,dy),(runner,_,_) = sorted(trials)[:2]
    if (dx or dy) and best<=6 and runner-best>=12:
        return dx,dy
    return None


def change(previous, current, adjacent):
    difference,structure,colour = measurements(previous,current)
    if structure > 16 or colour > 30:
        return 'continuous' if adjacent and camera_shift(previous,current) else 'cut'
    return 'continuous' if adjacent and difference <= 20 else 'uncertain'


def fine_discontinuity(previous, current):
    """Reject widespread structural inversion hidden by coarse RGB averages."""
    if not previous or not current:
        return False
    a, b = [np.frombuffer(bytes.fromhex(value), np.uint8) for value in (previous, current)]
    if a.size != 48*48 or a.shape != b.shape:
        return False
    residual = b.astype(np.int16)-a
    # Ignore global exposure changes and local subject motion.
    return np.count_nonzero(np.abs(residual-residual.mean()) > 80) > .65*a.size


def advance(image, cue, previous, *, evidence=False):
    from .body_perspectives import frame_signature
    signature = frame_signature(image)
    shot = 0 if cue == 0 else None
    fine = None
    verified = False
    if evidence:
        with image.resize((48,48)) as small, small.convert('L') as grey:
            fine = grey.tobytes().hex()
    if previous and previous[0] == cue-1:
        before = np.frombuffer(bytes.fromhex(previous[2]),dtype='uint8').astype(float).reshape(-1,3)
        current = np.frombuffer(bytes.fromhex(signature),dtype='uint8').astype(float).reshape(-1,3)
        kind = change(before,current,True)
        from .cue_origin import origin
        data = origin(image)
        broken = bool(data and data[2])
        if (not broken and kind=='continuous' and fine and len(previous)>3
                and fine_discontinuity(previous[3],fine)):
            # Allow coherent camera movement to retain its existing certificate.
            broken = camera_shift(before,current) is None
        if broken:
            return (cue,cue,signature,fine,False) if evidence else (cue,cue,signature)
        verified = kind=='continuous'
        if not verified and fine and len(previous)>3 and previous[3]:
            from .cue_gaps import camera_continuity
            verified = camera_continuity(previous[3],fine)
        shot = cue if kind=='cut' and not verified else previous[1]
    return (cue,shot,signature,fine,verified) if evidence else (cue,shot,signature)


def boundaries(by_cue, geometry):
    shot = 0
    shots, boundary = {}, {}
    previous = None
    for cue in sorted(by_cue):
        quality, _, raw = geometry[by_cue[cue][0]['id']]
        signature = raw.reshape(-1,3) if raw is not None else None
        kind = 'start'
        if previous is not None:
            before, earlier, prior = previous
            if earlier is None or signature is None:
                from .cue_continuity import adjacent
                kind = 'continuous' if cue==before+1 and adjacent(prior,quality) else 'uncertain'
            else:
                kind = change(earlier,signature,cue==before+1)
                if cue==before+1 and quality.get('transition_verified'):
                    kind = 'continuous'
            if kind == 'cut':
                shot += 1
        captured = geometry[by_cue[cue][0]['id']][0].get('view_shot')
        shots[cue], boundary[cue] = (('captured',captured) if captured is not None else ('retained',shot)), kind
        previous = cue, signature, quality
    return shots, boundary
