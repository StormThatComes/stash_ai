"""Optional weak-perspective ANNY pose fit. Depth signs are ambiguous in one view."""
from importlib.metadata import version

import numpy as np

VERSION = '0.6.2'
CHAINS = ((5, 7, 9), (6, 8, 10), (11, 13, 15), (12, 14, 16))
JOINTS = ['head', 'eye.L', 'eye.R'] + [
    name + side for name in ('upperarm01', 'lowerarm01', 'wrist', 'upperleg01', 'lowerleg01', 'foot')
    for side in ('.L', '.R')]
COCO = [0, 1, 2, *range(5, 17)]


def usable(xy, valid):
    """Do not hallucinate a torso from an isolated distal chain."""
    return (valid.sum() >= 5 and valid[[5, 6, 11, 12]].sum() >= 3
            and np.isfinite(xy[valid]).all() and np.ptp(xy[valid], axis=0).max() >= 24)


def _torso(rest, xy, valid):
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    shoulders = xy[5:7][valid[5:7]].mean(axis=0)
    hips = xy[11:13][valid[11:13]].mean(axis=0)
    up = shoulders - hips
    height = np.linalg.norm(up)
    if height < 8:
        return None
    up = np.r_[up / height, 0.]
    across = np.array([-up[1], up[0], 0.])
    a, b = (5, 6) if valid[5:7].all() else (11, 12)
    if (xy[a]-xy[b]) @ across[:2] < 0:
        across *= -1
    initial = np.stack((across, np.cross(up, across), up), axis=1)
    # A small out-of-plane initial yaw avoids a stationary front-facing solution.
    seed = Rotation.from_matrix(initial) * Rotation.from_rotvec([0., 0., .3])
    indices = [k for k in (0, 5, 6, 11, 12) if valid[k]]
    measured = (xy[indices] - hips) / height

    def residual(x):
        rot = Rotation.from_rotvec(x[:3]).as_matrix()
        pred = rest[indices] @ rot[:2].T * x[3] + x[4:]
        return np.r_[(pred - measured).ravel(), .055*(x[3]-2.35), .03*(rot-initial).ravel()]

    fit = least_squares(residual, np.r_[seed.as_rotvec(), 2.35, 0., 0.],
                        loss='soft_l1', f_scale=.12, max_nfev=28)
    if not 1.25 < fit.x[3] < 5 or np.median(np.abs(fit.fun[:2*len(indices)])) > .18:
        return None
    return Rotation.from_rotvec(fit.x[:3]).as_matrix(), fit.x[3]*height, fit.x[4:]*height + hips


class Anny:
    """Load the packaged rest surface once. Keep only CPU geometry and skinning weights."""
    def __init__(self):
        try:
            import anny
        except ImportError as exc:
            raise RuntimeError(f'Install anny=={VERSION} for rf_contact_mesh_anny.') from exc
        if version('anny') != VERSION:
            raise ValueError(f'rf_contact_mesh_anny requires anny=={VERSION}.')
        model = anny.Anny(skinning_method='lbs')
        rest = model()
        self.heads = rest['rest_bone_heads'][0].detach().cpu().numpy()
        self.vertices = rest['rest_vertices'][0].detach().cpu().numpy()
        self.faces = model.faces.cpu().numpy()
        self.parents = model.bone_parents
        self.indices = model.vertex_bone_indices.cpu().numpy()
        self.weights = model.vertex_bone_weights.cpu().numpy()
        self.labels = list(model.bone_labels)

    def fit(self, xy, valid):
        """Rotate rigid segments, preserve bone lengths and blend their skinned vertices."""
        from scipy.spatial.transform import Rotation
        if not usable(xy, valid):
            return None
        ids = {k: self.labels.index(name) for k, name in zip(COCO, JOINTS)}
        rest = np.zeros((17, 3))
        for k, idx in ids.items():
            rest[k] = self.heads[idx] - self.heads[0]
        torso = _torso(rest, xy, valid)
        if torso is None:
            return None
        orientation, scale, translation = torso
        links = {ids[a]: (a, b) for chain in CHAINS for a, b in zip(chain, chain[1:])}
        rotations = np.empty((len(self.heads), 3, 3))
        rotations[0] = orientation
        posed = np.zeros_like(self.heads)
        for j in range(1, len(self.heads)):
            parent = self.parents[j]
            rotation = rotations[parent]
            posed[j] = posed[parent] + rotation @ (self.heads[j]-self.heads[parent])
            if j in links:
                a, b = links[j]
                if valid[a] and valid[b]:
                    source = rotation @ (rest[b]-rest[a])
                    projected = (xy[b]-translation) / scale - posed[j, :2]
                    depth = np.sqrt(max(0., source @ source - projected @ projected))
                    direction = np.r_[projected, np.copysign(depth, source[2])]
                    delta, _ = Rotation.align_vectors(direction, source)
                    rotation = delta.as_matrix() @ rotation
            rotations[j] = rotation
        offsets = posed - np.einsum('ijk,ik->ij', rotations, self.heads)
        transforms = np.concatenate((rotations, offsets[..., None]), axis=2)
        blended = np.einsum('ij,ijkl->ikl', self.weights, transforms[self.indices])
        surface = np.einsum('ijk,ik->ij', blended[:, :, :3], self.vertices) + blended[:, :, 3]
        return surface[:, :2]*scale + translation

    def predict(self, image, poses):
        from .rf_contact_mesh import rasterize
        projected = [self.fit(*pose) for pose in poses]
        return [rasterize(xy, self.faces, image.size) if xy is not None else None for xy in projected]
