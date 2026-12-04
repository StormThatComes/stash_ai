"""Batched DARK decoding for Sapiens with the reference zero-padded Gaussian."""
import numpy as np

from . import sapiens_pose_registry as registry
from .profiling import count, pipeline_cuda_timing, pipeline_timing
from .sapiens_pose_geometry import decode, source_coordinates


def _smooth(maps):
    import cv2
    import torch.nn.functional as functional
    # Match the separable CV_32F filter without changing global CUDA/TF32 flags.
    size = registry.BLUR_KERNEL
    weights = cv2.getGaussianKernel(size, 0, cv2.CV_32F)[:, 0].tolist()
    radius = size // 2
    for axis, padding in ((-1, (radius, radius, 0, 0)), (-2, (0, 0, radius, radius))):
        length = maps.size(axis)
        padded = functional.pad(maps, padding)
        maps = padded.narrow(axis, radius, length) * weights[radius]
        for tap in range(radius):
            pair = padded.narrow(axis, tap, length) + padded.narrow(axis, size-1-tap, length)
            maps.add_(pair, alpha=weights[tap])
    return maps


def _peaks(maps):
    import torch
    batch, joints, height, width = maps.shape
    maps = maps.reshape(-1, height, width)
    scores, indices = maps.flatten(1).max(dim=1)
    x, y = indices % width, indices // width
    blurred = _smooth(maps).flatten(1)
    peak = blurred.amax(dim=1)
    factor = scores / torch.where(peak > 0, peak, 1.)

    def log_value(dx, dy):
        index = (y + dy).clamp(0, height-1) * width + (x + dx).clamp(0, width-1)
        return (blurred.gather(1, index[:, None])[:, 0] * factor).clamp(.001, 50.).log()

    center, left, right = log_value(0, 0), log_value(-1, 0), log_value(1, 0)
    top, bottom = log_value(0, -1), log_value(0, 1)
    dx, dy = (.5 * (right-left)).double(), (.5 * (bottom-top)).double()
    eps = np.finfo(np.float32).eps
    xx = (right - 2*center + left).double() + eps
    yy = (bottom - 2*center + top).double() + eps
    xy = (.5 * (log_value(1, 1)-right-bottom+2*center-left-top+log_value(-1, -1))).double()
    det = xx * yy - xy.square()
    # An almost singular Hessian amplifies rounding differences between blur kernels.
    unstable = det.abs() < 1e-5 * torch.maximum(xx.abs(), yy.abs()).clamp_min(1.).square()
    valid = (scores > 0) & (peak > 0)
    unsafe = (~torch.isfinite(maps).flatten(1).all(dim=1) | ~torch.isfinite(peak)
              | (valid & (unstable | ~torch.isfinite(det))))
    ox = torch.where(valid & ~unsafe, (yy*dx-xy*dy)/det, 0.)
    oy = torch.where(valid & ~unsafe, (xx*dy-xy*dx)/det, 0.)
    return torch.stack(((x-ox).float(), (y-oy).float(), scores, unsafe.float()), dim=1).reshape(batch, joints, 4)


def _readback(tensor):
    with pipeline_timing('sapiens_pose_readback'), pipeline_cuda_timing('sapiens_pose_readback', tensor.device):
        return tensor.cpu().numpy()


def decode_batch(maps, crops, device_decode):
    if not device_decode:
        heatmaps = _readback(maps)
        with pipeline_timing('sapiens_pose_reference_decode'):
            return [decode(person, center, scale) for person, (_, center, scale) in zip(heatmaps, crops)]

    with pipeline_timing('sapiens_pose_device_decode'), pipeline_cuda_timing('sapiens_pose_device_decode', maps.device):
        packed = _peaks(maps)
    peaks = _readback(packed)
    result = []
    for index, (_, center, scale) in enumerate(crops):
        if peaks[index, :, 3].any():
            count('sapiens_pose_decode_fallback_people')
            person = _readback(maps[index])
            with pipeline_timing('sapiens_pose_reference_decode'):
                result.append(decode(person, center, scale))
        else:
            result.append(source_coordinates(peaks[index, :, :2].copy(), peaks[index, :, 2], center, scale))
    return result
