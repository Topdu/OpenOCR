"""Batched perspective crops in RGB order. All crops share a packed byte buffer."""

import ctypes as C
from functools import lru_cache

import cv2
import numpy as np
import torch

from .kernels import _check, _driver, _functions, _lock, _ptr, _i as _int
from .preprocess import _upload

_THREADS = 128


@lru_cache(maxsize=1)
def _cubic_table():
    """OpenCV INTER_CUBIC, phase grid 1/32 and 15 fractional weight bits.

    The quantization residual goes to a tap in the lower right 2x2 submatrix.
    Reference: github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp
    """
    x = np.arange(32, dtype=np.float32) / np.float32(32)
    a = np.float32(-0.75)
    u, v = 1 + x, 1 - x
    c0 = ((a * u - 5 * a) * u + 8 * a) * u - 4 * a
    c1 = ((a + 2) * x - (a + 3)) * x * x + 1
    c2 = ((a + 2) * v - (a + 3)) * v * v + 1
    coeff = np.stack([c0, c1, c2, 1 - c0 - c1 - c2], axis=1).astype(np.float32)
    prod = coeff[:, None, :, None] * coeff[None, :, None, :]
    taps = np.rint(prod.reshape(-1, 16) * np.float32(32768)).clip(-32768, 32767).astype(
        np.int32)
    residual = 32768 - taps.sum(axis=1, dtype=np.int32)
    subset = np.array([10, 11, 14, 15])
    tail = taps[:, subset]
    choice = np.where(residual > 0, tail.argmax(axis=1), tail.argmin(axis=1))
    taps[np.arange(len(taps)), subset[choice]] += residual
    return taps.astype(np.int16)


def _geometry(quads):
    points = np.ascontiguousarray(quads, dtype=np.float32).reshape(-1, 4, 2)
    if not np.isfinite(points).all():
        raise ValueError('Quad coordinates must be finite')
    lengths = np.linalg.norm(points - points[:, [1, 2, 3, 0]], axis=2)
    dims = np.maximum(lengths[:, :2], lengths[:, 2:])
    if not np.all((dims >= 1) & (dims < 32767)):
        raise ValueError(
            'Expected nondegenerate OpenCV crop widths/heights below 32767')
    widths, heights = dims.astype(np.int64).T
    pixels = widths * heights
    total = int(pixels.sum())
    if total * 3 >= 2 ** 31:
        raise ValueError('Packed crops exceed the signed 32-bit indexing limit')
    counts = (pixels + _THREADS - 1) // _THREADS
    blocks = int(counts.sum())
    n = len(points)
    # One upload for both the homographies and a compact block-to-crop map.
    data = np.empty(14 * n + blocks, dtype=np.float64)
    rows = data[:14 * n].reshape(n, 14)
    rows[:, 9] = widths
    rows[:, 10] = heights
    rows[:, 11] = pixels.cumsum() - pixels
    rows[:, 12] = counts.cumsum() - counts
    rows[:, 13] = np.minimum(widths, 1024 // np.minimum(heights, 16))
    data[14 * n:] = np.repeat(np.arange(n), counts)
    dest = np.zeros_like(points, order='C')
    dest[:, 1:3, 0] = widths[:, None]
    dest[:, 2:, 1] = heights[:, None]
    for i, (quad, target) in enumerate(zip(points, dest)):
        # Invert the exact forward transform used by warpPerspective. Solving
        # with the points reversed can move a coordinate across a 1/64 tie.
        forward = cv2.getPerspectiveTransform(quad, target)
        rows[i, :9] = cv2.invert(forward)[1].reshape(9)
    shapes = [(w, h) if 2 * h >= 3 * w else (h, w)
              for w, h in zip(widths.tolist(), heights.tolist())]
    return data, shapes, total, blocks


@lru_cache(maxsize=None)
def _kernel(device, context):
    name = 'perspective_crops'
    fn = _functions(device, context, 'warp.cu', (name, ))[name]
    return fn, torch.from_numpy(_cubic_table()).to(device=device)


def warp_packed(rgb, quads):
    """Return a flat CUDA uint8 tensor and [(h,w), ...] in original quad order.

    Each crop occupies exactly h*w*3 adjacent bytes in HWC RGB order, already
    rotated when tall. RGB is a NumPy array or torch HWC uint8 tensor. Supply
    CPU quads in TL, TR, BR, BL order as returned by the detector.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) <= 0:
        raise ValueError('Expected a nonempty HWC RGB image')
    height, width = rgb.shape[:2]
    if height * width * 3 >= 2 ** 31:
        raise ValueError('Image exceeds the signed 32-bit indexing limit')
    device = torch.device('cuda', torch.cuda.current_device())
    if not len(quads):
        return torch.empty(0, device=device, dtype=torch.uint8), []
    stream = torch.cuda.current_stream(device)
    src = _upload(rgb, device)
    data, shapes, pixels, blocks = _geometry(quads)
    meta = torch.from_numpy(data).to(device=device, non_blocking=True)
    dst = torch.empty(pixels * 3, device=device, dtype=torch.uint8)
    driver = _driver()
    context = _ptr()
    _check(driver.cuCtxGetCurrent(C.byref(context)), 'cuCtxGetCurrent')
    if not context.value:
        raise RuntimeError('Missing CUDA context')
    with _lock:
        kernel, table = _kernel(device, context.value)
    src.record_stream(stream)
    params = [_ptr(t.data_ptr()) for t in (src, meta, table, dst)]
    params.extend((_int(width), _int(height), _int(len(shapes))))
    args = (_ptr * len(params))(*(C.addressof(p) for p in params))
    _check(
        driver.cuLaunchKernel(kernel, blocks, 1, 1, _THREADS, 1, 1, 0,
                              stream.cuda_stream, args, None), 'perspective_crops')
    return dst, shapes


def warp_crops(rgb, quads):
    """Return contiguous NumPy RGB crops after one packed device-to-host copy."""
    packed, shapes = warp_packed(rgb, quads)
    buffer = packed.cpu().numpy()
    offset, crops = 0, []
    for h, w in shapes:
        end = offset + h * w * 3
        crops.append(buffer[offset:end].reshape(h, w, 3))
        offset = end
    return crops
