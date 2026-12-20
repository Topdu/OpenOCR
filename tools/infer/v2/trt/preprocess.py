"""Pillow-compatible detector inputs on the current CUDA device and stream."""

import ctypes as C
import warnings
from operator import index

import numpy as np
import torch

from .kernels import _check, _driver, _functions, _lock, _ptr, _i as _int

_THREADS = 128


def _table_entries(source, dest):
    # Per destination, reserve first index, count, then 2*ceil(support)+1 weights.
    return dest * (3 + 2 * ((source + dest - 1) // dest))


def _upload(rgb, device):
    if isinstance(rgb, np.ndarray):
        if rgb.dtype != np.uint8:
            raise TypeError('Expected RGB uint8 input')
        # np.asarray(PIL.Image) may be read-only. Its CPU view is only a source
        # of a device copy. No external buffer is modified by this code.
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',
                                    message='The given NumPy array is not writable')
            rgb = torch.from_numpy(np.ascontiguousarray(rgb))
    if not isinstance(rgb, torch.Tensor) or rgb.dtype != torch.uint8:
        raise TypeError('Expected an RGB uint8 ndarray or torch tensor')
    return rgb.contiguous().to(device=device, non_blocking=True)


def detection_tensor(rgb, size=1600):
    """Return (FP32 CUDA [1,3,size,size], NumPy FP32 [sx,sy], (new_h,new_w)).

    Input is one contiguous or strided HWC uint8 RGB image. For CUDA inputs
    the caller must select the desired current device before invoking this.
    The image is top-left aligned, with zero padding after normalization.
    """
    size = index(size)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('Expected HWC RGB')
    height, width = rgb.shape[:2]
    if not (0 < height <= 65535 and 0 < width <= 2 ** 24 and size > 0):
        raise ValueError('Image dimensions outside the supported CUDA range')
    if max(height * width, size * size) * 3 >= 2 ** 31:
        raise ValueError('Image is too large for 32-bit pixel offsets')
    scale = size / max(height, width)
    w = max(1, round(width * scale))
    h = max(1, round(height * scale))
    offset_y = _table_entries(width, w)
    count = offset_y + _table_entries(height, h)
    device = torch.device('cuda', torch.cuda.current_device())
    stream = torch.cuda.current_stream(device)
    src = _upload(rgb, device)
    table = torch.empty(count, dtype=torch.int32, device=device)
    tmp = torch.empty((height, w), dtype=torch.int32, device=device)
    out = torch.empty((1, 3, size, size), dtype=torch.float32, device=device)
    driver = _driver()
    context = _ptr()
    _check(driver.cuCtxGetCurrent(C.byref(context)), 'cuCtxGetCurrent')
    if not context.value:
        raise RuntimeError('Missing CUDA context')
    with _lock:
        functions = _functions(device, context.value, 'preprocess.cu',
                               ('make_filters', 'resize_x', 'resize_y_norm'))
    src.record_stream(stream)

    def launch(name, cols, rows, tensors, *dims):
        params = [_ptr(t.data_ptr()) for t in tensors] + [_int(n) for n in dims]
        args = (_ptr * len(params))(*(C.addressof(p) for p in params))
        grid_x = (cols + _THREADS - 1) // _THREADS
        _check(
            driver.cuLaunchKernel(functions[name], grid_x, rows, 1, _THREADS, 1, 1, 0,
                                  stream.cuda_stream, args, None), name)

    launch('make_filters', w + h, 1, (table, ), width, height, w, h, offset_y)
    launch('resize_x', w, height, (src, table, tmp), width, w)
    launch('resize_y_norm', size, size, (tmp, table, out), offset_y, w, h, size)
    return out, np.array([w / width, h / height], np.float32), (h, w)
