"""Resize packed upright RGB crops and write normalized TRT inputs on the same stream."""
import ctypes as C
from types import SimpleNamespace
import numpy as np
import torch
from .kernels import _check, _driver, _lock, _ptr, _functions


def _space(src, dst):
    return dst * (3 + 2 * max(2, (2 * src + dst - 1) // dst))


def resize_batches(packed, shapes, rec, batch_size):
    """Yield stable groups in the reference order, with views into one CUDA allocation."""
    if not (packed.is_cuda and packed.is_contiguous() and
            packed.dtype == torch.uint8 and packed.ndim == 1 and
            packed.device.index == torch.cuda.current_device()):
        raise ValueError('Expected flat packed CUDA uint8 RGB on the active device')
    if not 0 < len(shapes) <= 65535 or batch_size < 1:
        raise ValueError('Need 1..65535 crops and a positive batch size')
    cfg = rec.config.preprocess_config
    groups, meta = {}, []
    src = tmp = tab = dst = 0
    max_w_h = max_x = max_y = 0
    for i, (sh, sw) in enumerate(shapes):
        if min(sh, sw) < 1:
            raise ValueError('Empty crop')
        size = (4, 4) if min(sh, sw) < 2 else (sw, sh)
        h, w = rec._source.recognition_shape(SimpleNamespace(size=size), cfg)
        groups.setdefault((h, w), []).append(i)
        yt = tab + _space(sw, w)
        meta.append([src, tmp, 0, tab, yt, sh, sw, h, w])
        tab = yt + _space(sh, h)
        src += sh * sw * 3
        tmp += sh * w
        max_w_h = max(max_w_h, w + h)
        max_x = max(max_x, sh * w)
        max_y = max(max_y, h * w)
    batches = []
    for (h, w), ids in sorted(groups.items()):
        for first in range(0, len(ids), batch_size):
            group = ids[first:first + batch_size]
            start = dst
            for i in group:
                meta[i][2] = dst
                dst += h * w * 3
            batches.append((group, start, dst, h, w))
    if src != packed.numel() or max(src, tmp, dst, tab) >= 2 ** 31:
        raise ValueError('Inconsistent packed size or offsets out of bounds')
    device = packed.device
    stream = torch.cuda.current_stream(device)
    desc = torch.from_numpy(np.asarray(meta, dtype=np.int32)).to(device,
                                                                 non_blocking=True)
    table = torch.empty(tab, device=device, dtype=torch.int32)
    buf = torch.empty(tmp, device=device, dtype=torch.int32)
    out = torch.empty(dst, device=device, dtype=torch.float32)
    driver, context = _driver(), _ptr()
    _check(driver.cuCtxGetCurrent(C.byref(context)), 'cuCtxGetCurrent')
    with _lock:
        funcs = _functions(device, context.value, 'rec_resize.cu',
                           ('cubic_table', 'cubic_h', 'cubic_v'))
    packed.record_stream(stream)

    def launch(name, blocks, *extra):
        pointers = [_ptr(t.data_ptr()) for t in (desc, table, *extra)]
        args = (_ptr * len(pointers))(*(C.addressof(p) for p in pointers))
        _check(
            driver.cuLaunchKernel(funcs[name], blocks, len(meta), 1, 128, 1, 1, 0,
                                  stream.cuda_stream, args, None), name)

    launch('cubic_table', (max_w_h + 127) // 128)
    launch('cubic_h', min(128, (max_x + 127) // 128), packed, buf)
    launch('cubic_v', min(128, (max_y + 127) // 128), buf, out)
    for ids, lo, hi, h, w in batches:
        yield ids, out[lo:hi].view(len(ids), 3, h, w)
