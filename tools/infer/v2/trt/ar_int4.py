"""Groupwise signed INT4 storage for the OpenOCRv2 AR auxiliary tensors.

Each byte holds two two's-complement nibbles, even column first. Groups never
cross rows. This codec restores dense FP32 weights at load time. It does not
change TensorRT plans, select INT4 compute kernels or reduce inference memory.
"""
import torch
from torch.nn.functional import pad

_PREFIX = '__ar_int4_v1__.'
_Q = _PREFIX + 'packed.'
_S = _PREFIX + 'scales.'
_M = _PREFIX + 'shape.'


def _protected(name):
    return name == 'basis' or any('norm' in part for part in name.lower().split('.'))


def _fit(groups, scale_dtype):
    """Select the lowest squared reconstruction error independently per group.

    Include the conventional absmax scale, search clipping ratios down to 50%,
    then refine the winning assignment with two least-squares updates. Evaluate
    the actual rounded storage scales. Normalizing by the maximum keeps squared
    errors in range for very small and large weights.
    """
    peak = groups.abs().amax(-1, keepdim=True)
    base = (peak / 7).clamp_min_(torch.finfo(torch.float32).tiny)
    base.masked_fill_(peak == 0, 1)
    normalized = groups / base
    best_error = torch.full_like(base, torch.inf)
    best_scale = base
    for step in range(13):
        if step <= 10:
            candidate = base * (1.0 - step * 0.05)
        else:
            codes = (groups / best_scale).round_().clamp_(-7, 7)
            numerator = (codes * normalized).sum(-1, keepdim=True)
            denominator = codes.square().sum(-1, keepdim=True).clamp_min_(1)
            candidate = base * (numerator / denominator).clamp_(0.5, 1.0)
        scale = candidate.to(scale_dtype).float()
        codes = (groups / scale).round_().clamp_(-7, 7)
        error = (normalized - codes * (scale / base)).square_().sum(-1, keepdim=True)
        better = error < best_error
        best_error = torch.minimum(error, best_error)
        best_scale = torch.where(better, scale, best_scale)
    codes = (groups / best_scale).round_().clamp_(-7, 7).to(torch.int8)
    return codes, best_scale.squeeze(-1).to(scale_dtype)


def _encode(tensor, group_size):
    rows, cols = tensor.shape
    g = min(cols, group_size)
    # Use FP32 scale storage if the FP16 clipping range would overflow or round
    # to zero. Zero groups use the exact pair (code=0, scale=1).
    matrix = tensor.float()
    peak = pad(matrix, (0, -cols % g)).reshape(rows, -1, g).abs().amax(-1)
    if not torch.isfinite(peak).all():
        raise ValueError('AR INT4 matrices must contain finite FP32 weights')
    unsafe = (peak > 7 * 65504) | ((peak > 0) & (peak < 14 * 2 ** -23))
    dtype = torch.float32 if unsafe.any() else torch.float16
    parts, scales = [], []
    # Bound the working set independently of the full vocabulary size.
    for chunk in matrix.split(max(1, (1 << 20) // cols)):
        grouped = pad(chunk, (0, -cols % g)).reshape(len(chunk), -1, g)
        codes, scale = _fit(grouped, dtype)
        nibbles = codes.flatten(1)[:, :cols].to(torch.uint8).bitwise_and_(15)
        if cols % 2:
            nibbles = pad(nibbles, (0, 1))
        parts.append(nibbles[:, ::2] | (nibbles[:, 1::2] << 4))
        scales.append(scale)
    metadata = torch.tensor([cols, g], dtype=torch.int64, device=tensor.device)
    return torch.cat(parts, 0), torch.cat(scales, 0), metadata


@torch.no_grad()
def quantize_ar4(state: dict[str, torch.Tensor],
                 group_size=64) -> dict[str, torch.Tensor]:
    """Pack FP32/FP16 AR matrices into a flat safetensors-compatible dictionary."""
    if type(group_size) is not int or group_size < 1:
        raise ValueError('group_size must be a positive integer')
    packed = {}
    for name, value in state.items():
        if not name or name.startswith(('__ar_int4_', '__ar_int8_')):
            raise ValueError(f'Empty or already packed AR key: {name}')
        if (_protected(name) or value.ndim != 2 or not value.is_floating_point() or
                not value.numel()):
            packed[name] = value.detach().clone(memory_format=torch.contiguous_format)
            continue
        packed[_Q + name], packed[_S + name], packed[_M + name] = _encode(
            value, group_size)
    return packed


def _decode(q, scales, meta):
    if (q.ndim != 2 or q.dtype != torch.uint8 or not q.numel() or
            meta.dtype != torch.int64 or meta.shape != (2, ) or
            scales.dtype not in (torch.float16, torch.float32) or
            q.device != scales.device or q.device != meta.device):
        raise ValueError('Incompatible AR INT4 tensor dtypes, devices or ranks')
    cols, g = meta.tolist()
    rows, width = q.shape
    if (not 1 <= g <= cols or width != (cols + 1) // 2 or scales.shape !=
        (rows, (cols + g - 1) // g) or not torch.isfinite(scales).all() or
            not (scales > 0).all()):
        raise ValueError('Invalid AR INT4 shape or scales')
    if cols % 2 and (q[:, -1] >> 4).any():
        raise ValueError('Nonzero AR INT4 padding nibble')
    unsigned = torch.stack((q & 15, q >> 4), dim=-1).flatten(1)[:, :cols]
    if (unsigned == 8).any():
        raise ValueError('Symmetric AR INT4 excludes code -8')
    signed = ((unsigned ^ 8).to(torch.int8) - 8).float()
    grouped = pad(signed, (0, -cols % g)).reshape(rows, -1, g)
    restored = grouped.mul_(scales.float().unsqueeze(-1)).flatten(1)[:, :cols]
    if not torch.isfinite(restored).all():
        raise ValueError('Non-finite restored AR INT4 matrix')
    return restored.contiguous()


@torch.no_grad()
def restore_ar4(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Restore INT4 matrices. Existing uncompressed or INT8 keys pass through."""
    output = {k: v for k, v in state.items() if not k.startswith('__ar_int4_')}
    names = [k[len(_Q):] for k in state if k.startswith(_Q)]
    if len(output) + 3 * len(names) != len(state):
        raise ValueError('Incomplete or unknown AR INT4 records')
    for name in names:
        if (not name or name in output or _protected(name) or
                name.startswith('__ar_int') or _S + name not in state or
                _M + name not in state):
            raise ValueError(f'Invalid AR INT4 record: {name}')
        output[name] = _decode(state[_Q + name], state[_S + name], state[_M + name])
    return output
