"""Row-wise INT8 storage for AR bundle weights, decoded to FP32 at load time.

This is lossy checkpoint compression. It changes neither TensorRT plans nor
runtime arithmetic, and the packed representation is never used for inference.
"""
import torch

_PREFIX = '__ar_int8_v1__.'
_VALUES = _PREFIX + 'values.'
_SCALES = _PREFIX + 'scales.'


@torch.no_grad()
def quantize_ar(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return a flat safetensors mapping with symmetric INT8 rows and FP32 scales.

    Preserve the detector basis, vectors and non-floating tensors verbatim.
    Both FP16 and FP32 source projections are quantized from FP32 values.
    """
    packed = {}
    for name, tensor in state.items():
        if name.startswith(_PREFIX):
            raise ValueError(f'Already packed or reserved tensor key: {name}')
        if (name == 'basis' or tensor.ndim != 2 or not tensor.is_floating_point() or
                tensor.numel() == 0):
            packed[name] = tensor.detach().clone(memory_format=torch.contiguous_format)
            continue
        values = tensor.float()
        peak = values.abs().amax(dim=1)
        if not torch.isfinite(peak).all():
            raise ValueError(f'Cannot quantize non-finite matrix {name}')
        # A zero row has a zero payload and unit scale. Clamp nonzero subnormal
        # scales to avoid a division by zero when quantizing tiny values.
        scales = (peak / 127.0).clamp_min_(torch.finfo(torch.float32).tiny)
        scales.masked_fill_(peak == 0, 1.0)
        q = (values / scales[:, None]).round_().clamp_(-127, 127).to(torch.int8)
        packed[_VALUES + name] = q.contiguous()
        packed[_SCALES + name] = scales.contiguous()
    return packed


@torch.no_grad()
def restore_ar(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Unpack an INT8 bundle or pass through a legacy FP32/FP16 tensor mapping."""
    result = {
        name: value
        for name, value in state.items() if not name.startswith(_PREFIX)
    }
    names = [key[len(_VALUES):] for key in state if key.startswith(_VALUES)]
    if len(result) + 2 * len(names) != len(state):
        raise ValueError('Incomplete or unknown AR quantization records')
    for name in names:
        if not name or name == 'basis' or name in result or _SCALES + name not in state:
            raise ValueError(f'Invalid or duplicate AR matrix record: {name}')
        q, scales = state[_VALUES + name], state[_SCALES + name]
        if (q.ndim != 2 or q.dtype != torch.int8 or scales.dtype != torch.float32 or
                scales.shape != (q.shape[0], ) or scales.device != q.device or
                not torch.isfinite(scales).all() or not (scales > 0).all()):
            raise ValueError(f'Invalid AR quantization payload: {name}')
        result[name] = q.float().mul_(scales[:, None]).contiguous()
    return result
