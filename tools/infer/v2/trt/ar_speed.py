"""Experimental mixed-precision variant of the FP32 fused AR CUDA graph.

    decoder = SpeedARDecoder(rec, precision="fp16", scope="full", graph_cache_size=128)
    ids, scores = decoder(memory)

The original recognizer stays intact. This module owns a frozen inference
snapshot. Recreate it after changing the original checkpoint. Move it with
decoder.to(device) and leave dtype conversions to the constructor.
"""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .ar_opt import OptimizedARDecoder


def _weight(linear, dtype):
    if linear.bias is not None:
        raise ValueError('Expected bias-free OpenOCRv2 AR projections')
    return linear.weight.detach().to(dtype=dtype).contiguous()


class _Projection(nn.Module):
    """Store low-precision inference constants. Always return FP32 activations."""

    def __init__(self, linear, dtype, *, align=1):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        weight = _weight(linear, dtype)
        extra = (-self.out_features) % align
        if extra:
            weight = F.pad(weight, (0, 0, 0, extra))
        self.register_buffer('packed', weight)

    def forward(self, x):
        projected = F.linear(x.to(self.packed.dtype), self.packed)
        # Alignment rows must never take part in argmax or the denominator.
        return projected[..., :self.out_features].float()


class _SwiGLU(nn.Module):
    """Read the normalized state once for both gate and value projections."""

    def __init__(self, module, dtype):
        super().__init__()
        self.register_buffer(
            'up', torch.cat((_weight(module.w1, dtype), _weight(module.w3, dtype)), 0))
        self.register_buffer('down', _weight(module.w2, dtype))

    def forward(self, x):
        gate, value = F.linear(x.to(self.up.dtype), self.up).chunk(2, dim=-1)
        return F.linear(F.silu(gate) * value, self.down).float()


class _CrossAttention(nn.Module):
    """Keep image K/V in the low-precision SDPA dtype throughout a graph replay."""

    def __init__(self, module, dtype):
        super().__init__()
        self.heads, self.dim = module.num_heads, module.head_dim
        self.register_buffer('kv', _weight(module.kv, dtype))
        self.register_buffer('q', _weight(module.q, dtype))
        self.register_buffer('out', _weight(module.out_proj, dtype))

    def project_kv(self, memory):
        b, n, _ = memory.shape
        projected = F.linear(memory.to(self.kv.dtype), self.kv)
        return projected.reshape(b, n, 2, self.heads, self.dim).permute(2, 0, 3, 1,
                                                                        4).unbind(0)

    def forward(self, x, kv):
        b, n, channels = x.shape
        query = F.linear(x.to(self.q.dtype), self.q).reshape(b, n, self.heads, self.dim)
        mixed = F.scaled_dot_product_attention(query.transpose(1, 2), *kv)
        return F.linear(mixed.transpose(1, 2).reshape(b, n, channels), self.out).float()


class SpeedARDecoder(OptimizedARDecoder):
    """Drop-in accelerated decoder for FP32 encoder outputs.

    scope="head" compresses just the 19,685-class matrix. "ffn" additionally
    packs the SwiGLU projections. "full" also reduces cross-attention and
    self-attention linear projections. Norms, residuals, RoPE, self-attention
    state, softmax and selected probabilities remain FP32. The no-graph path
    keeps cross-attention in FP32 because the eager decoder uses its dtype
    for self-attention storage as well.

    FP16 and BF16 may change tokens, probabilities and generation lengths.
    Use OptimizedARDecoder for the full-precision baseline.
    """

    def __init__(self,
                 rec,
                 check_interval=4,
                 *,
                 cuda_top1=False,
                 cuda_graph=True,
                 graph_cache_size=1,
                 precision='fp16',
                 scope='full',
                 align_head=True):
        super().__init__(rec,
                         check_interval,
                         cuda_top1=cuda_top1,
                         cuda_graph=cuda_graph,
                         graph_cache_size=graph_cache_size,
                         mode='fused')
        if precision not in ('fp16', 'bf16'):
            raise ValueError("precision must be 'fp16' or 'bf16'")
        if scope not in ('head', 'ffn', 'full'):
            raise ValueError("scope must be 'head', 'ffn' or 'full'")
        if any(p.dtype != torch.float32 for p in self.decoder.parameters()):
            raise ValueError('Start from the original FP32 AR checkpoint')
        self.precision, self.scope = precision, scope
        dtype = torch.float16 if precision == 'fp16' else torch.bfloat16
        # The optimized FP32 kernels dereference embedding and norm weights
        # directly. Only replace modules whose outputs have a safe FP32 boundary.
        self.decoder = d = deepcopy(self.decoder).requires_grad_(False)
        d.tgt_word_prj = _Projection(d.tgt_word_prj,
                                     dtype,
                                     align=64 if align_head else 1)
        for layer in d.decoder:
            if scope != 'head':
                layer.ffn = _SwiGLU(layer.ffn, dtype)
            if scope == 'full':
                attn = layer.self_attn
                attn.qkv = _Projection(attn.qkv, dtype)
                attn.out_proj = _Projection(attn.out_proj, dtype)
                if cuda_graph:
                    layer.cross_attn = _CrossAttention(layer.cross_attn, dtype)
        self.eval()

    def _apply(self, fn, recurse=True):
        # Moving even one packed buffer invalidates its captured CUDA address.
        self.clear_graph()
        return super()._apply(fn, recurse=recurse)
