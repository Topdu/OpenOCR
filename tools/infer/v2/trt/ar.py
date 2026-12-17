"""Greedy OpenOCRv2 decoder for encoder memory from PyTorch or TensorRT.

    decoder = StaticARDecoder(rec, check_interval=4).eval().to(device)
    token_ids, selected = decoder(memory)

Use the checkpoint's decode_ar and _clean on the returned tensors. Every row
ends at its own first EOS. The returned time dimension ends at the batch's
last first EOS, exactly as in the Hugging Face greedy loop.
"""
from collections import OrderedDict
from functools import lru_cache
from threading import Lock

import torch
from torch import nn
from torch.nn import functional as F


def _rope(limit, dim, device, dtype):
    stream = torch.cuda.current_stream(device).cuda_stream if torch.device(
        device).type == 'cuda' else None
    return _stream_rope(limit, dim, device, dtype, stream)


@lru_cache(maxsize=16)
def _stream_rope(limit, dim, device, dtype, stream):
    # Construct on the target device. The reference uses the embedding dtype
    # for the angles, then casts sine and cosine to the QKV projection dtype.
    inv = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, device=device, dtype=dtype) / dim))
    angles = torch.arange(limit, device=device).to(dtype)[:, None] * inv
    return angles.cos(), angles.sin()


def _rotate(x, cos, sin):
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


def _step(layer, x, memory_kv, cache, step, cos, sin, mask=None):
    attention = layer.self_attn
    b = x.size(0)
    qkv = attention.qkv(layer.norm1(x)).reshape(b, 1, 3, attention.num_heads,
                                                attention.head_dim)
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
    q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
    keys, values = cache
    if mask is None:
        end = step + 1
        keys[:, :, step:end].copy_(k)
        values[:, :, step:end].copy_(v)
        keys, values = keys[:, :, :end], values[:, :, :end]
    else:
        # CUDA Graph replay uses a device-side position and a fixed extent.
        keys.index_copy_(2, step, k)
        values.index_copy_(2, step, v)
    # A single query at the end sees all written positions. A triangular
    # is_causal=True mask for a 1 x end matrix would incorrectly hide history.
    mixed = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask)
    x = x + attention.out_proj(mixed.transpose(1, 2).reshape(b, 1, -1))
    x = x + layer.cross_attn(layer.norm2(x), memory_kv)
    return x + layer.ffn(layer.norm3(x))


def _top1(logits, cuda_top1):
    if cuda_top1:
        from .kernels import ctc_top1
        best, ids = ctc_top1(logits.float().unsqueeze(1).contiguous())
        return best[:, 0], ids[:, 0].long()
    return logits.softmax(-1).max(-1)


class StaticARDecoder(nn.Module):
    """Use the loaded weights directly. The caller owns the original model.

    check_interval controls only how often the CPU checks for completion. An
    interval of K evaluates at most K-1 extra tokens, trimmed before returning.
    cuda_top1 optionally uses the local ctc_top1 kernel to reduce FP32 logits.
    Its reduction can differ by rounding from softmax(...).max(...) on ties.

    cuda_graph records one reusable block per memory shape, with a bounded
    least-recently-used cache. Group equal shapes together and warm up before
    timing. Graph mode uses a fixed-length attention mask, so check parity
    before enabling it in production. captures counts successful graph builds
    over the instance lifetime, including recaptures after eviction or clearing.
    """

    def __init__(self,
                 rec,
                 check_interval=4,
                 *,
                 cuda_top1=False,
                 cuda_graph=False,
                 graph_cache_size=1):
        super().__init__()
        if not isinstance(check_interval, int) or check_interval < 1:
            raise ValueError('check_interval must be a positive integer')
        if not isinstance(graph_cache_size, int) or graph_cache_size < 1:
            raise ValueError('graph_cache_size must be a positive integer')
        self.check_interval = check_interval
        self.cuda_top1 = cuda_top1
        self.cuda_graph = cuda_graph
        self.graph_cache_size = graph_cache_size
        self.captures = 0
        self._graphs = OrderedDict()
        self._lock = Lock()
        self.decoder = rec.model.decoder
        d = self.decoder
        if not hasattr(d, 'tgt_word_prj') or not len(d.decoder):
            raise ValueError('An OpenOCRv2 AR recognizer is required')
        self.heads = d.decoder[0].self_attn.num_heads
        self.dim = d.decoder[0].self_attn.head_dim
        if self.dim % 2 or any((layer.self_attn.num_heads,
                                layer.self_attn.head_dim) != (self.heads, self.dim)
                               for layer in d.decoder):
            raise ValueError(
                'Expected uniform AR attention heads with even head dimensions')
        self.eval()

    def clear_graph(self):
        """Release the shape-specific buffers before replacing model parameters."""
        with self._lock:
            self._graphs.clear()

    def _replay(self, memory):
        if not memory.is_cuda or torch.is_autocast_enabled('cuda'):
            raise ValueError(
                'Use CUDA and explicit model precision for AR graph capture')
        with self._lock, torch.cuda.device(memory.device):
            stream = torch.cuda.current_stream()
            key = (memory.shape, memory.device, memory.dtype, stream.cuda_stream,
                   self.check_interval, self.cuda_top1, self.decoder.max_len,
                   tuple(p.data_ptr() for p in self.decoder.parameters()))
            if key in self._graphs:
                self._graphs.move_to_end(key)
            else:
                # Evict before capture, when temporary allocations peak.
                while len(self._graphs) >= self.graph_cache_size:
                    self._graphs.popitem(last=False)
                self._graphs[key] = _ARGraph(self, memory)
                self.captures += 1
            return self._graphs[key].run(memory)

    @torch.inference_mode()
    def forward(self, memory):
        d = self.decoder
        weight = d.embedding.weight
        if memory.ndim != 3 or not memory.size(1) or memory.size(2) != d.d_model:
            raise ValueError(f'Expected nonempty encoder memory [B,N,{d.d_model}]')
        if memory.device != weight.device:
            raise ValueError(
                'Move the decoder to the encoder output device before decoding')
        if self.cuda_top1 and not memory.is_cuda:
            raise ValueError('cuda_top1 requires CUDA')
        batch, device, limit = memory.size(0), memory.device, d.max_len
        if not batch or limit < 1:
            raise ValueError('Expected a positive microbatch and decoding limit')
        memory = memory.to(weight.dtype)
        if self.cuda_graph:
            return self._replay(memory)
        cross = [layer.cross_attn.project_kv(memory) for layer in d.decoder]
        kv_dtype = cross[0][0].dtype
        cache = torch.empty(
            (len(d.decoder), 2, batch, self.heads, limit, self.dim),
            dtype=kv_dtype,
            device=device,
        )
        layers = list(zip(d.decoder, cross, cache.unbind(0)))
        cos, sin = _rope(limit, self.dim, device, weight.dtype)
        cos, sin = cos.to(kv_dtype), sin.to(kv_dtype)
        tokens = torch.empty((batch, limit + 1), dtype=torch.long, device=device)
        tokens[:, 0] = d.bos
        scores = torch.empty((batch, limit), dtype=torch.float32, device=device)
        first_eos = torch.full((batch, ), limit, dtype=torch.int32, device=device)
        positions = torch.arange(1, limit + 1, dtype=torch.int32, device=device)
        for start in range(0, limit, self.check_interval):
            end = min(start + self.check_interval, limit)
            for step in range(start, end):
                x = d.embedding(tokens[:, step:step + 1])
                for layer, memory_kv, layer_cache in layers:
                    x = _step(layer, x, memory_kv, layer_cache, step, cos[step],
                              sin[step])
                logits = d.tgt_word_prj(d.norm_out(x)[:, -1])
                best, ids = _top1(logits, self.cuda_top1)
                tokens[:, step + 1] = ids
                scores[:, step] = best

            # Track each sample's first EOS, even when it occurs mid-block.
            eos = tokens[:, start + 1:end + 1].eq(d.eos)
            hit = torch.where(eos, positions[start:end], limit).amin(dim=1)
            first_eos = torch.minimum(first_eos, hit)
            length = int(first_eos.max().item())  # one sync per block
            if length <= end:
                return tokens[:, 1:length + 1], scores[:, :length]
        raise RuntimeError('Decoder failed to terminate')


class _ARGraph:
    """One reusable CUDA Graph with a device-side step index and stop counter."""

    def __init__(self, owner, memory):
        self.d = d = owner.decoder
        self.interval = interval = min(owner.check_interval, d.max_len)
        self.cuda_top1 = owner.cuda_top1
        b, device = memory.size(0), memory.device
        # A partially filled final block is allowed, but never returned past max_len.
        capacity = ((d.max_len + interval - 1) // interval) * interval
        self.cache = memory.new_zeros(
            (len(d.decoder), 2, b, owner.heads, capacity, owner.dim))
        self.tokens = torch.zeros((b, capacity + 1), device=device, dtype=torch.long)
        self.tokens[:, 0] = d.bos
        self.scores = torch.empty((b, capacity), device=device, dtype=torch.float32)
        self.positions = torch.arange(capacity, device=device, dtype=torch.long)
        self.pos = torch.zeros(1, device=device, dtype=torch.long)
        self.first = torch.full((b, ), d.max_len, device=device, dtype=torch.long)
        self.length = torch.empty((), device=device, dtype=torch.long)
        self.cos, self.sin = _rope(capacity, owner.dim, device, memory.dtype)
        # Keep the projected K/V tensors alive. Each run copies the new image
        # projections into them once. Replay then reads the same addresses.
        self.layers = [(layer, layer.cross_attn.project_kv(memory), self.cache[i])
                       for i, layer in enumerate(d.decoder)]
        self.graph = torch.cuda.CUDAGraph()
        side = torch.cuda.Stream(device=device)
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self.pos.zero_()
                self._block()
            self.pos.zero_()
        torch.cuda.current_stream().wait_stream(side)
        with torch.cuda.stream(side):
            side.synchronize()
            self.graph.capture_begin(capture_error_mode='thread_local')
            try:
                self._block()
            finally:
                self.graph.capture_end()
        torch.cuda.current_stream().wait_stream(side)

    def _block(self):
        d = self.d
        for _ in range(self.interval):
            x = d.embedding(self.tokens.index_select(1, self.pos))
            cos = self.cos.index_select(0, self.pos)
            sin = self.sin.index_select(0, self.pos)
            mask = (self.positions <= self.pos).view(1, 1, 1, -1)
            for layer, kv, cache in self.layers:
                x = _step(layer, x, kv, cache, self.pos, cos, sin, mask)
            logits = d.tgt_word_prj(d.norm_out(x)[:, -1])
            best, ids = _top1(logits, self.cuda_top1)
            self.scores.index_copy_(1, self.pos, best.float()[:, None])
            self.pos.add_(1)
            self.tokens.index_copy_(1, self.pos, ids[:, None])
            hit = torch.where(ids.eq(d.eos), self.pos, d.max_len)
            torch.minimum(self.first, hit, out=self.first)
        self.length.copy_(self.first.max())

    def run(self, memory):
        for layer, kv, _ in self.layers:
            k, v = layer.cross_attn.project_kv(memory)
            kv[0].copy_(k)
            kv[1].copy_(v)
        self.pos.zero_()
        self.cache.zero_()
        self.first.fill_(self.d.max_len)
        for start in range(0, self.d.max_len, self.interval):
            self.graph.replay()
            length = int(self.length.item())
            if length <= start + self.interval:
                # Never expose graph-owned mutable storage to the caller.
                return self.tokens[:, 1:length +
                                   1].clone(), self.scores[:, :length].clone()
        raise RuntimeError('Captured decoder failed to terminate')
