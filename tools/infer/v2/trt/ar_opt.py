"""FP32 AR graph with device-side embedding lookup, RoPE/KV writes and EOS.

Use OptimizedARDecoder(rec, cuda_graph=True, mode="strict") like StaticARDecoder.
Graph capture reuses the original greedy loop, checkpoint and attention kernels.
The optional "fused" mode changes RMSNorm's summation order. Evaluate it against
the target corpus before selecting it. No projection rows are approximated.
"""
import ctypes as C

import torch
from torch.nn import functional as F

from .ar import StaticARDecoder, _ARGraph, _top1
from .kernels import _driver, _check, _i, _ptr, _functions, _lock


class _OptimizedGraph(_ARGraph):

    def __init__(self, owner, memory):
        self.mode = owner.mode
        self.driver = _driver()
        ctx = _ptr()
        _check(self.driver.cuCtxGetCurrent(C.byref(ctx)), 'cuCtxGetCurrent')
        if not ctx.value:
            raise RuntimeError('AR capture requires an active CUDA context')
        with _lock:
            self.functions = _functions(
                memory.device, ctx.value, 'ar_opt.cu',
                ('ar_embedding', 'ar_rotary_store', 'ar_commit', 'ar_rms384'))
        self.batch = memory.size(0)
        interval = min(owner.check_interval, owner.decoder.max_len)
        self.capacity = ((owner.decoder.max_len + interval - 1) // interval) * interval
        slots = torch.arange(self.capacity, device=memory.device)
        self.masks = slots[None, :] <= slots[:, None]
        super().__init__(owner, memory)

    def _launch(self, name, blocks, threads, tensors, *scalars):
        # All temporary tensors are allocated on the capture stream. Persistent
        # buffers are owned by the graph or the decoder throughout its lifetime.
        if not all(t.is_contiguous() and t.device == self.tokens.device
                   for t in tensors):
            raise ValueError(f'{name} needs contiguous tensors on one CUDA device')
        params = [_ptr(t.data_ptr()) for t in tensors] + list(scalars)
        args = (_ptr * len(params))(*(C.addressof(x) for x in params))
        _check(
            self.driver.cuLaunchKernel(self.functions[name], blocks, 1, 1, threads, 1,
                                       1, 0,
                                       torch.cuda.current_stream().cuda_stream, args,
                                       None), name)

    def _norm(self, layer, x):
        if self.mode == 'strict':
            return layer(x)
        output = torch.empty_like(x)
        self._launch('ar_rms384', self.batch, 128, (x, layer.weight, output),
                     C.c_float(layer.eps))
        return output

    def _block(self):
        d, b, capacity = self.d, self.batch, self.capacity
        for _ in range(self.interval):
            x = self.cache.new_empty((b, 1, 384))
            self._launch('ar_embedding', b, 128,
                         (self.tokens, self.pos, d.embedding.weight, x), _i(capacity))
            mask = self.masks.index_select(0, self.pos).view(1, 1, 1, capacity)
            for layer, kv, cache in self.layers:
                attn = layer.self_attn
                qkv = attn.qkv(self._norm(layer.norm1, x))
                q = x.new_empty((b, 12, 1, 32))
                self._launch('ar_rotary_store', b,
                             192, (qkv, self.pos, self.cos, self.sin, cache, q),
                             _i(capacity))
                mixed = F.scaled_dot_product_attention(q,
                                                       cache[0],
                                                       cache[1],
                                                       attn_mask=mask)
                x = x + attn.out_proj(mixed.transpose(1, 2).reshape(b, 1, 384))
                x = x + layer.cross_attn(self._norm(layer.norm2, x), kv)
                x = x + layer.ffn(self._norm(layer.norm3, x))
            logits = d.tgt_word_prj(self._norm(d.norm_out, x)[:, -1])
            best, ids = _top1(logits, self.cuda_top1)
            self._launch('ar_commit', 1, 32, (ids, best, self.tokens, self.scores,
                                              self.first, self.pos, self.length), _i(b),
                         _i(capacity), _i(d.eos))


class OptimizedARDecoder(StaticARDecoder):
    """Drop-in graph decoder for the pinned FP32, 12-head OpenOCRv2 AR model.

    With cuda_graph=False, forward uses the unmodified static-cache eager path.
    check_interval sets the number of tokens per device-to-host stop check.
    """

    def __init__(self,
                 rec,
                 check_interval=4,
                 *,
                 cuda_top1=False,
                 cuda_graph=True,
                 graph_cache_size=1,
                 mode='strict'):
        super().__init__(rec,
                         check_interval,
                         cuda_top1=cuda_top1,
                         cuda_graph=cuda_graph,
                         graph_cache_size=graph_cache_size)
        if mode not in ('strict', 'fused'):
            raise ValueError("Choose 'strict' or 'fused'")
        self.mode = mode
        d = self.decoder
        if (self.heads, self.dim, d.d_model) != (12, 32, 384):
            raise ValueError('Expected 12 heads of size 32')
        if not (0 <= d.bos < d.embedding.num_embeddings and
                d.tgt_word_prj.out_features <= d.embedding.num_embeddings and
                d.embedding.embedding_dim == 384 and
                all(layer.self_attn.qkv.out_features == 1152 for layer in d.decoder)):
            raise ValueError('Incompatible embedding or QKV projection')

    def _replay(self, memory):
        if not memory.is_cuda or torch.is_autocast_enabled(
                'cuda') or memory.dtype != torch.float32:
            raise ValueError(
                'Use CUDA FP32 without autocast for the optimized AR graph')
        if not 1 <= memory.size(0) <= 32 or not 1 <= self.decoder.max_len <= 4096:
            raise ValueError('Expected batch 1..32 and max_len 1..4096')
        with self._lock, torch.cuda.device(memory.device):
            stream = torch.cuda.current_stream()
            key = (memory.shape, memory.device, stream.cuda_stream, self.mode,
                   self.check_interval, self.cuda_top1, self.decoder.max_len,
                   tuple(p.data_ptr() for p in self.decoder.parameters()))
            if key in self._graphs:
                self._graphs.move_to_end(key)
            else:
                if any(p.dtype != torch.float32 or p.device != memory.device
                       for p in self.decoder.parameters()):
                    raise ValueError(
                        'All decoder weights must be FP32 on the memory device')
                while len(self._graphs) >= self.graph_cache_size:
                    self._graphs.popitem(last=False)
                self._graphs[key] = _OptimizedGraph(self, memory)
                self.captures += 1
            return self._graphs[key].run(memory)
