"""OpenOCRv2 autoregressive recognition in NumPy and CPU BLAS.

Adapted from Yesianrohn/OpenOCRv2 revision 8737eab03a270d2707c0b8ae7ad62b21b55650c7
and the OpenOCRv2-TensorRT INT8/INT4 storage codecs under Apache-2.0.
Packed matrices are expanded once on load. All arithmetic is FP32.
"""

import numpy as np

_I8 = '__ar_int8_v1__.'
_I4 = '__ar_int4_v1__.'


def _matrix(state, name):
    """Restore one linear weight without retaining a second unpacked state dict."""
    if name in state:
        return np.ascontiguousarray(state[name], dtype=np.float32)
    if _I8 + 'values.' + name in state:
        rows = state[_I8 + 'values.' + name]
        scales = state[_I8 + 'scales.' + name]
        if (rows.ndim != 2 or rows.dtype != np.int8 or scales.shape != (len(rows), ) or
                scales.dtype != np.float32 or not np.isfinite(scales).all() or
                (scales <= 0).any()):
            raise ValueError(f'Invalid INT8 decoder parameters for {name}')
        return rows * scales[:, None]
    data = state[_I4 + 'packed.' + name]
    scales = state[_I4 + 'scales.' + name]
    cols, group = map(int, state[_I4 + 'shape.' + name])
    if (data.ndim != 2 or data.dtype != np.uint8 or not 1 <= group <= cols or
            data.shape[1] != (cols + 1) // 2 or
            scales.dtype not in (np.float16, np.float32) or
            scales.shape != (len(data), (cols + group - 1) // group) or
            not np.isfinite(scales).all() or (scales <= 0).any() or (cols % 2 and (data[:, -1] >> 4).any())):
        raise ValueError(f'Invalid INT4 decoder parameters for {name}')
    # Decode in row chunks to bound temporary allocations for large vocabularies.
    out = np.empty((len(data), cols), np.float32)
    lut = np.array([*range(8), *range(-8, 0)], np.float32)
    for i in range(0, len(data), 1024):
        packed = data[i:i + 1024]
        rows = out[i:i + 1024]
        rows[:, ::2] = lut[packed & 15]
        rows[:, 1::2] = lut[packed[:, :cols // 2] >> 4]
        if (rows == -8).any():
            raise ValueError(f'Invalid symmetric INT4 value for {name}')
        group_scales = scales[i:i + 1024].astype(np.float32)
        if cols % group:
            rows *= group_scales.repeat(group, axis=1)[:, :cols]
        else:
            rows.reshape(len(rows), -1, group)[:] *= group_scales[:, :, None]
    return out


def _norm(x, weight):
    return (x / np.sqrt((x * x).mean(-1, keepdims=True) + np.float32(1e-6))) * weight


def _attention(query, key, value):
    # One query per head per step. No materialized [B,H,T,T] score matrix.
    scores = np.einsum('bhd,bhtd->bht', query, key)
    scores *= np.float32(query.shape[-1] ** -0.5)
    scores -= scores.max(-1, keepdims=True)
    np.exp(scores, out=scores)
    scores /= scores.sum(-1, keepdims=True)
    return np.einsum('bht,bhtd->bhd', scores, value).reshape(len(query), -1)


def _rotate(qk, cos, sin):
    even, odd = qk[..., ::2], qk[..., 1::2]
    out = np.empty_like(qk)
    out[..., ::2] = even * cos - odd * sin
    out[..., 1::2] = even * sin + odd * cos
    return out[:, 0], out[:, 1]


class _Layer:

    def __init__(self, state, index, heads, dim):
        self.heads, self.size = heads, dim // heads
        prefix = f'decoder.{index}.'

        def weight(name):
            return _matrix(state, prefix + name + '.weight')

        self.n1, self.n2, self.n3 = (weight(f'norm{i}') for i in (1, 2, 3))
        self.qkv = weight('self_attn.qkv').T
        self.proj = weight('self_attn.out_proj').T
        self.q = weight('cross_attn.q').T
        self.kv = weight('cross_attn.kv').T
        self.cross = weight('cross_attn.out_proj').T
        self.up = np.concatenate((weight('ffn.w1'), weight('ffn.w3')), axis=0).T
        self.down = weight('ffn.w2').T

    def project(self, memory):
        b, n, d = memory.shape
        kv = memory.reshape(-1, d) @ self.kv
        return kv.reshape(b, n, 2, self.heads, self.size).transpose(2, 0, 3, 1, 4)

    def step(self, x, cross_kv, cache, step, cos, sin):
        b = len(x)
        qkv = (_norm(x, self.n1) @ self.qkv).reshape(b, 3, self.heads, self.size)
        q, k = _rotate(qkv[:, :2], cos, sin)
        cache[0, :b, :, step] = k
        cache[1, :b, :, step] = qkv[:, 2]
        attention = _attention(q, *cache[:, :b, :, :step + 1])
        x = x + attention @ self.proj
        q = (_norm(x, self.n2) @ self.q).reshape(b, self.heads, self.size)
        x = x + _attention(q, *cross_kv) @ self.cross
        pair = _norm(x, self.n3) @ self.up
        gate, up = np.split(pair, 2, axis=-1)
        sigmoid = np.exp(-np.clip(gate, -80, 80))
        return x + ((gate / (1 + sigmoid)) * up) @ self.down


class ARDecoder:
    """Greedy OpenOCRv2 decoder with projected cross K/V and per-batch self K/V."""

    def __init__(self, config, tensors, characters):
        self.characters = characters
        self.embedding = _matrix(tensors, 'embedding.weight')
        self.vocab = _matrix(tensors, 'tgt_word_prj.weight').T
        self.out_norm = _matrix(tensors, 'norm_out.weight')
        self.bos = len(characters) - 2
        self.limit = max(200, int(config['max_len']))
        self.heads = int(config['nhead'])
        self.dim = self.embedding.shape[1]
        if (config['out_channels'] != len(characters) or
                len(self.embedding) != len(characters) or
                self.vocab.shape != (self.dim, self.bos) or self.dim % (2 * self.heads)):
            raise ValueError(
                'AR decoder weights do not match the vocabulary or attention geometry')
        self.size = self.dim // self.heads
        self.layers = [
            _Layer(tensors, index, self.heads, self.dim)
            for index in range(int(config['num_decoder_layers']))
        ]
        frequencies = 1 / (np.float32(10000) **
                           (np.arange(0, self.size, 2, dtype=np.float32) / self.size))
        angles = np.arange(self.limit, dtype=np.float32)[:, None] * frequencies
        self.cos, self.sin = np.cos(angles), np.sin(angles)

    def __call__(self, memory):
        memory = np.ascontiguousarray(memory, dtype=np.float32)
        if memory.ndim != 3 or memory.shape[2] != self.dim or not memory.shape[1]:
            raise ValueError(
                f'Expected AR memory [B,N,{self.dim}], received {memory.shape}')
        batch = len(memory)
        if not batch:
            return []
        projected = [layer.project(memory) for layer in self.layers]
        cache = np.empty(
            (len(self.layers), 2, batch, self.heads, self.limit, self.size), np.float32)
        rows = np.arange(batch)
        previous = np.full(batch, self.bos, dtype=np.int64)
        pieces = [[] for _ in range(batch)]
        confidence = np.zeros(batch, dtype=np.float64)
        for step in range(self.limit):
            x = self.embedding[previous]
            for layer, kv, past in zip(self.layers, projected, cache):
                x = layer.step(x, kv, past, step, self.cos[step], self.sin[step])
            logits = _norm(x, self.out_norm) @ self.vocab
            ids = np.argmax(logits, axis=1)
            best = logits[np.arange(len(ids)), ids]
            if not np.isfinite(best).all():
                raise ValueError('Nonfinite AR decoder scores')
            keep = np.flatnonzero(ids)
            if not len(keep):
                break
            logits -= best[:, None]
            np.exp(logits, out=logits)
            scores = 1.0 / logits.sum(axis=1)
            for position in keep:
                row = rows[position]
                pieces[row].append(self.characters[ids[position]])
                confidence[row] += scores[position]
            # Compact finished sequences out of subsequent projections. Move
            # only the initialized prefix of the self-attention cache.
            if len(keep) < len(rows):
                cache[:, :, :len(keep), :, :step + 1] = cache[:, :, keep, :, :step + 1]
                projected = [kv[:, keep] for kv in projected]
                rows = rows[keep]
                previous = ids[keep]
            else:
                previous = ids
        return [(''.join(chars), float(score / len(chars)) if chars else float('nan'))
                for chars, score in zip(pieces, confidence)]
