import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import PretrainedConfig
from transformers import PreTrainedModel
from PIL import Image


class ConvBNLayer(nn.Module):
    """Conv + BatchNorm + activation (the encoder stem and subsampling unit)."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=0,
        bias=False,
        groups=1,
        act=nn.GELU,
    ):
        super().__init__()
        self.conv = nn.Conv2d(in_channels,
                              out_channels,
                              kernel_size,
                              stride,
                              padding,
                              groups=groups,
                              bias=bias)
        self.norm = nn.BatchNorm2d(out_channels)
        self.act = act()

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class LastStage(nn.Module):
    """Height pooling plus the projection to the decoder's input width."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.last_conv = nn.Linear(in_channels, out_channels, bias=False)
        self.hardswish = nn.Hardswish()

    def forward(self, x, sz):
        x = x.reshape(-1, sz[0], sz[1], x.shape[-1]).mean(1)
        return self.hardswish(self.last_conv(x))


class RMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


class SwiGLU(nn.Module):
    """Gated feed-forward: ``w2(silu(w1(x)) * w3(x))``, no biases."""

    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x):
        return self.w2(torch.nn.functional.silu(self.w1(x)) * self.w3(x))


def rotate_interleaved(x, cos, sin):
    """RoPE rotation on interleaved pairs; ``cos``/``sin`` broadcast over heads."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


def build_rope_1d(head_dim, positions, device, dtype=torch.float32, base=10000.0):
    """1D RoPE angles for absolute positions; returns ``cos``/``sin`` [T, head_dim // 2]."""
    if not torch.is_tensor(positions):
        positions = torch.tensor([positions], device=device)
    inv_freq = 1.0 / (base ** (
        torch.arange(0, head_dim, 2, device=device, dtype=dtype) / head_dim))
    angles = positions.to(dtype)[:, None] * inv_freq[None, :]
    return angles.cos(), angles.sin()


def build_rope_2d(head_dim, height, width, device, dtype=torch.float32):
    """2D RoPE angles for a height-major flattened grid.

    The head dimension splits in two: the first half of the rotation
    frequencies encodes the row index, the second half the column index.
    """
    half = head_dim // 2
    inv_freq = 1.0 / (10000.0 **
                      (torch.arange(0, half, 2, device=device, dtype=dtype) / half))
    rows = torch.arange(height, device=device, dtype=dtype)[:, None] * inv_freq
    cols = torch.arange(width, device=device, dtype=dtype)[:, None] * inv_freq
    angles = torch.cat([rows.repeat_interleave(width, dim=0),
                        cols.repeat(height, 1)],
                       dim=1)
    return angles.cos(), angles.sin()


DEFAULT_MIXER = [['Conv'] * 6, ['Conv', 'Conv'] + ['Global'] * 4, ['Global'] * 6]


class ConvNeXtBlock(nn.Module):
    """7x7 depthwise conv then a pointwise MLP, on ``[B, C, H, W]``."""

    def __init__(self, dim, kernel_size=7, mlp_ratio=4):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size, 1, kernel_size // 2, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.pw1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.pw2 = nn.Linear(hidden, dim)

    def forward(self, x):
        y = self.dwconv(x).permute(0, 2, 3, 1)  # B H W C
        y = self.pw2(self.act(self.pw1(self.norm(y))))
        return x + y.permute(0, 3, 1, 2)


class AttentionBlock(nn.Module):
    """Pre-norm attention with 2D RoPE, RMSNorm and SwiGLU, on ``[B, C, H, W]``.

    Attention runs on the height-major flattened sequence so a block mixes
    across the whole text line rather than a local window.
    """

    def __init__(self, dim, num_heads, mlp_ratio=2.67, qkv_bias=True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        if self.head_dim * num_heads != dim:
            raise ValueError(f'dim {dim} is not divisible by {num_heads} heads')
        if self.head_dim % 4:
            raise ValueError('head_dim must be divisible by 4 for 2D RoPE')
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = RMSNorm(dim)
        # Hidden width is rounded to a multiple of 64, as in training.
        self.mlp = SwiGLU(dim, max(64, int(dim * mlp_ratio) // 64 * 64))

    def forward(self, x):
        batch, channels, height, width = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # B N C, height-major
        qkv = self.qkv(self.norm1(tokens)).reshape(batch, -1, 3, self.num_heads,
                                                   self.head_dim).permute(
                                                       2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        cos, sin = build_rope_2d(self.head_dim, height, width, x.device, q.dtype)
        cos, sin = cos.to(q.dtype)[None, None], sin.to(q.dtype)[None, None]
        q = rotate_interleaved(q, cos, sin)
        k = rotate_interleaved(k, cos, sin)
        mixed = F.scaled_dot_product_attention(q, k, v)
        tokens = tokens + self.proj(mixed.transpose(1, 2).reshape(batch, -1, channels))
        tokens = tokens + self.mlp(self.norm2(tokens))
        return tokens.transpose(1, 2).reshape(batch, channels, height, width)


class StageDownsample(nn.Module):
    """Strided 3x3 conv plus RMSNorm; keeps the feature map 4-D."""

    def __init__(self, in_channels, out_channels, stride=(2, 1)):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1)
        self.norm = RMSNorm(out_channels)

    def forward(self, x):
        x = self.conv(x)
        _, height, width = x.shape[1:]
        y = self.norm(x.permute(0, 2, 3, 1))
        return y.permute(0, 3, 1, 2).contiguous(), [height, width]


class EncoderStage(nn.Module):
    """One stage: ``depth`` blocks, each convolution or global attention."""

    def __init__(
        self,
        dim,
        out_dim,
        depth,
        mixer,
        kernel_sizes,
        sub_k,
        num_heads,
        mlp_ratio,
        attn_mlp_ratio,
        qkv_bias,
        downsample,
    ):
        super().__init__()
        self.blocks = nn.ModuleList()
        for index in range(depth):
            if mixer[index] == 'Conv':
                self.blocks.append(
                    ConvNeXtBlock(dim,
                                  kernel_size=kernel_sizes[index],
                                  mlp_ratio=mlp_ratio))
            else:
                self.blocks.append(
                    AttentionBlock(dim,
                                   num_heads,
                                   mlp_ratio=attn_mlp_ratio,
                                   qkv_bias=qkv_bias))
        self.downsample = StageDownsample(dim, out_dim, sub_k) if downsample else None

    def forward(self, x, sz):
        for block in self.blocks:
            x = block(x)
        if self.downsample is not None:
            x, sz = self.downsample(x)
        return x, sz


class RecognitionEncoder(nn.Module):
    """Recognition encoder producing ``[B, T, C]`` token features.

    Both recognisers share this encoder; ``last_stage`` decides whether the
    features pass through :class:`LastStage` (pooling height and projecting to
    the CTC width) or go straight to the autoregressive decoder.
    """

    def __init__(
            self,
            in_channels=3,
            out_channels=256,
            dims=(128, 256, 384),
            depths=(6, 6, 6),
            mixer=None,
            num_heads=(4, 8, 12),
            sub_k=((1, 1), (2, 1), (-1, -1)),
            kernel_sizes=None,
            mlp_ratio=4,
            attn_mlp_ratio=2.67,
            qkv_bias=True,
            last_stage=True,
            **kwargs,  # config keys that only mattered while training
    ):
        super().__init__()
        mixer = mixer if mixer is not None else DEFAULT_MIXER
        kernel_sizes = kernel_sizes or [[7] * len(stage) for stage in mixer]
        stages = len(depths)

        # Two stride-2 conv layers take the input to 1/4 resolution.  Laid out
        # as ConvBNLayer units because the checkpoint names them
        # ``pope.0.conv.weight`` / ``pope.0.norm.weight``.
        self.pope = nn.Sequential(
            ConvBNLayer(in_channels, dims[0] // 2, 3, stride=2, padding=1),
            ConvBNLayer(dims[0] // 2, dims[0], 3, stride=2, padding=1),
        )

        self.stages = nn.ModuleList(
            EncoderStage(
                dim=dims[index],
                out_dim=dims[index + 1] if index < stages - 1 else 0,
                depth=depths[index],
                mixer=mixer[index],
                kernel_sizes=(kernel_sizes[index] if len(kernel_sizes[index]) ==
                              len(mixer[index]) else [7] * len(mixer[index])),
                sub_k=sub_k[index],
                num_heads=num_heads[index],
                mlp_ratio=mlp_ratio,
                attn_mlp_ratio=attn_mlp_ratio,
                qkv_bias=qkv_bias,
                downsample=index != stages - 1,
            ) for index in range(stages))

        self.out_channels = dims[-1]
        self.last_stage_layer = None
        if last_stage:
            self.out_channels = out_channels
            self.last_stage_layer = LastStage(dims[-1], out_channels)

    def forward(self, x):
        height, width = x.shape[2:]
        x = self.pope(x)
        sz = [height // 4, width // 4]
        for stage in self.stages:
            x, sz = stage(x, sz)
        if self.last_stage_layer is not None:
            # Height pooling keeps the width axis: one feature per column.
            return self.last_stage_layer(x.flatten(2).transpose(1, 2), sz)
        return x.flatten(2).transpose(1, 2)


class SelfAttention(nn.Module):
    """Fused-QKV self-attention with RoPE and an incremental KV cache."""

    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        if self.head_dim * num_heads != dim:
            raise ValueError(f'dim {dim} is not divisible by {num_heads} heads')
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x, cos, sin, kv_cache, causal=False):
        batch, length, dim = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.num_heads,
                                  self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        cos, sin = cos.to(q.dtype)[None, None], sin.to(q.dtype)[None, None]
        q = rotate_interleaved(q, cos, sin)
        k = rotate_interleaved(k, cos, sin)
        if kv_cache[0] is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        mixed = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        return self.out_proj(mixed.transpose(1, 2).reshape(batch, length, dim)), k, v


class CrossAttention(nn.Module):
    """Cross-attention on precomputed memory K/V (projected once per image)."""

    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.kv = nn.Linear(dim, dim * 2, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def project_kv(self, memory):
        """``[B, N, D]`` memory -> ``(k, v)``, each ``[B, heads, N, head_dim]``."""
        batch, length, _ = memory.shape
        return self.kv(memory).reshape(batch, length, 2, self.num_heads,
                                       self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)

    def forward(self, x, memory_kv):
        batch, length, dim = x.shape
        q = self.q(x).reshape(batch, length, self.num_heads, self.head_dim)
        mixed = F.scaled_dot_product_attention(q.transpose(1, 2), *memory_kv)
        return self.out_proj(mixed.transpose(1, 2).reshape(batch, length, dim))


class DecoderBlock(nn.Module):
    """Pre-norm block: RoPE self-attention, cross-attention, SwiGLU feed-forward."""

    def __init__(self, d_model, nhead, mlp_ratio=2.67):
        super().__init__()
        self.self_attn = SelfAttention(d_model, nhead)
        self.norm1 = RMSNorm(d_model)
        self.cross_attn = CrossAttention(d_model, nhead)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, max(64, int(d_model * mlp_ratio) // 64 * 64))
        self.norm3 = RMSNorm(d_model)

    def step(self, x, memory_kv, kv_cache, position):
        """One token forward; ``kv_cache`` is updated in place."""
        cos, sin = build_rope_1d(self.self_attn.head_dim, position, x.device, x.dtype)
        attention, k, v = self.self_attn(self.norm1(x), cos, sin, kv_cache)
        kv_cache[0], kv_cache[1] = k, v
        x = x + attention
        x = x + self.cross_attn(self.norm2(x), memory_kv)
        return x + self.ffn(self.norm3(x))


class AutoregressiveDecoder(nn.Module):
    """Greedy decoder over the encoder's token features.

    Reserved token ids: ``0 = </s>``, ``out_channels - 2 = <s>``,
    ``out_channels - 1 = <pad>``.  The projection emits ``out_channels - 2``
    classes, so ``<s>`` never appears in the output.
    """

    def __init__(
            self,
            in_channels,
            out_channels,
            nhead=None,
            num_decoder_layers=2,
            max_len=25,
            mlp_ratio=2.67,
            **kwargs,  # training-only keys (beam_size, num_encoder_layers, ...)
    ):
        super().__init__()
        self.out_channels = out_channels
        self.ignore_index = out_channels - 1
        self.bos = out_channels - 2
        self.eos = 0
        # The training cap of 100 truncates long lines: in a 3544-page audit
        # 598 boxes ended at exactly 100 characters.  Generation still stops at
        # ``</s>``, so a higher cap costs only the preallocated buffer.
        self.max_len = max(int(max_len), 200)
        d_model = self.d_model = in_channels
        nhead = nhead if nhead is not None else d_model // 64

        self.embedding = nn.Embedding(out_channels, d_model, padding_idx=0)
        self.decoder = nn.ModuleList(
            DecoderBlock(d_model, nhead, mlp_ratio) for _ in range(num_decoder_layers))
        self.norm_out = RMSNorm(d_model)
        self.tgt_word_prj = nn.Linear(d_model, out_channels - 2, bias=False)

    def forward(self, memory, *, return_token_scores=False):
        batch, device = memory.shape[0], memory.device
        memory_kv = [layer.cross_attn.project_kv(memory) for layer in self.decoder]

        limit = self.max_len
        tokens = torch.full((batch, limit + 1),
                            self.ignore_index,
                            dtype=torch.int64,
                            device=device)
        tokens[:, 0] = self.bos
        kv_caches = [[None, None] for _ in self.decoder]
        finished = torch.zeros(batch, dtype=torch.bool, device=device)

        steps = []
        with torch.no_grad():
            for step in range(limit):
                x = self.embedding(tokens[:, step:step + 1])  # B 1 D
                for index, layer in enumerate(self.decoder):
                    x = layer.step(x, memory_kv[index], kv_caches[index], position=step)
                probabilities = F.softmax(self.tgt_word_prj(self.norm_out(x)[:, -1]),
                                          dim=-1)
                next_token = probabilities.argmax(-1)
                tokens[:, step + 1] = next_token
                steps.append(
                    probabilities.gather(1, next_token[:, None]).
                    squeeze(1) if return_token_scores else probabilities)
                # Stop once every sequence has emitted its end token.
                finished |= next_token == self.eos
                if finished.all():
                    break

        scores = torch.stack(steps, dim=1)
        if return_token_scores:
            return tokens[:, 1:1 + len(steps)], scores
        return scores


class RecognizerBase(nn.Module):
    """Builds the encoder shared by both variants.

    Accepts either the full training config (``{"Architecture": ...}``) or the
    bare ``Architecture`` block that ships in ``config.json``.
    """

    def __init__(self, config):
        super().__init__()
        arch = config['Architecture'] if 'Architecture' in config else config
        encoder = dict(arch['Encoder'])
        encoder.pop('name', None)
        self.encoder = RecognitionEncoder(in_channels=arch.get('in_channels', 3),
                                          **encoder)
        self._decoder_config = dict(arch['Decoder'])

    def forward(self, x):
        return self.decoder(self.encoder(x))


class ARRecognizer(RecognizerBase):
    """Encoder plus the autoregressive decoder (RoPE + KV cache, greedy loop)."""

    def __init__(self, config):
        super().__init__(config)
        decoder = dict(self._decoder_config)
        decoder.pop('name', None)
        out_channels = decoder.pop('out_channels')
        self.decoder = AutoregressiveDecoder(
            in_channels=self.encoder.out_channels,
            out_channels=out_channels,
            **decoder,
        )
        self.out_channels = out_channels

    def forward(self, x, *, return_token_scores=False):
        return self.decoder(self.encoder(x), return_token_scores=return_token_scores)


def _collapse_repeats(text, min_run=4, max_period=3, min_total=8):
    """
    Autoregressive decoding sometimes never emits ``</s>`` and repeats a short
    unit to the length cap.  The model is *confident* while doing it (only 15%
    of these boxes score below 0.5), so confidence cannot detect them; the
    pattern can.
    """
    length = len(text)
    if length < min_run:
        return text
    best = None
    for period in range(1, max_period + 1):
        if length < period * min_run:
            continue
        unit = text[-period:]
        count, pos = 0, length
        while pos - period >= 0 and text[pos - period:pos] == unit:
            count += 1
            pos -= period
        if count >= min_run and count * period >= min_total \
                and count * period >= 0.6 * length:
            if best is None or count * period > best[2]:
                best = (pos, unit, count * period)
    if best is None:
        return text
    pos, unit, _run = best
    return text[:pos] + unit


def _junk(text, score):
    """True for output that should not become a label.

    Empty or collapsed-to-nothing text always goes.  A run of bare symbols is
    dropped only when the model is unsure -- a confident ``(c)`` or ``#1`` is
    real content.
    """
    stripped = text.strip()
    if not stripped:
        return True
    if score is not None and not np.isnan(score) and score < 0.5:
        if not any(character.isalnum() for character in stripped):
            return True
    return False


def _clean(raw, score):
    """Fold degenerate loops and drop output that cannot be a label.

    Folding keeps the content: dropping a box loses a line the annotator cannot
    recover, whereas a folded one they can fix.  Only a loop that collapses to a
    single character (``****`` -> ``*``) is thrown away, and a bare symbol run is
    dropped only when the model is unsure.
    """
    collapsed = _collapse_repeats(raw)
    text = collapsed.strip()
    if collapsed != raw and len(text) < 2:
        return ''
    return '' if _junk(collapsed, score) else collapsed


def decode_ar(tokens, probabilities, characters):
    """Greedy AR decode: stop at ``</s>`` (id 0), drop ``<s>``/``<pad>``.

    ``characters`` is the AR vocabulary, whose reserved ids are
    ``0 = </s>``, ``n-2 = <s>`` and ``n-1 = <pad>``.
    """
    texts, scores = [], []
    last = len(characters) - 2
    for row, values in zip(tokens, probabilities):
        chars, picked = [], []
        for token, value in zip(row, values):
            token = int(token)
            if token == 0:
                break
            if 0 < token < last:
                chars.append(characters[token])
                picked.append(float(value))
        raw = ''.join(chars)
        # The frozen pipeline reports NaN for an empty AR result; keep that.
        scores.append(float(np.mean(picked)) if picked else float('nan'))
        texts.append(raw)
    return texts, scores


RECOGNITION_PREPROCESS = {
    'base_shape': [[64, 64], [96, 48], [112, 40], [128, 32]],
    'base_h': 32,
    'ceil': False,
    'max_ratio': 20,
}


def recognition_shape(image, config=None):
    """Pick the ladder size for one crop (h, w)."""
    config = RECOGNITION_PREPROCESS if config is None else config
    width, height = image.size
    ratio = ((int(width / height) +
              1) if config.get('ceil', False) else max(1, round(width / height)))
    ratio = min(ratio, config['max_ratio'])
    if ratio <= len(config['base_shape']):
        # The ladder stores (width, height) pairs, e.g. [128, 32].
        width, height = config['base_shape'][ratio - 1]
    else:
        width, height = config['base_h'] * ratio, config['base_h']
    return height, width


def recognition_batches(crops, config=None, batch_size=32):
    config = RECOGNITION_PREPROCESS if config is None else config
    images = []
    for crop in crops:
        if min(crop.shape[:2]) < 2:
            crop = np.full((4, 4, 3), 255, np.uint8)
        images.append(Image.fromarray(crop[:, :, ::-1]))

    groups = {}
    for index, image in enumerate(images):
        groups.setdefault(recognition_shape(image, config), []).append(index)

    for shape in sorted(groups):
        group = groups[shape]
        height, width = shape
        for start in range(0, len(group), batch_size):
            indices = group[start:start + batch_size]
            batch = np.empty((len(indices), 3, height, width), np.float32)
            for position, index in enumerate(indices):
                resized = images[index].resize((width, height), Image.BICUBIC)
                tensor = np.array(resized, dtype=np.uint8,
                                  copy=True).transpose(2, 0, 1).astype(np.float32)
                tensor /= np.float32(255)
                tensor -= np.float32(0.5)
                tensor /= np.float32(0.5)
                batch[position] = tensor
            yield indices, batch


CTC_PREPROCESS_DEFAULTS = {
    'base_shape': [[64, 64], [96, 48], [112, 40], [128, 32]],
    'base_h': 32,
    'ceil': False,
    'max_ratio': 20,
}


class OpenOCRv2RecConfig(PretrainedConfig):
    """Configuration for the OpenOCRv2 recognizers (``OpenOCRv2_Rec_CTC``/``_AR``).

    ``variant`` is ``ctc`` or ``ar``.  ``architecture`` mirrors the ``Architecture``
    block of the original training YAML, minus the vocabulary size.
    """

    model_type = 'openocrv2_rec'

    def __init__(
        self,
        variant='ctc',
        architecture=None,
        vocab_size=19685,
        max_text_length=100,
        preprocess=None,
        characters=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if variant not in ('ctc', 'ar'):
            raise ValueError(f"variant must be 'ctc' or 'ar', got {variant!r}")
        self.variant = variant
        self.architecture = architecture or {}
        self.vocab_size = vocab_size
        self.max_text_length = max_text_length
        self.preprocess = preprocess or dict(CTC_PREPROCESS_DEFAULTS)
        # The decoding table lives in the config so a repository is complete on
        # its own; ``characters.json`` is kept as a human-readable copy.
        self.characters = list(characters) if characters is not None else None

    @property
    def preprocess_config(self):
        merged = dict(CTC_PREPROCESS_DEFAULTS)
        merged.update(self.preprocess or {})
        return merged


class OpenOCRv2RecModel(PreTrainedModel):
    """Shared surface for the two recognisers: the state dict and the alphabet."""

    config_class = OpenOCRv2RecConfig
    main_input_name = 'pixel_values'

    def __init__(self, config, model):
        super().__init__(config)
        self.model = model
        if getattr(config, 'characters', None):
            self.characters = config.characters
        self.post_init()

    def forward(self, pixel_values, **kwargs):
        return self.model(pixel_values)

    # -- tokenisation helpers ------------------------------------------------
    @property
    def characters(self):
        chars = getattr(self, '_characters', None)
        if chars is None:
            raise RuntimeError(
                'Character table not loaded. Use `from_pretrained` on a repository '
                'that ships characters.json, or set `model.characters = [...]`.')
        return chars

    @characters.setter
    def characters(self, value):
        self._characters = list(value)


class OpenOCRv2RecARModel(OpenOCRv2RecModel):
    """Recognition model with the autoregressive decoder (greedy, KV-cached)."""

    variant = 'ar'

    def __init__(self, config):
        if config.variant != 'ar':
            raise ValueError(f"{type(self).__name__} requires variant='ar', "
                             f'config says {config.variant!r}')
        super().__init__(config, ARRecognizer(config.architecture))

    def forward(self, pixel_values, return_token_scores=False, **kwargs):
        return self.model(pixel_values, return_token_scores=return_token_scores)

    def recognize(self, crops, batch_size=32, micro_batch_size=8):
        """Recognise BGR crops; returns ``[(text, confidence), ...]``.

        Same logical/micro batching contract as the CTC model; see there.
        """
        self.eval()
        device = next(self.parameters()).device
        out = [None] * len(crops)
        config = self.config.preprocess_config
        for indices, batch in recognition_batches(crops, config, batch_size):
            for start in range(0, len(indices), micro_batch_size):
                end = start + micro_batch_size
                chunk = torch.from_numpy(batch[start:end]).to(device)
                try:
                    with torch.no_grad():
                        token_ids, selected = self(pixel_values=chunk,
                                                   return_token_scores=True)
                    texts, scores = decode_ar(token_ids.cpu().numpy(),
                                              selected.cpu().numpy(), self.characters)
                except Exception:  # noqa: BLE001 - one bad crop must not fail the page
                    for index in indices[start:end]:
                        out[index] = ('', float('nan'))
                    continue
                for index, text, score in zip(indices[start:end], texts, scores):
                    out[index] = (_clean(text, score), score)
        return out
