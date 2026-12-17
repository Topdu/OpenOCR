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


class CTCHead(nn.Module):
    """Linear projection to the CTC vocabulary (checkpoint name: ``decoder.fc``).

    Returns probabilities: the frozen pipeline reads these with ``argmax``, and
    a softmax before the argmax does not change the winner but does keep the
    reported confidence comparable to the reference implementation.
    """

    def __init__(self, in_channels=384, out_channels=19685):
        super().__init__()
        self.fc = nn.Linear(in_channels, out_channels)
        self.out_channels = out_channels

    def forward(self, features):
        return torch.softmax(self.fc(features), dim=2)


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


class CTCRecognizer(RecognizerBase):
    """Encoder plus a linear CTC head; greedy collapse happens in the caller."""

    def __init__(self, config):
        super().__init__(config)
        decoder = dict(self._decoder_config)
        decoder.pop('name', None)
        self.decoder = CTCHead(self.encoder.out_channels, decoder.pop('out_channels'))
        self.out_channels = self.decoder.out_channels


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


def decode_ctc(tokens, probabilities, characters):
    """Greedy CTC collapse. ``tokens``/``probabilities`` are [B, T] arrays."""
    texts, scores = [], []
    for row, values in zip(tokens, probabilities):
        row = np.asarray(row)
        keep = row != 0
        keep[1:] &= row[1:] != row[:-1]
        texts.append(''.join(characters[int(t)] for t in row[keep]))
        scores.append(float(np.asarray(values)[keep].mean()) if keep.any() else 0.0)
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


class OpenOCRv2RecCTCModel(OpenOCRv2RecModel):
    """Recognition model with a linear CTC head (greedy collapse, no generation)."""

    variant = 'ctc'

    def __init__(self, config):
        if config.variant != 'ctc':
            raise ValueError(f"{type(self).__name__} requires variant='ctc', "
                             f'config says {config.variant!r}')
        super().__init__(config, CTCRecognizer(config.architecture))

    def recognize(self, crops, batch_size=32, micro_batch_size=8):
        """Recognise BGR crops; returns ``[(text, confidence), ...]``.

        Crops are resized and padded within a *logical* batch of ``batch_size``
        and executed in ``micro_batch_size`` chunks.  The frozen pipeline works
        this way because padding decides the attention length: re-bucketing into
        smaller padded groups changes predictions.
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
                        selected, token_ids = self(pixel_values=chunk).max(dim=-1)
                    texts, scores = decode_ctc(token_ids.cpu().numpy(),
                                               selected.cpu().numpy(), self.characters)
                except Exception:  # noqa: BLE001 - one bad crop must not fail the page
                    for index in indices[start:end]:
                        out[index] = ('', float('nan'))
                    continue
                for index, text, score in zip(indices[start:end], texts, scores):
                    out[index] = (_clean(text, score), score)
        return out
