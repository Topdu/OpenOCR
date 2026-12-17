"""RGB recognition batches and greedy decoding for OpenOCRv2.

Adapted from Yesianrohn/OpenOCRv2, revision 8737eab03a270d2707c0b8ae7ad62b21b55650c7
and OpenOCRv2-TensorRT. Licensed under Apache-2.0. This CPU implementation
computes CTC probabilities only for frames retained by greedy collapse.
"""

import numpy as np
from PIL import Image


def _clean(raw, score):
    """Apply the upstream repeated-suffix and low-confidence symbol filters."""
    best, text = 0, raw
    for period in (1, 2, 3):
        if len(raw) < 4 * period:
            continue
        end = len(raw)
        unit = raw[-period:]
        while end >= period and raw[end - period:end] == unit:
            end -= period
        length = len(raw) - end
        if length >= max(4 * period, 8, 0.6 * len(raw)) and length > best:
            best, text = length, raw[:end] + unit
    stripped = text.strip()
    if not stripped or (best and len(stripped) < 2):
        return ''
    if score < 0.5 and not any(char.isalnum() for char in stripped):
        return ''
    return text


def _ctc(output, characters):
    """Accept raw [B,T,V] logits or a pair of [B,T] IDs and probabilities."""
    if isinstance(output, dict) and 'top_id' in output:
        ids = np.asarray(output['top_id'])
        scores = np.asarray(output['top_score'], dtype=np.float32)
        if ids.ndim == 3 and ids.shape[-1] == 1:
            ids = ids[..., 0]
        if scores.ndim == 3 and scores.shape[-1] == 1:
            scores = scores[..., 0]
        if (ids.ndim != 2 or scores.shape != ids.shape or ids.dtype.kind not in 'iu' or
                np.any(ids < 0) or np.any(ids >= len(characters)) or
                not np.isfinite(scores).all()):
            raise ValueError('Invalid CTC top_id/top_score output')
        logits = None
    else:
        logits = np.asarray(output['logits'] if isinstance(output, dict) else output)
        if logits.ndim != 3 or logits.shape[2] != len(characters):
            raise ValueError(
                f'Expected [B,T,{len(characters)}] logits, received {logits.shape}')
        ids = logits.argmax(axis=-1)
        scores = np.take_along_axis(logits, ids[..., None],
                                    axis=-1)[..., 0].astype(np.float32)
        if not np.isfinite(scores).all():
            raise ValueError('Nonfinite CTC logits')

    keep = ids != 0
    keep[:, 1:] &= ids[:, 1:] != ids[:, :-1]
    if logits is not None:
        # argmax(softmax(x)) = argmax(x). The selected probability is
        # 1 / sum(exp(x - max(x))). Limit the transient buffer to 32 rows.
        rows, cols = np.nonzero(keep)
        for start in range(0, len(rows), 32):
            r, c = rows[start:start + 32], cols[start:start + 32]
            values = logits[r, c].astype(np.float32, copy=False)
            values -= scores[r, c, None]
            np.exp(values, out=values)
            scores[r, c] = 1.0 / values.sum(axis=1)
    result = []
    for row, prob, mask in zip(ids, scores, keep):
        text = ''.join(characters[i] for i in row[mask].tolist())
        score = float(prob[mask].mean()) if text else 0.0
        result.append((_clean(text, score), score))
    return result


class Recognizer:
    """Run a caller-supplied CPU encoder on compact, height-32 RGB batches."""

    def __init__(self, kind, run, meta, tensors, widths, batch_size=8, num_threads=4):
        if kind not in ('ctc', 'ar'):
            raise ValueError('kind must be ctc or ar')
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError('batch_size must be positive')
        self.widths = tuple(widths)
        if (len(self.widths) != 20 or tuple(sorted(self.widths)) != self.widths or
                any(w < 64 or w > 640 or w % 16 for w in self.widths)):
            raise ValueError(
                'Expected 20 ordered recognition widths in 64..640, aligned to 16')
        self.kind, self.run, self.batch_size = kind, run, batch_size
        self.characters = meta['characters']
        self.decoder = None
        if kind == 'ar':
            from .ar import ARDecoder
            from threadpoolctl import ThreadpoolController
            self.blas = ThreadpoolController()
            self.num_threads = num_threads
            self.decoder = ARDecoder(meta['decoder'], tensors, self.characters)

    def _batches(self, crops):
        buckets = {}
        for index, crop in enumerate(crops):
            if crop.ndim != 3 or crop.shape[2] != 3 or crop.dtype != np.uint8:
                raise ValueError('Recognition crops must be HWC uint8 RGB arrays')
            h, w = crop.shape[:2]
            ratio = 1 if min(h, w) < 2 else min(20, max(1, round(w / h)))
            buckets.setdefault(self.widths[ratio - 1], []).append(index)
        for width in sorted(buckets):
            group = buckets[width]
            for start in range(0, len(group), self.batch_size):
                indices = group[start:start + self.batch_size]
                batch = np.empty((len(indices), 3, 32, width), dtype=np.float32)
                for dst, index in zip(batch, indices):
                    crop = crops[index]
                    if min(crop.shape[:2]) < 2:
                        dst.fill(255)
                    else:
                        image = Image.fromarray(np.ascontiguousarray(crop))
                        dst[:] = np.asarray(
                            image.resize((width, 32),
                                         Image.Resampling.BICUBIC)).transpose(2, 0, 1)
                batch /= np.float32(255)
                batch -= np.float32(0.5)
                batch /= np.float32(0.5)
                yield indices, batch

    def __call__(self, crops):
        """Recognize a sequence of RGB arrays and return (text, score) in input order."""
        result = [None] * len(crops)
        for indices, batch in self._batches(crops):
            output = self.run(batch)
            if self.kind == 'ctc':
                rows = _ctc(output, self.characters)
            else:
                memory = output['memory'] if isinstance(output, dict) else output
                with self.blas.limit(limits=self.num_threads, user_api='blas'):
                    rows = [(_clean(text, score), score if np.isfinite(score) else 0.0)
                            for text, score in self.decoder(memory)]
            if len(rows) != len(indices):
                raise ValueError('Recognition backend returned the wrong batch size')
            for index, row in zip(indices, rows):
                result[index] = row
            del output
        return result
