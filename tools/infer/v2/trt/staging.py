"""Keep RGB order through warping. Pillow resizes match the reference byte path."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import groupby, islice

import numpy as np
from PIL import Image


def _crop(rgb, mod, rec, quad):
    # All three color channels use identical warp coefficients, so the pair
    # RGB -> BGR -> RGB can be elided. Keep original interpolation and rotation.
    crop = mod.get_rotate_crop_image(rgb, quad)
    if min(crop.shape[:2]) < 2:
        crop = np.full((4, 4, 3), 255, np.uint8)
    image = Image.fromarray(np.ascontiguousarray(crop))
    h, w = rec._source.recognition_shape(image, rec.config.preprocess_config)
    return np.asarray(image.resize((w, h), Image.BICUBIC))


def batches(images, batch_size):
    indexes = sorted(range(len(images)), key=lambda i: images[i].shape[:2])
    for shape, grouped in groupby(indexes, key=lambda i: images[i].shape[:2]):
        rows = list(grouped)
        for offset in range(0, len(rows), batch_size):
            ids = rows[offset:offset + batch_size]
            x = np.empty((len(ids), 3, *shape), dtype=np.float32)
            for j, i in enumerate(ids):
                x[j] = images[i].transpose(2, 0, 1)
            x /= np.float32(255)
            x -= np.float32(0.5)
            x /= np.float32(0.5)
            yield ids, x


def _combine(groups, batch_size):
    for (h, w), (ids, parts) in sorted(groups.items()):
        if len(parts) == 1:
            batch = parts[0]
        elif isinstance(parts[0], np.ndarray):
            batch = np.concatenate(parts)
        else:
            import torch
            batch = torch.cat(parts)
        for i in range(0, len(ids), batch_size):
            yield ids[i:i + batch_size], batch[i:i + batch_size]


class RGBPipeline:
    """Single caller; at most workers CPU warp/resize jobs at once."""

    def __init__(self, base, workers, cuda_crops=False):
        self.base = base
        self.det_model = base.det_model
        self.rec_model = base.rec_model
        self.cuda_crops = cuda_crops
        self.pool = ThreadPoolExecutor(
            max_workers=workers) if workers > 1 and not cuda_crops else None

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()
            self.pool = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def __call__(self, image, color='rgb'):
        width, regions, inputs = self._prepare(image, color)
        preds = self.rec_model.recognize_batches(inputs,
                                                 len(regions)) if regions else []
        return self._finish(width, regions, preds)

    def many(self, images, *, page_batch=4, color='rgb'):
        """Yield pages in order. Pool only crops with exactly the same resolution."""
        if not isinstance(page_batch, int) or page_batch < 1:
            raise ValueError('page_batch must be a positive integer')
        images = iter(images)
        while chunk := list(islice(images, page_batch)):
            if len(chunk) == 1:
                yield self(chunk[0], color=color)
                continue
            groups, pages, n = {}, [], 0
            for image in chunk:
                width, regions, inputs = self._prepare(image, color)
                pages.append((width, regions, n))
                for ids, x in inputs:
                    indexes, parts = groups.setdefault(tuple(x.shape[2:]), ([], []))
                    indexes.extend(n + i for i in ids)
                    parts.append(x)
                n += len(regions)
            batches = _combine(groups, self.base.batch_size)
            preds = self.rec_model.recognize_batches(batches, n) if n else []
            for width, regions, start in pages:
                yield self._finish(width, regions, preds[start:start + len(regions)])

    def _prepare(self, image, color):
        base = self.base
        rgb = base._read(image, color)
        if self.cuda_crops:
            import torch
            from .preprocess import _upload
            from .warp import warp_packed
            from .rec_resize import resize_batches
            src = _upload(rgb, torch.device('cuda', torch.cuda.current_device()))
        regions = base.detect(
            src if self.cuda_crops and self.det_model.gpu_pre else rgb)
        if not regions:
            return rgb.shape[1], regions, ()
        mod = self.det_model.det._source
        quads = [r['quad'] for r in regions]
        if self.cuda_crops:
            packed, shapes = warp_packed(src, quads)
            inputs = resize_batches(packed, shapes, self.rec_model.rec, base.batch_size)
        else:
            fn = partial(_crop, rgb, mod, self.rec_model.rec)
            if self.pool is not None and len(quads) > 2:
                images = list(self.pool.map(fn, quads))
            else:
                images = list(map(fn, quads))
            inputs = batches(images, base.batch_size)
        return rgb.shape[1], regions, inputs

    def _finish(self, width, regions, predictions):
        if not regions:
            return {'text': [], 'regions': []}
        base = self.base
        mod = self.det_model.det._source
        keep = []
        for region, (text, score) in zip(regions, predictions, strict=True):
            if base.drop_score > 0 and (not text.strip() or score is None or
                                        not np.isfinite(score)):
                continue
            if score is not None and not np.isnan(score) and score < base.drop_score:
                continue
            keep.append(
                dict(region,
                     text=text,
                     rec_score=None if score is None else float(score)))
        if base.deduplicate:
            keep = mod.suppress_covered_regions(keep)
        if base.reading_order == 'layout':
            keep = mod._order_regions_by_layout(keep, width)
        return {'text': [r['text'] for r in keep], 'regions': keep}
