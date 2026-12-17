# SPDX-License-Identifier: Apache-2.0
# Adapted from Yesianrohn/OpenOCRv2, modeling_openocrv2_det.py, revision
# 8737eab03a270d2707c0b8ae7ad62b21b55650c7. See LICENSE and NOTICE.
# Changes: CPU image handling, sparse NumPy decoding, direct RGB crops, and
# independently callable page assembly. Upstream layout heuristics retained.
"""CPU image preparation, detection geometry, rectification and page assembly."""
from dataclasses import dataclass
from io import BytesIO
from math import ceil, floor
from os import PathLike
from statistics import median

import cv2
import numpy as np
from PIL import Image, ImageOps

__all__ = ['read_image', 'prepare', 'decode', 'crops', 'assemble']


def _rgb_pil(image):
    image = ImageOps.exif_transpose(image)
    if image.mode == 'P' or 'A' in image.getbands() or 'transparency' in image.info:
        white = Image.new('RGBA', image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(white, image.convert('RGBA'))
    return np.asarray(image.convert('RGB'))


def read_image(image, color='rgb'):
    """Load a path, encoded bytes, Pillow image or uint8 array as contiguous RGB.

    color selects the channel order of array inputs only. Composite alpha on
    white and apply EXIF orientation for encoded images.
    """
    if color not in ('rgb', 'bgr'):
        raise ValueError("color must be 'rgb' or 'bgr'")
    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8 or image.ndim not in (2, 3) or not image.size:
            raise ValueError('Expected a nonempty uint8 image')
        if image.ndim == 2 or image.shape[2] == 1:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        if image.shape[2] not in (3, 4):
            raise ValueError('Expected an RGB, BGR, RGBA, BGRA or grayscale image')
        if image.shape[2] == 4:
            if color == 'bgr':
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
            return _rgb_pil(Image.fromarray(image))
        return cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB) if color == 'bgr' else np.ascontiguousarray(image)
    if isinstance(image, Image.Image):
        return _rgb_pil(image)
    if isinstance(image, (bytes, bytearray, memoryview)):
        image = BytesIO(image)
    if not isinstance(image, (str, PathLike, BytesIO)):
        raise TypeError('Expected a path, encoded bytes, Pillow image or NumPy image')
    with Image.open(image) as decoded:
        return _rgb_pil(decoded)


_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
_RGB_LUT = (np.arange(256, dtype=np.float32) - _MEAN[:, None]) / _STD[:, None]


def prepare(rgb, size=1600):
    """Return NCHW float32 detector input, (x,y) scale and unpadded (h,w)."""
    if not isinstance(size, int) or size <= 0:
        raise ValueError('size must be a positive integer')
    h, w = rgb.shape[:2]
    scale = size / max(h, w)
    rh, rw = max(1, round(h * scale)), max(1, round(w * scale))
    if (h, w) != (rh, rw):
        rgb = np.asarray(
            Image.fromarray(rgb).resize((rw, rh), Image.Resampling.BILINEAR))
    # Lookup is exact for all 256 channel values. Padding stays at zero after
    # normalization, matching the source model's top-left letterbox convention.
    tensor = np.zeros((1, 3, size, size), dtype=np.float32)
    # Split bytes before conversion so we never materialize a second full-size
    # FP32 canvas. OpenCV can write directly to the strided letterbox views.
    for channel, plane in enumerate(cv2.split(rgb)):
        cv2.LUT(plane, _RGB_LUT[channel], dst=tensor[0, channel, :rh, :rw])
    return tensor, np.array((rw / w, rh / h), dtype=np.float32), (rh, rw)


def _nms(lower, upper, scores, threshold):
    """Greedy IoU suppression in descending score order, stable on equal scores."""
    area = (upper - lower).prod(axis=1)
    order = np.argsort(-scores, kind='stable')
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        if not rest.size:
            break
        common = np.minimum(upper[rest], upper[i]) - np.maximum(lower[rest], lower[i])
        np.maximum(common, 0, out=common)
        overlap = common[:, 0] * common[:, 1]
        union = area[rest] + area[i] - overlap
        iou = np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)
        order = rest[iou <= threshold]
    return np.asarray(keep, dtype=np.intp)


def _remove_nested(lower, upper, contain, ratio):
    """Protect larger text lines while suppressing small contained boxes."""
    area = (upper - lower).prod(axis=1)
    order = np.argsort(-area, kind='stable')
    alive = np.ones(len(order), dtype=bool)
    for rank, i in enumerate(order[:-1]):
        if not alive[i]:
            continue
        rest = order[rank + 1:]
        common = np.minimum(upper[rest], upper[i]) - np.maximum(lower[rest], lower[i])
        overlap = np.maximum(common, 0).prod(axis=1)
        nested = (overlap / np.maximum(area[rest], 1e-6) >=
                  contain) & (area[rest] / max(area[i], 1e-6) <= ratio)
        alive[rest[nested]] = False
    return alive


def _sigmoid(logits):
    # The temporary is private. Backends may recycle the original output arrays.
    x = np.negative(logits, dtype=np.float32)
    with np.errstate(over='ignore'):
        np.exp(x, out=x)
    x += 1
    return np.reciprocal(x, out=x)


def decode(outputs, basis, config, content, scale):
    """Decode one detector page. Polygons are flattened x,y pairs in image pixels."""
    step = int(config['stride'])
    limit = int(config['max_candidates'])
    if step < 1 or limit < 0:
        raise ValueError('Invalid detector stride or candidate cap')
    dense = np.asarray(outputs['dense_logits'])
    sparse = np.asarray(outputs['sparse_logits'])
    coeff = np.asarray(outputs['sparse_coefficients'])
    basis = np.asarray(basis, dtype=np.float32)
    if (dense.ndim != 4 or dense.shape[:2] != (1, 1) or sparse.shape != dense.shape or
            basis.ndim != 2 or basis.shape[1] < 6 or basis.shape[1] % 2 or
            coeff.shape != (1, basis.shape[0], *dense.shape[-2:])):
        raise ValueError(
            'Expected batch-one BCHW detector outputs and a compatible [K,2P] basis')
    height, width = content
    rows = (height + step - 1) // step
    cols = (width + step - 1) // step
    # Ignore padded cells, then project only surviving candidates. This avoids
    # constructing a [400,400,28] polygon array for a 1600-pixel page.
    confidence = _sigmoid(dense[0, 0, :rows, :cols])
    confidence *= _sigmoid(sparse[0, 0, :rows, :cols])
    yy, xx = np.nonzero(confidence > config['score_threshold'])
    scores = confidence[yy, xx]
    if len(scores) > limit:
        top = np.argsort(-scores, kind='stable')[:limit]
        yy, xx, scores = yy[top], xx[top], scores[top]
    if not len(scores):
        return {
            'polygons': np.empty((0, basis.shape[1]), dtype=np.float32),
            'scores': scores
        }

    selected = coeff[0, :, yy, xx].astype(np.float32, copy=False)
    points = selected @ basis
    points[:, ::2] += xx.astype(np.float32)[:, None]
    points[:, 1::2] += yy.astype(np.float32)[:, None]
    points *= step
    polygons = points.reshape(len(points), -1, 2)
    lower, upper = polygons.min(axis=1), polygons.max(axis=1)
    keep = _nms(lower, upper, scores, config['nms_threshold'])
    size = upper[keep] - lower[keep]
    valid = (size >= float(config.get('min_box_side', 4.0))).all(axis=1)
    area_cap = float(config.get('max_box_area_fraction', 1.0))
    if area_cap < 1:
        valid &= size.prod(axis=1) <= area_cap * height * width
    keep = keep[valid]
    if len(keep) > 1 and config.get('deduplicate_nested', False):
        keep = keep[_remove_nested(lower[keep], upper[keep],
                                   config.get('contain_threshold', 0.95),
                                   config.get('contain_area_ratio', 0.35))]
    polygons = polygons[keep]
    np.clip(polygons[..., 0], 0, width - 1, out=polygons[..., 0])
    np.clip(polygons[..., 1], 0, height - 1, out=polygons[..., 1])
    polygons /= np.asarray(scale, dtype=np.float32)
    return {'polygons': polygons.reshape(-1, basis.shape[1]), 'scores': scores[keep]}


def _quad(polygon, h, w):
    """Keep upstream minAreaRect left/right pair ordering and integer truncation."""
    points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2).copy()
    if len(points) < 3 or min(h, w) < 2 or not np.isfinite(points).all():
        return None
    np.clip(points[:, 0], 0, w - 1, out=points[:, 0])
    np.clip(points[:, 1], 0, h - 1, out=points[:, 1])
    rect = cv2.minAreaRect(points)
    if min(rect[1]) < 2:
        return None
    corners = cv2.boxPoints(rect)
    corners = corners[np.argsort(corners[:, 0], kind='stable')]
    left = corners[:2][np.argsort(corners[:2, 1], kind='stable')]
    right = corners[2:][np.argsort(corners[2:, 1], kind='stable')]
    quad = np.asarray([left[0], right[0], right[1], left[1]], dtype=np.float32)
    np.clip(quad[:, 0], 0, w - 1, out=quad[:, 0])
    np.clip(quad[:, 1], 0, h - 1, out=quad[:, 1])
    width = int(
        max(np.linalg.norm(quad[0] - quad[1]), np.linalg.norm(quad[2] - quad[3])))
    height = int(
        max(np.linalg.norm(quad[0] - quad[3]), np.linalg.norm(quad[1] - quad[2])))
    if min(width, height) < 2 or abs(cv2.contourArea(quad)) < 1:
        return None
    return quad, width, height


def crops(rgb, detections):
    """Return upright RGB crops and a sidecar of page width and top-left ordered regions."""
    h, w = rgb.shape[:2]
    pairs = []
    for poly, score in zip(detections['polygons'], detections['scores'], strict=True):
        geometry = _quad(poly, h, w)
        if geometry is None:
            continue
        quad, width, height = geometry
        target = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
        image = cv2.warpPerspective(rgb,
                                    cv2.getPerspectiveTransform(quad, target),
                                    (width, height),
                                    flags=cv2.INTER_CUBIC,
                                    borderMode=cv2.BORDER_REPLICATE)
        if height >= 1.5 * width:
            image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        region = {'polygon': np.asarray(poly), 'quad': quad, 'det_score': float(score)}
        pairs.append((region, image))
    pairs.sort(key=lambda p: (p[0]['quad'][0, 1], p[0]['quad'][0, 0]))
    return [crop for _, crop in pairs], (w, [region for region, _ in pairs])


def suppress_covered_regions(regions):
    """Suppress covered crops, using a lower threshold for contained text."""
    if len(regions) < 2:
        return regions

    quads = np.asarray([region['quad'] for region in regions], dtype=np.float32)
    areas = np.asarray([abs(cv2.contourArea(quad)) for quad in quads])
    lower, upper = quads.min(axis=1), quads.max(axis=1)
    texts = [region['text'].strip() for region in regions]
    supplies_text = np.asarray([bool(text) for text in texts])
    retained = np.ones(len(regions), dtype=bool)
    substring_coverage = 0.60

    for i in np.argsort(-areas, kind='stable'):
        if areas[i] <= 0:
            continue
        common = np.minimum(upper, upper[i]) - np.maximum(lower, lower[i])
        bounding_overlap = np.maximum(common, 0).prod(axis=1)
        candidates = np.flatnonzero(retained & supplies_text & (areas > areas[i]) &
                                    (bounding_overlap > substring_coverage * areas[i]))
        for j in candidates:
            threshold = substring_coverage if texts[i] and texts[i] in texts[j] else 0.80
            required = threshold * areas[i]
            if bounding_overlap[j] <= required:
                continue
            overlap, _ = cv2.intersectConvexConvex(quads[i],
                                                   quads[j],
                                                   handleNested=True)
            if overlap > required:
                retained[i] = False
                break

    return [region for region, keep in zip(regions, retained) if keep]


@dataclass(frozen=True)
class _LayoutBox:
    index: int
    bounds: tuple[int, int, int, int]

    @property
    def center_y(self):
        return (self.bounds[1] + self.bounds[3]) / 2

    @property
    def height(self):
        return max(1, self.bounds[3] - self.bounds[1])

    @property
    def width(self):
        return max(1, self.bounds[2] - self.bounds[0])


def _mostly_vertical(boxes):
    return 2 * sum(box.height > 1.8 * box.width for box in boxes) > len(boxes)


def _layout_rows(boxes):
    rows = []
    for box in sorted(boxes, key=lambda item: item.center_y):
        if rows:
            row = rows[-1]
            center = median(item.center_y for item in row)
            tolerance = 0.48 * min(box.height, median(item.height for item in row))
            if box.center_y - center <= tolerance:
                row.append(box)
                continue
        rows.append([box])
    return [sorted(row, key=lambda box: box.bounds[0]) for row in rows]


def _order_by_rows(boxes):
    if _mostly_vertical(boxes):
        return boxes
    return [box for row in _layout_rows(boxes) for box in row]


def _layout_gaps(boxes, axis, minimum, min_count):
    ordered = sorted(boxes, key=lambda box: box.bounds[axis])
    end = ordered[0].bounds[axis + 2]
    for i, box in enumerate(ordered[1:], 1):
        gap = box.bounds[axis] - end
        if gap >= minimum and min(i, len(ordered) - i) >= min_count:
            yield gap, ordered[:i], ordered[i:]
        end = max(end, box.bounds[axis + 2])


def _shares_height(left, right, typical_height):
    spans = [(min(box.bounds[1] for box in column), max(box.bounds[3]
                                                        for box in column))
             for column in (left, right)]
    (top_l, bottom_l), (top_r, bottom_r) = spans
    overlap = min(bottom_l, bottom_r) - max(top_l, top_r)
    shorter = min(bottom_l - top_l, bottom_r - top_r)
    return overlap >= max(0.6 * shorter, 3 * typical_height)


def _column_splits(boxes, page_width, typical_height):
    gutter = max(1.5 * typical_height, 0.025 * page_width)
    for gap, left, right in _layout_gaps(boxes, 0, gutter, 4):
        if not _shares_height(left, right, typical_height):
            continue
        left_rows, right_rows = _layout_rows(left), _layout_rows(right)
        if min(len(left_rows), len(right_rows)) < 4:
            continue
        if min(median(box.width for box in col)
               for col in (left, right)) < 2.5 * typical_height:
            continue
        l, r = [[median(box.center_y for box in row) for row in rows]
                for rows in (left_rows, right_rows)]
        shorter, longer = (l, r) if len(l) <= len(r) else (r, l)
        # A form or table may have a wide gap with values aligned across it.
        tolerance = 0.30 * typical_height
        aligned = sum(any(abs(a - b) <= tolerance for b in longer) for a in shorter)
        if aligned / len(shorter) < 0.75:
            yield gap, left, right


def _order_by_columns(boxes, page_width, depth=0):
    if len(boxes) < 8 or _mostly_vertical(boxes) or depth >= 4:
        return boxes, False
    typical_height = median(box.height for box in boxes)
    split = max(_column_splits(boxes, page_width, typical_height),
                key=lambda parts: parts[0],
                default=None)
    if split is not None:
        _, left, right = split
        ordered = []
        for column in (left, right):
            part, has_columns = _order_by_columns(column, page_width, depth + 1)
            ordered.extend(part if has_columns else _order_by_rows(column))
        return ordered, True
    # A heading can span the page and conceal a gutter below it.
    split = max(_layout_gaps(boxes, 1, 1.5 * typical_height, 1),
                key=lambda parts: parts[0],
                default=None)
    if split is not None:
        _, top, bottom = split
        first, first_split = _order_by_columns(top, page_width, depth + 1)
        last, last_split = _order_by_columns(bottom, page_width, depth + 1)
        if first_split or last_split:
            return first + last, True
    return boxes, False


def _order_regions_by_layout(regions, page_width):
    """Reorder the output without changing crops, transcriptions, or boxes."""
    boxes = []
    for i, region in enumerate(regions):
        if not region['text'] or not region['text'].strip():
            continue
        quad = np.asarray(region['quad'])
        left, top = quad.min(axis=0)
        right, bottom = quad.max(axis=0)
        boxes.append(_LayoutBox(i,
                                (floor(left), floor(top), ceil(right), ceil(bottom))))
    if len(boxes) < 2:
        return regions
    ordered, has_columns = _order_by_columns(boxes, page_width)
    if not has_columns:
        ordered = _order_by_rows(boxes)
    # Keep empty regions, but let only recognized text guide the layout.
    output = list(regions)
    for slot, box in zip(boxes, ordered):
        output[slot.index] = regions[box.index]
    return output


def assemble(sidecar,
             recognitions,
             reading_order='layout',
             deduplicate=True,
             drop_score=0.6):
    """Filter recognition results, suppress overlapping boxes, then order the page."""
    if reading_order not in ('layout', 'top_left'):
        raise ValueError("reading_order must be 'layout' or 'top_left'")
    if not isinstance(deduplicate, bool):
        raise TypeError('deduplicate must be boolean')
    if not 0 <= drop_score <= 1:
        raise ValueError('drop_score must be between 0 and 1')
    width, regions = sidecar
    kept = []
    for region, (text, score) in zip(regions, recognitions, strict=True):
        if drop_score > 0 and (not text.strip() or score is None or
                               not np.isfinite(score)):
            continue
        if score is not None and score < drop_score:
            continue
        kept.append(
            dict(region, text=text, rec_score=None if score is None else float(score)))
    if deduplicate:
        kept = suppress_covered_regions(kept)
    if reading_order == 'layout':
        kept = _order_regions_by_layout(kept, width)
    return {'text': [r['text'] for r in kept], 'regions': kept}
