"""Training-only, mutually exclusive polygon-aware crops in original image space."""

from collections import Counter
from dataclasses import dataclass
from typing import Optional
import math
import random

import numpy as np
from shapely.geometry import Polygon, box


@dataclass
class CropResult:
    image: np.ndarray
    polygons: list
    ignored: list
    requested: str
    applied: str
    # Pixel slice convention: image[top:bottom, left:right], exclusive end.
    crop_box: tuple
    selected_index: Optional[int] = None
    reason: str = ""


def _parts(geometry):
    if geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        return [geometry]
    return [
        part for child in getattr(geometry, "geoms", ())
        for part in _parts(child)
    ]


def _shape(points):
    shape = Polygon(points)
    return shape if shape.is_valid else shape.buffer(0)


def _points(shape, offset):
    points = np.asarray(shape.exterior.coords[:-1], dtype=np.float32) - offset
    keep = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1) > 1e-5
    return points[keep]


def crop_with_polygons(image, polygons, ignored, rect, min_polygon_area=1.0):
    """Intersect contours with the crop; ambiguous pieces are ignored, not negatives.

    LRA needs at least four vertices and one connected, hole-free contour.
    A disconnected cut of one text instance is not relabeled as several words.
    """
    left, top, right, bottom = map(int, rect)
    height, width = image.shape[:2]
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("Crop rectangle lies outside the image")
    offset = np.array([left, top], dtype=np.float32)
    region = box(left, top, right - 1, bottom - 1)
    kept, masked = [], []
    for ignore, annotations in ((False, polygons), (True, ignored)):
        for points in annotations:
            points = np.asarray(points, dtype=np.float32)
            raw = Polygon(points)
            shape = raw if raw.is_valid else raw.buffer(0)
            visible = shape.intersection(region)
            pieces = _parts(visible)
            if not pieces:
                continue
            usable = not ignore and raw.is_valid and len(pieces) == 1
            for piece in pieces:
                if piece.area <= 0:
                    continue
                # Preserve original point order for fully retained instances.
                contour = points - offset if raw.is_valid and region.covers(
                    raw) else _points(piece, offset)
                if usable and not piece.interiors and len(
                        contour) >= 4 and piece.area >= min_polygon_area:
                    kept.append(contour)
                else:
                    masked.append(contour)
    return image[top:bottom, left:right].copy(), kept, masked


class CropAugmentation:
    """Optional policy; zero probabilities consume no RNG, preserving old runs."""

    DEFAULTS = {
        "random_crop_prob": 0.0,
        "single_text_crop_prob": 0.0,
        "area_range": [0.1, 0.9],
        "min_crop_side": 4,
        "max_attempts": 32,
        "max_single_candidates": 32,
        "min_polygon_area": 1.0,
    }

    def __init__(self, config):
        if not isinstance(config, dict):
            raise ValueError("crop_augmentation must be an object")
        unknown = set(config) - set(self.DEFAULTS)
        if unknown:
            raise ValueError(
                f"Unknown crop_augmentation keys: {sorted(unknown)}")
        self.config = {**self.DEFAULTS, **config}
        for name in ("random_crop_prob", "single_text_crop_prob"):
            value = self.config[name]
            if isinstance(value, bool) or not isinstance(
                    value, (int, float)) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        self.random_prob = self.config["random_crop_prob"]
        self.single_prob = self.config["single_text_crop_prob"]
        if self.random_prob + self.single_prob > 1:
            raise ValueError(
                "Crop probabilities must sum to at most 1 (exclusive branches)"
            )
        area = self.config["area_range"]
        if (not isinstance(area, (list, tuple)) or len(area) != 2 or any(
                isinstance(v, bool) or not isinstance(v, (int, float))
                for v in area) or not 0 < area[0] <= area[1] <= 1):
            raise ValueError("area_range must satisfy 0 < min <= max <= 1")
        for name in ("min_crop_side", "max_attempts", "max_single_candidates"):
            value = self.config[name]
            if isinstance(value, bool) or not isinstance(
                    value,
                    int) or value < (2 if name == "min_crop_side" else 1):
                raise ValueError(
                    f"{name} must be a positive integer (min_crop_side >= 2)")
        area = self.config["min_polygon_area"]
        if isinstance(area, bool) or not isinstance(
                area, (int, float)) or not math.isfinite(area) or area <= 0:
            raise ValueError("min_polygon_area must be positive and finite")
        self.stats = Counter()

    @property
    def enabled(self):
        return self.random_prob + self.single_prob > 0

    def _random_rect(self, height, width, rng):
        low, high = self.config["area_range"]
        side = self.config["min_crop_side"]
        for _ in range(self.config["max_attempts"]):
            fraction = rng.uniform(low, high)
            # Feasible width/height fractions, with no fixed aspect ratio.
            aspect = math.exp(
                rng.uniform(math.log(fraction), -math.log(fraction)))
            crop_width = min(width,
                             round(width * math.sqrt(fraction * aspect)))
            crop_height = min(height,
                              round(height * math.sqrt(fraction / aspect)))
            actual = crop_width * crop_height / (width * height)
            if min(crop_width,
                   crop_height) < side or not low <= actual <= high:
                continue
            left = rng.randint(0, width - crop_width)
            top = rng.randint(0, height - crop_height)
            return left, top, left + crop_width, top + crop_height
        return None

    def _single_rect(self, image, polygons, ignored, rng):
        if not polygons:
            return None
        height, width = image.shape[:2]
        annotations = [
            np.asarray(p, dtype=np.float32) for p in (*polygons, *ignored)
        ]
        bounds = np.array([(*p.min(axis=0), *p.max(axis=0))
                           for p in annotations])
        shapes = {}

        def intersects_other(rect, selected):
            left, top, right, bottom = rect
            hits = np.flatnonzero((bounds[:, 0] <= right - 1)
                                  & (bounds[:, 2] >= left)
                                  & (bounds[:, 1] <= bottom - 1)
                                  & (bounds[:, 3] >= top))
            region = box(left, top, right - 1, bottom - 1)
            for index in hits:
                if index == selected:
                    continue
                if index not in shapes:
                    shapes[index] = _shape(annotations[index])
                if region.intersects(shapes[index]):
                    return True  # Even boundary contact is rejected.
            return False

        candidates = rng.sample(
            range(len(polygons)),
            min(len(polygons), self.config["max_single_candidates"]))
        for selected in candidates:
            points = annotations[selected]
            target = Polygon(points)
            if len(points
                   ) < 4 or not target.is_valid or target.area < self.config[
                       "min_polygon_area"] or target.interiors:
                continue
            xmin, ymin, xmax, ymax = bounds[selected]
            # Outward integer rounding fully retains the target. Symmetric
            # padding keeps this center within 0.5 px of the text bbox center.
            left, top = max(0, math.floor(xmin)), max(0, math.floor(ymin))
            right, bottom = min(width,
                                math.ceil(xmax) + 1), min(
                                    height,
                                    math.ceil(ymax) + 1)
            need_x = max(
                0,
                math.ceil((self.config["min_crop_side"] - (right - left)) / 2))
            need_y = max(
                0,
                math.ceil((self.config["min_crop_side"] - (bottom - top)) / 2))
            if need_x > min(left, width - right) or need_y > min(
                    top, height - bottom):
                continue
            left, right = left - need_x, right + need_x
            top, bottom = top - need_y, bottom + need_y
            base = (left, top, right, bottom)
            if min(right - left, bottom - top) < self.config["min_crop_side"]:
                continue
            if intersects_other(base, selected):
                continue  # No centered expansion can isolate this target.
            max_x, max_y = min(left, width - right), min(top, height - bottom)
            for _ in range(self.config["max_attempts"]):
                dx, dy = rng.randint(0, max_x), rng.randint(0, max_y)
                expanded = (left - dx, top - dy, right + dx, bottom + dy)
                if not intersects_other(expanded, selected):
                    return expanded, selected
            return base, selected  # Safe tight box, not an overlapping crop.
        return None

    def __call__(self, image, polygons=(), ignored=(), *, rng=None):
        rng = random if rng is None else rng
        height, width = image.shape[:2]
        polygons, ignored = list(polygons), list(ignored)
        result = CropResult(image, polygons, ignored, "none", "none",
                            (0, 0, width, height))
        if not self.enabled:
            return result
        choice = rng.random()
        if choice < self.random_prob:
            result.requested = "random"
            rect = self._random_rect(height, width, rng)
            if rect is not None:
                result.image, result.polygons, result.ignored = crop_with_polygons(
                    image, polygons, ignored, rect,
                    self.config["min_polygon_area"])
                result.crop_box, result.applied = rect, "random"
            else:
                result.reason = "no_valid_random_size"
        elif choice < self.random_prob + self.single_prob:
            result.requested = "single"
            selected = self._single_rect(image, polygons, ignored, rng)
            if selected is not None:
                rect, index = selected
                left, top, right, bottom = rect
                result.image = image[top:bottom, left:right].copy()
                result.polygons = [
                    np.asarray(polygons[index], dtype=np.float32) -
                    np.array([left, top], dtype=np.float32)
                ]
                result.ignored = []
                result.crop_box, result.selected_index, result.applied = rect, index, "single"
            else:
                result.reason = "no_isolated_candidate"
        self.stats[f"requested_{result.requested}"] += 1
        self.stats[f"applied_{result.applied}"] += 1
        if result.reason:
            self.stats[f"fallback_{result.reason}"] += 1
        return result
