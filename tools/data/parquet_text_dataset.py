"""COCO polygons -> resized/padded images -> LRA targets -> plain dictionaries."""

import glob
import json
import math
import random
from pathlib import Path
import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset, IterableDataset, get_worker_info
from tools.data.lra_targets import LRATargets
from tools.data.crop_augmentation import CropAugmentation

MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def prepare_image(image, size, polygons=(), ignored=(), augment=False):
    """Keep aspect ratio and pad to a square. Every coordinate uses the same scale."""
    if size % 32:
        raise ValueError("image_size must be a multiple of 32")
    height, width = image.shape[:2]
    factor = random.uniform(0.5, 1.0) if augment else 1.0
    scale = size / max(height, width) * factor
    new_width, new_height = max(1, round(width * scale)), max(
        1, round(height * scale))
    image = cv2.resize(image, (new_width, new_height))
    scale_xy = np.array([new_width / width, new_height / height],
                        dtype=np.float32)
    polygons = [np.asarray(p, dtype=np.float32) * scale_xy for p in polygons]
    ignored = [np.asarray(p, dtype=np.float32) * scale_xy for p in ignored]
    if augment and random.random() < 0.5:
        image = image[:, ::-1].copy()
        for polygon in polygons + ignored:
            polygon[:, 0] = new_width - 1 - polygon[:, 0]
    # Padding is normalized zero; it is marked invalid in the target map below.
    normalized = (image.astype(np.float32) - MEAN) / STD
    canvas = np.zeros((size, size, 3), dtype=np.float32)
    canvas[:new_height, :new_width] = normalized
    return (
        torch.from_numpy(canvas.transpose(2, 0, 1)),
        polygons,
        ignored,
        scale_xy,
        (new_height, new_width),
    )


def normalize_polygon(points, width, height):
    """Clip/free/validate a Nx2 polygon; None when it cannot form a contour."""
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if not np.isfinite(points).all():
        return None
    points[:, 0] = np.clip(points[:, 0], 0, width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, height - 1)
    # Closed contours and adjacent duplicates cause zero-length spline edges.
    keep = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1) > 1e-5
    points = points[keep]
    if len(points) < 4 or abs(cv2.contourArea(points)) < 1:
        return None
    return points


def annotation_polygon(annotation, width, height):
    segmentation = annotation.get("segmentation")
    if isinstance(segmentation,
                  list) and segmentation and len(segmentation[0]) >= 8:
        points = np.asarray(segmentation[0], dtype=np.float32).reshape(-1, 2)
    else:
        x, y, w, h = annotation["bbox"]
        points = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
                          dtype=np.float32)
    if not np.isfinite(points).all():
        raise ValueError("Nonfinite polygon coordinates")
    return normalize_polygon(points, width, height)


class TextDataset(Dataset):

    def __init__(self,
                 ann_file,
                 img_prefix,
                 basis,
                 image_size=1600,
                 stride=4,
                 augment=True,
                 crop_augmentation=None):
        self.samples = []
        self.targets = LRATargets(basis, stride)
        self.image_size = image_size
        self.augment = augment
        self.crop_augmentation = CropAugmentation(
            crop_augmentation) if crop_augmentation is not None else None
        document = json.loads(Path(ann_file).read_text(encoding="utf-8"))
        categories = {c["id"] for c in document.get("categories", [])}
        annotation_categories = {
            annotation["category_id"]
            for annotation in document["annotations"]
            if "category_id" in annotation
        }
        if len(categories) > 1 or len(annotation_categories) > 1:
            raise ValueError(
                "Expected one detection category; use the same category_id for all boxes"
            )
        by_image = {}
        for annotation in document["annotations"]:
            if categories and annotation.get("category_id") not in categories:
                raise ValueError(
                    "Annotation category_id is absent from categories")
            by_image.setdefault(annotation["image_id"], []).append(annotation)
        for image in document["images"]:
            self.samples.append({
                "path": Path(img_prefix) / image["file_name"],
                "annotations": by_image.get(image["id"], []),
            })
        if not self.samples:
            raise ValueError("Training annotations contain no images")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        image = read_image(sample["path"])
        height, width = image.shape[:2]
        polygons, ignored = [], []
        for annotation in sample["annotations"]:
            if annotation.get("area", 1) <= 0:
                continue
            polygon = annotation_polygon(annotation, width, height)
            if polygon is None:
                continue
            ignore = (annotation.get("ignore", False)
                      or annotation.get("iscrowd", False)
                      or annotation.get("transcription") == "###")
            (ignored if ignore else polygons).append(polygon)
        if self.augment and self.crop_augmentation is not None:
            cropped = self.crop_augmentation(image, polygons, ignored)
            image, polygons, ignored = cropped.image, cropped.polygons, cropped.ignored
        tensor, polygons, ignored, _, content_shape = prepare_image(
            image, self.image_size, polygons, ignored, self.augment)
        maps, areas, contours = self.targets(
            (self.image_size, self.image_size), polygons, ignored)
        valid_height = math.ceil(content_shape[0] / self.targets.stride)
        valid_width = math.ceil(content_shape[1] / self.targets.stride)
        maps[2, valid_height:] = 0
        maps[2, :, valid_width:] = 0
        return {
            "images": tensor,
            "maps": torch.from_numpy(maps),
            "areas": areas,
            "polygons": contours,
        }


def collate(samples):
    return {
        "images": torch.stack([s["images"] for s in samples]),
        "maps": torch.stack([s["maps"] for s in samples]),
        "areas": [s["areas"] for s in samples],
        "polygons": [s["polygons"] for s in samples],
    }


class ParquetTextDataset(IterableDataset):
    """Stream the unified detection parquet shards (points-only labels).

    Consumes the format produced by ocrdet-unify/convert_unified_det.py:
    parquet shards with ``image`` (raw bytes), ``label``
    (``[{"points": [[x,y]…]}]``, every box a positive target) and optional
    ``width``/``height`` columns. No COCO json and no image files needed.

    IO strategy (same idea as the OpenOCR parquet pipeline): parquet shards
    are row-group ordered and correlated, so random access would multiply
    reads. Instead every (DDP rank x DataLoader worker) stream gets a
    shuffled subset of contiguous row-group read units, reads them strictly
    sequentially and pops raw (image bytes, label) rows from an in-memory
    shuffle buffer; decode/LRA-target generation happens at pop time. Every
    row group is visited exactly once per epoch across all streams.

    Set ``train.dataset = "parquet"`` and ``train.parquet_files`` (globs,
    absolute or relative to --data-root) in the config JSON.
    """

    def __init__(
        self,
        parquet_files,
        basis,
        image_size=1600,
        stride=4,
        augment=True,
        repeat=1,
        seed=42,
        rank=0,
        world=1,
        shuffle_buffer=2048,
        read_unit_row_groups=16,
        read_batch_row_groups=4,
        batch_size=1,
        crop_augmentation=None,
    ):
        super().__init__()
        if isinstance(parquet_files, (str, )):
            parquet_files = [parquet_files]
        paths = []
        for pattern in parquet_files or []:
            hits = sorted(glob.glob(pattern))
            if not hits:
                # e.g. a subset that has not been converted yet: warn, keep going.
                print(f"[parquet] WARNING: no shard matched {pattern}",
                      flush=True)
            paths.extend(hits)
        if not paths:
            raise ValueError("parquet_files is empty")
        self.file_paths = sorted(set(paths))
        self.targets = LRATargets(basis, stride)
        self.image_size = image_size
        self.augment = augment
        self.crop_augmentation = CropAugmentation(
            crop_augmentation) if crop_augmentation is not None else None
        self.repeat = max(1, int(repeat))
        self.seed = int(seed)
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.batch_size = int(batch_size)
        if self.batch_size < 1 or not 0 <= self.rank < self.world:
            raise ValueError("Invalid batch_size or distributed rank")
        self.shuffle_buffer = int(shuffle_buffer)
        self.read_unit_row_groups = max(1, int(read_unit_row_groups))
        self.read_batch_row_groups = max(1, int(read_batch_row_groups))
        self.epoch = 0

        # Row-group inventory: metadata only, no data read.
        rg_file, rg_local, rg_rows = [], [], []
        total_rows = 0
        for file_index, path in enumerate(self.file_paths):
            meta = pq.read_metadata(path)
            total_rows += meta.num_rows
            rg_file.append(
                np.full(meta.num_row_groups, file_index, dtype=np.int32))
            rg_local.append(np.arange(meta.num_row_groups, dtype=np.int32))
            rg_rows.extend(
                meta.row_group(i).num_rows for i in range(meta.num_row_groups))
        self._rg_file = np.concatenate(rg_file)
        self._rg_local = np.concatenate(rg_local)
        self.total_rows = total_rows
        if not total_rows:
            raise ValueError("Parquet dataset contains no rows")
        self._rg_rows = np.asarray(rg_rows, dtype=np.int64)
        self.steps_per_epoch = math.ceil(total_rows * self.repeat /
                                         (self.world * self.batch_size))
        # Opened lazily inside each DataLoader worker; never in the parent.
        self._open_files = {}

    # -- plumbing ------------------------------------------------------- #
    def set_epoch(self, epoch):
        """Re-seed the read-unit shuffle; called by the train loop per epoch."""
        self.epoch = int(epoch)

    def __len__(self):
        """Exact per-rank size, including masked padding to full global batches."""
        return self.steps_per_epoch * self.batch_size

    def stream_plan(self, worker_id, num_workers):
        """Disjoint row ranges from one shared epoch permutation.

        Give each worker an integer number of batches so IterableDataset's
        per-worker batching cannot create extra partial batches. Fewer than
        one global batch of slots is padded; no real rows are dropped or repeated.
        """
        ids = np.arange(len(self._rg_file), dtype=np.int64)
        width = self.read_unit_row_groups
        units = [ids[i:i + width]
                 for i in range(0, len(ids), width)] * self.repeat
        random.Random(self.seed * 100003 + 9176 * self.epoch).shuffle(units)
        base, extra = divmod(self.steps_per_epoch, num_workers)
        count = (base + (worker_id < extra)) * self.batch_size
        rank_rows, rank_extra = divmod(self.total_rows * self.repeat,
                                       self.world)
        rank_start = self.rank * rank_rows + min(self.rank, rank_extra)
        rank_stop = rank_start + rank_rows + (self.rank < rank_extra)
        start = rank_start + (worker_id * base +
                              min(worker_id, extra)) * self.batch_size
        stop = min(start + count, rank_stop)
        if start >= stop:
            return [], count
        plan, position = [], 0
        for unit in units:
            size = int(self._rg_rows[unit].sum())
            end = position + size
            if end > start and position < stop:
                plan.append(
                    (unit, max(0,
                               start - position), min(size, stop - position)))
            position = end
            if position >= stop:
                break
        return plan, count

    def _empty_sample(self):
        """A bad/padded row occupies a slot but contributes no loss."""
        side = self.image_size // self.targets.stride
        return {
            "images": torch.zeros(3, self.image_size, self.image_size),
            "maps": torch.zeros(3 + self.targets.num_coefficients, side, side),
            "areas": [],
            "polygons": np.empty((0, self.targets.U_t.shape[1]),
                                 dtype=np.float32),
        }

    def _stream_ids(self):
        info = get_worker_info()
        worker_id = info.id if info is not None else 0
        num_workers = info.num_workers if info is not None else 1
        return self.rank * num_workers + worker_id, self.world * num_workers

    def _files(self):
        if len(self._open_files) != len(self.file_paths):
            self._open_files = {
                index: pq.ParquetFile(path)
                for index, path in enumerate(self.file_paths)
            }
        return self._open_files

    # -- reading -------------------------------------------------------- #
    def _read_unit_rows(self, unit):
        """Yield raw (image bytes, label string) rows from one read unit.

        Consecutive row groups of the unit that live in the same shard are
        fetched together (up to read_batch_row_groups) so the disk sees one
        sequential read instead of row-group-sized random reads.
        """
        files = self._files()
        i = 0
        while i < len(unit):
            file_index = int(self._rg_file[unit[i]])
            j = i
            while (j < len(unit) and int(self._rg_file[unit[j]]) == file_index
                   and j - i < self.read_batch_row_groups):
                j += 1
            groups = [int(self._rg_local[k]) for k in unit[i:j]]
            table = files[file_index].read_row_groups(
                groups, columns=["image", "label"])
            columns = table.to_pydict()
            for image_cell, label in zip(columns["image"], columns["label"]):
                data = image_cell.get("bytes") if isinstance(
                    image_cell, dict) else image_cell
                yield data, label
            i = j

    def _build_sample(self, image_bytes, label):
        if not image_bytes or not label:
            return None
        image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8),
                             cv2.IMREAD_COLOR)
        if image is None:
            return None
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]
        try:
            annotations = json.loads(label)
        except (TypeError, ValueError):
            return None
        polygons = []
        for annotation in annotations if isinstance(annotations, list) else []:
            points = annotation.get("points") if isinstance(annotation,
                                                            dict) else None
            if not points:
                continue
            polygon = normalize_polygon(points, width, height)
            if polygon is not None:
                polygons.append(polygon)
        ignored = []
        if self.augment and self.crop_augmentation is not None:
            cropped = self.crop_augmentation(image, polygons, ignored)
            image, polygons, ignored = cropped.image, cropped.polygons, cropped.ignored
        tensor, polygons, ignored, _, content_shape = prepare_image(
            image, self.image_size, polygons, ignored, self.augment)
        maps, areas, contours = self.targets(
            (self.image_size, self.image_size), polygons, ignored)
        valid_height = math.ceil(content_shape[0] / self.targets.stride)
        valid_width = math.ceil(content_shape[1] / self.targets.stride)
        maps[2, valid_height:] = 0
        maps[2, :, valid_width:] = 0
        return {
            "images": tensor,
            "maps": torch.from_numpy(maps),
            "areas": areas,
            "polygons": contours,
        }

    def __iter__(self):
        stream_id, num_streams = self._stream_ids()
        crop_enabled = self.augment and self.crop_augmentation is not None and self.crop_augmentation.enabled
        if crop_enabled:
            self.crop_augmentation.stats.clear()
        rng = random.Random(self.seed * 100003 + 9176 * self.epoch + stream_id)
        num_workers = num_streams // self.world
        plan, count = self.stream_plan(stream_id % num_workers, num_workers)
        print(
            f"[parquet] stream {stream_id}/{num_streams}: {len(plan)} read units, {count} slots "
            f"({len(self.file_paths)} shards, {self.total_rows} rows), "
            f"buffer={self.shuffle_buffer}",
            flush=True,
        )

        def raw_rows():
            from itertools import islice
            for unit, start, stop in plan:
                yield from islice(self._read_unit_rows(unit), start, stop)

        pending = iter(raw_rows())
        buffer = []
        for _ in range(max(1, self.shuffle_buffer)):
            raw = next(pending, None)
            if raw is None:
                break
            buffer.append(raw)
        emitted = invalid = 0
        while buffer:
            index = rng.randrange(len(buffer))
            raw = buffer[index]
            replacement = next(pending, None)
            if replacement is None:
                buffer[index] = buffer[-1]
                buffer.pop()
            else:
                buffer[index] = replacement
            try:
                sample = self._build_sample(*raw)
            except (ValueError, TypeError, cv2.error):
                sample = None
            if sample is None:
                invalid += 1
                sample = self._empty_sample()
            emitted += 1
            if crop_enabled and emitted % 10000 == 0:
                print(
                    f"[crop] stream {stream_id} samples={emitted}: "
                    f"{json.dumps(self.crop_augmentation.stats, sort_keys=True)}",
                    flush=True)
            yield sample
        padding = count - emitted
        for _ in range(padding):
            yield self._empty_sample()
        if invalid or padding:
            print(
                f"[parquet] stream {stream_id}: masked invalid={invalid}, padding={padding}",
                flush=True)
        if crop_enabled:
            print(
                f"[crop] stream {stream_id} final samples={emitted}: "
                f"{json.dumps(self.crop_augmentation.stats, sort_keys=True)}",
                flush=True)
