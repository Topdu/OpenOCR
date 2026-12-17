"""Optional conversion to the old line records, isolated from native inference."""
from copy import copy
import json
from pathlib import Path
from time import perf_counter

from .api import _clean
from .inputs import iter_images


class _TimedRecognizer:

    def __init__(self, model):
        self.model = model
        self.seconds = self.count = 0

    def __getattr__(self, name):
        return getattr(self.model, name)

    def _run(self, fn, *args, **kwargs):
        start = perf_counter()
        result = fn(*args, **kwargs)
        self.seconds += perf_counter() - start
        self.count += len(result)
        return result

    def __call__(self, crops):
        return self._run(self.model, crops)

    def recognize(self, *args, **kwargs):
        return self._run(self.model.recognize, *args, **kwargs)

    def recognize_batches(self, *args, **kwargs):
        return self._run(self.model.recognize_batches, *args, **kwargs)


def _ocr(instance, rgb):
    # Time the concrete stages without replacing methods on the shared models.
    det = copy(instance.det)
    rec = _TimedRecognizer(instance.rec)
    detection = 0.0

    def detect(*args, **kwargs):
        nonlocal detection
        start = perf_counter()
        rows = instance.det.detect(*args, **kwargs)
        detection += perf_counter() - start
        return rows

    det.detect = detect
    pipe = instance._pipeline(det, rec)
    try:
        page = _clean(pipe(rgb, color='rgb'), instance.drop_score)
    finally:
        if hasattr(pipe, 'close'):
            pipe.close()
    field = 'quad' if instance.det_box_type == 'quad' else 'polygon'
    lines = [
        dict(transcription=r['text'],
             points=r[field].reshape(-1, 2).tolist(),
             score=r['rec_score']) for r in page['regions']
    ]
    timing = dict(time_cost=detection + rec.seconds,
                  detection_time=detection,
                  recognition_time=rec.seconds,
                  avg_rec_time_cost=rec.seconds / max(1, rec.count))
    return lines, timing


def convert(instance, source, color, save_dir, is_visualize=False):
    if save_dir is not None and instance.task != 'ocr':
        raise ValueError("save_dir requires task='ocr'")
    pages, times, records = [], [], []
    for i, (name, rgb) in enumerate(iter_images(source, color=color)):
        if instance.task == 'rec':
            start = perf_counter()
            text, score = instance._recognize([rgb])[0]
            item = dict(text=text, score=score, elapse=perf_counter() - start)
            if name is not None:
                item['file'] = name
            pages.append(item)
        elif instance.task == 'det':
            start = perf_counter()
            raw = instance._detect(rgb)
            boxes = raw['quads'] if instance.det_box_type == 'quad' else raw[
                'polygons'].reshape(-1, 14, 2)
            pages.append(dict(boxes=boxes, elapse=perf_counter() - start))
        else:
            lines, timing = _ocr(instance, rgb)
            if is_visualize:
                from .visualize import draw_boxes
                from PIL import Image
                directory = Path(save_dir) / 'vis'
                directory.mkdir(parents=True, exist_ok=True)
                output = directory / ((name or f'image_{i}') + '.png')
                Image.fromarray(draw_boxes(rgb, [line['points']
                                                 for line in lines])).save(output)
            if not lines and name is not None and '.pdf_' not in name.lower():
                continue
            record = (name or f'image_{i}') + '\t' + json.dumps(
                lines, ensure_ascii=False, allow_nan=False) + '\n'
            pages.append(record if name is not None else lines)
            records.append(record)
            times.append(timing)
    if instance.task != 'ocr':
        return pages
    if not pages:
        return None, None
    if save_dir is not None:
        root = Path(save_dir)
        root.mkdir(parents=True, exist_ok=True)
        (root / 'system_results.txt').write_text(''.join(records), encoding='utf-8')
    return pages, times
