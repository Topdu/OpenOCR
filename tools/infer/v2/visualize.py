"""Render numbered text regions without requiring a font download."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def draw_boxes(rgb, boxes):
    """Return a new RGB image. Numbers follow the order of the returned rows."""
    canvas = np.ascontiguousarray(rgb).copy()
    height, width = canvas.shape[:2]
    thickness = max(1, min(6, round(min(width, height) / 700)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = min(1.4, max(0.4, min(width, height) / 1800))
    for index, box in enumerate(boxes, 1):
        pts = np.rint(np.asarray(box).reshape(-1, 2)).astype(np.int32)
        shade = (4, 104, 146) if index % 2 else (0, 125, 98)
        cv2.polylines(canvas, [pts], True, shade, thickness, cv2.LINE_AA)
        label = str(index)
        (w, h), base = cv2.getTextSize(label, font, scale, thickness)
        left, top = map(int, pts.min(axis=0))
        x = max(0, min(width - w - 5, left))
        y = max(0, min(height - h - base - 5, top - h - base - 4))
        cv2.rectangle(canvas, (x, y), (x + w + 4, y + h + base + 4), shade, -1)
        cv2.putText(canvas, label, (x + 2, y + h + 2), font, scale, (255, 255, 255),
                    thickness, cv2.LINE_AA)
    return canvas


def visualized_pages(ocr, source, directory, box_type, color='rgb'):
    """Read each file or PDF page only once, keeping visualizations separate."""
    from .inputs import iter_images
    directory.mkdir(parents=True, exist_ok=True)
    poly = box_type == 'poly'
    for index, (name, rgb) in enumerate(iter_images(source, color=color)):
        result = ocr(rgb, result_format='native')
        if ocr.task == 'det':
            boxes = result['polygons' if poly else 'quads']
        else:
            boxes = [row['polygon' if poly else 'quad'] for row in result['regions']]
        name = name or f'image_{index}'
        target = directory / (Path(name).name + '.png')
        if isinstance(source,
                      (str, Path)) and target.resolve() == Path(source).resolve():
            raise ValueError('Choose a different visualization output directory')
        Image.fromarray(draw_boxes(rgb, boxes)).save(target)
        yield name, result
