# SPDX-License-Identifier: Apache-2.0
"""Expand OpenOCRv2 inputs into individual, named RGB pages."""
from io import BytesIO
from os import PathLike
from pathlib import Path

_EXTENSIONS = {
    '.bmp',
    '.gif',
    '.jpeg',
    '.jpg',
    '.pdf',
    '.png',
    '.rgb',
    '.tif',
    '.tiff',
    '.webp',
}


def _is_pdf(source):
    if isinstance(source, Path):
        return source.suffix.lower() == '.pdf'
    if isinstance(source, BytesIO):
        source = source.getbuffer()
    return isinstance(source, (bytes, bytearray, memoryview)) and bytes(
        source[:32]).lstrip().startswith(b'%PDF-')


def is_multi(source):
    """Even a one-page PDF, single-item list or directory yields a list."""
    if isinstance(source, (str, PathLike)):
        source = Path(source).expanduser()
        return source.is_dir() or _is_pdf(source)
    return isinstance(source, (list, tuple)) or _is_pdf(source)


def _pdf_pages(source):
    try:
        import pymupdf as fitz
    except ImportError:
        try:
            import fitz  # PyMuPDF before 1.24
        except ImportError as exc:
            raise ImportError(
                'PDF input requires PyMuPDF. Install it with pip install pymupdf'
            ) from exc
    import numpy as np

    if isinstance(source, Path):
        name, document = source.name, fitz.open(str(source))
    else:
        stream = bytes(source) if isinstance(source, memoryview) else source
        name, document = 'input.pdf', fitz.open(stream=stream, filetype='pdf')
    with document:
        for index, page in enumerate(document):
            # Match the original 2000 px threshold without rendering large pages twice.
            scale = 1 if 2 * max(page.rect.width, page.rect.height) > 2000 else 2
            pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale),
                                  colorspace=fitz.csRGB,
                                  alpha=False)
            rgb = np.frombuffer(pix.samples,
                                dtype=np.uint8).reshape(pix.height, pix.width, 3)
            del pix
            yield f'{name}_{index}', rgb


def iter_images(source, color='rgb'):
    """Yield (basename or None, RGB array), rendering PDFs one page at a time."""
    if color not in ('rgb', 'bgr'):
        raise ValueError("color must be 'rgb' or 'bgr'")
    if isinstance(source, (list, tuple)):
        for item in source:
            yield from iter_images(item, color)
        return
    if isinstance(source, (str, PathLike)):
        source = Path(source).expanduser()
        if source.is_dir():
            for path in sorted(source.iterdir(), key=lambda p: p.name):
                if path.suffix.lower() in _EXTENSIONS and path.is_file():
                    yield from iter_images(path, color)
            return
    if _is_pdf(source):
        yield from _pdf_pages(source)
        return
    from .cpu.pages import read_image

    name = source.name if isinstance(source, Path) else None
    yield name, read_image(source, color=color)
