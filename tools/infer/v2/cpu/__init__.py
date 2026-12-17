# SPDX-License-Identifier: Apache-2.0
"""Task-specific loading of the Yesianrohn/OpenOCRv2-CPU ONNX models.

The detector uses the small CTC contour basis when loaded independently.
AR OCR already has that basis in its decoder weights, and CTC recognition
alone needs no auxiliary tensors.
"""
import hashlib
import json
import logging
import os
from pathlib import Path, PurePosixPath
import re

from . import pages
from .recognition import Recognizer
from .runtime import sessions

MODEL_ID = 'Yesianrohn/OpenOCRv2-CPU'
__all__ = ['load_models', 'download_model', 'MODEL_ID']
_COMMIT = re.compile(r'[0-9a-f]{40}')
DEFAULT_REVISION = '36b196a78beb0964a2714b638598170da871249b'
MODELSCOPE_ID = 'OpenOCRv2/OpenOCRv2-CPU'
_MANIFEST_SHA256 = 'e5e84abd8c25c5f98b3e18039b9b7b21c2e382e071885b932ca06ca7346f258c'
_LOGGER = logging.getLogger(__name__)


class _MirrorUnavailable(Exception):
    """The mirror did not return a requested file."""


def _modelscope_fetch(filename, directory, offline):
    expected = directory / filename
    if expected.is_file():
        return expected
    if offline:
        raise _MirrorUnavailable(f'{filename} is missing from the ModelScope cache')
    try:
        from modelscope.hub.file_download import model_file_download

        return Path(
            model_file_download(
                model_id=MODELSCOPE_ID,
                file_path=filename,
                revision='master',
                local_dir=str(directory),
            ))
    except Exception as error:
        # ModelScope SDK releases expose different transport and cache exceptions.
        raise _MirrorUnavailable(
            f'Unable to fetch {filename} from {MODELSCOPE_ID}') from error


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _inside(root, path):
    """Allow plain files and Hub cache symlinks to this repository's blobs."""
    target = path.resolve(strict=True)
    parent = root.resolve(strict=True)
    if target.is_relative_to(parent):
        return
    if (parent.parent.name == 'snapshots' and _COMMIT.fullmatch(parent.name) and
            target.parent == parent.parent.parent / 'blobs'):
        return
    raise ValueError(f'Model file escapes the snapshot: {path.name}')


def _validate_spec(spec):
    if not isinstance(spec, dict):
        raise ValueError('Invalid CPU model file entry')
    raw = spec.get('path')
    if not isinstance(raw, str) or not re.fullmatch(r'[A-Za-z0-9_./-]+', raw):
        raise ValueError('Invalid CPU model path')
    rel = PurePosixPath(raw)
    if (not rel.parts or raw != rel.as_posix() or rel.is_absolute() or
            '..' in rel.parts):
        raise ValueError(f'Unsafe CPU model path: {raw}')
    if (type(spec.get('bytes')) is not int or spec['bytes'] <= 0 or
            not isinstance(spec.get('sha256'), str) or
            not re.fullmatch(r'[0-9a-f]{64}', spec['sha256'])):
        raise ValueError(f'Invalid size or SHA-256 for {raw}')


def _verify(root, spec):
    path = root / spec['path']
    _inside(root, path)
    if not path.is_file() or path.stat().st_size != spec['bytes']:
        raise ValueError(f"Invalid size for {spec['path']}")
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != spec['sha256']:
        raise ValueError(f"SHA-256 mismatch for {spec['path']}")
    return path


def _snapshot(kind,
              precision,
              model_id,
              revision,
              cache_dir,
              local_files_only,
              task='ocr'):
    if task not in ('ocr', 'det', 'rec'):
        raise ValueError("task must be 'ocr', 'det' or 'rec'")
    if kind not in ('ctc', 'ar') or precision not in ('fp32', 'fp16', 'int8', 'int4'):
        raise ValueError('Choose ctc or ar and fp32, fp16, int8 or int4')
    remote = model_id is None or model_id == MODEL_ID
    if remote and revision == DEFAULT_REVISION:
        from huggingface_hub.constants import HF_HUB_CACHE, HF_HUB_OFFLINE

        cache = Path(cache_dir if cache_dir is not None else HF_HUB_CACHE)
        root = (cache / 'modelscope' / 'OpenOCRv2-CPU' /
                revision).expanduser().resolve()
        offline = local_files_only or HF_HUB_OFFLINE

        def mirror_fetch(filename):
            return _modelscope_fetch(filename, root, offline)

        try:
            config = mirror_fetch('config.json')
            _inside(root, config)
            if config != root / 'config.json' or hashlib.sha256(
                    config.read_bytes()).hexdigest() != _MANIFEST_SHA256:
                raise ValueError(
                    'ModelScope CPU manifest does not match the pinned OpenOCRv2 revision'
                )
            return _snapshot_files(root, kind, precision, task, mirror_fetch)
        except _MirrorUnavailable as error:
            if not offline:
                _LOGGER.warning('%s. Falling back to Hugging Face.', error)
    if remote:
        from huggingface_hub import hf_hub_download

        options = dict(cache_dir=cache_dir, local_files_only=local_files_only)
        config = hf_hub_download(MODEL_ID, 'config.json', revision=revision, **options)
        root = Path(config).parent
        if not _COMMIT.fullmatch(root.name):
            raise RuntimeError('Cannot identify the immutable CPU model revision')
        if isinstance(revision,
                      str) and _COMMIT.fullmatch(revision) and root.name != revision:
            raise RuntimeError('Hub returned a different CPU model revision')
        revision = root.name

        def fetch(name):
            return Path(hf_hub_download(MODEL_ID, name, revision=revision, **options))
    else:
        root = Path(model_id).expanduser()
        if not root.is_dir():
            raise FileNotFoundError(f'Missing local CPU model folder: {root}')
        fetch = None
    return _snapshot_files(root, kind, precision, task, fetch)


def _snapshot_files(root, kind, precision, task, fetch):
    _inside(root, root / 'config.json')
    doc = _read(root / 'config.json')
    if (not isinstance(doc, dict) or doc.get('format_version') != 1 or
            doc.get('model_type') != 'openocrv2_cpu'):
        raise ValueError('Expected an OpenOCRv2-CPU snapshot with format_version 1')

    # The detector is shared across recognizers. Never fetch an AR decoder for det.
    family = 'ctc' if task == 'det' else kind
    key = f'{family}/{precision}'
    var = doc.get('variants', {}).get(key)
    if (not isinstance(var, dict) or var.get('kind') != family or
            var.get('precision') != precision):
        raise ValueError(f'Missing or invalid CPU model variant {key}')
    files = var.get('files')
    if not isinstance(
            files, dict) or set(files) != {'aux', 'metadata', 'detector', 'recognizer'}:
        raise ValueError('Incomplete CPU model manifest')
    roles = ['metadata']
    if task != 'rec':
        roles.append('detector')
    if task != 'det':
        roles.append('recognizer')
    if task != 'rec' or kind == 'ar':
        roles.append('aux')
    for role in roles:
        _validate_spec(files[role])

    paths = {}
    for role in roles:
        spec = files[role]
        if fetch is not None and fetch(spec['path']) != root / spec['path']:
            raise RuntimeError('CPU components came from different model snapshots')
        paths[role] = _verify(root, spec)
    return root, var, paths


def download_model(kind='ctc',
                   precision='int8',
                   *,
                   task='ocr',
                   model_id=None,
                   revision=DEFAULT_REVISION,
                   cache_dir=None,
                   local_files_only=False):
    """Prefetch and validate only this task's files, without creating sessions."""
    return _snapshot(kind, precision, model_id, revision, cache_dir, local_files_only,
                     task)[0]


class Detector:

    def __init__(self, run, basis, decode_config, side):
        self.run, self.basis = run, basis
        self.config, self.side = decode_config, side

    def detect(self, rgb):
        x, scale, content = pages.prepare(rgb, self.side)
        return pages.decode(self.run(x), self.basis, self.config, content, scale)

    def ocr(self,
            image,
            rec,
            *,
            color='rgb',
            reading_order='layout',
            deduplicate=True,
            drop_score=None,
            batch_size=32):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        rgb = pages.read_image(image, color)
        crops, sidecar = pages.crops(rgb, self.detect(rgb))
        results = []
        for i in range(0, len(crops), batch_size):
            results.extend(rec(crops[i:i + batch_size]))
        if drop_score is None:
            drop_score = 0.60 if rec.kind == 'ctc' else 0.55
        return pages.assemble(sidecar, results, reading_order, deduplicate, drop_score)


def load_models(kind='ctc',
                precision='int8',
                *,
                task='ocr',
                model_id=None,
                revision=DEFAULT_REVISION,
                cache_dir=None,
                local_files_only=False,
                backend='auto',
                num_threads=4,
                batch_size=8,
                use_gpu='auto'):
    """Return (detector, recognizer), with None in each unused slot."""
    _, var, paths = _snapshot(kind, precision, model_id, revision, cache_dir,
                              local_files_only, task)
    meta = _read(paths['metadata'])
    aux = {}
    if 'aux' in paths:
        from safetensors.numpy import load_file

        aux = load_file(str(paths['aux']))
    models = [name for name in ('detector', 'recognizer') if name in paths]
    engine, runners = sessions(backend, [paths[name] for name in models], num_threads,
                               use_gpu)
    runs = dict(zip(models, runners, strict=True))
    det = rec = None
    if 'detector' in runs:
        det = Detector(runs['detector'], aux.pop('basis'), meta['decode_config'],
                       var['side'])
        det.backend = engine
    if 'recognizer' in runs:
        rec = Recognizer(kind, runs['recognizer'], meta, aux, var['widths'], batch_size,
                         num_threads)
        rec.backend = engine
    return det, rec
