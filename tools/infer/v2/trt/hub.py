"""Resolve a pinned OpenOCRv2 snapshot and build or load only the requested stages."""
import json
import logging
from pathlib import Path, PurePosixPath
import re
from types import SimpleNamespace as NS

from .engines import (
    cache_directory,
    cached_plan,
    check_cublas,
    check_target,
    choose_mode,
    current_target,
    digest,
)

MODEL_ID = 'Yesianrohn/OpenOCRv2-TensorRT'
BASE_REVISION = '8737eab03a270d2707c0b8ae7ad62b21b55650c7'
_STAGES = {
    'ocr': ('detector', 'recognizer'),
    'det': ('detector', ),
    'rec': ('recognizer', )
}


def _variant(kind, precision, task='ocr'):
    kind, precision = str(kind).lower(), str(precision).lower()
    if kind not in ('ctc', 'ar') or precision not in ('fp32', 'fp16', 'int8', 'int4'):
        raise ValueError('Choose ctc or ar and one of fp32, fp16, int8, int4')
    if task not in _STAGES:
        raise ValueError("task must be 'ocr', 'det' or 'rec'")
    # Both recognizers use the same detector and basis. The CTC auxiliary
    # file contains the basis alone, avoiding a full AR decoder download.
    return f"{'ctc' if task == 'det' else kind}/{precision}"


def _safe_path(file):
    path = PurePosixPath(file['path'])
    if not path.parts or path.is_absolute() or '..' in path.parts or '\\' in str(
            path) or ':' in str(path):
        raise ValueError('Unsafe model path')
    return path


def _resolve(kind,
             precision,
             mode,
             target,
             *,
             task='ocr',
             model_id=MODEL_ID,
             revision='main',
             cache_dir=None,
             local_files_only=False,
             token=None):
    key = _variant(kind, precision, task)
    model_id = MODEL_ID if model_id is None else model_id
    local = model_id != MODEL_ID
    if local:
        directory = Path(model_id).expanduser()
        if not directory.is_dir():
            raise FileNotFoundError(
                f'Missing local TensorRT model directory: {directory}')
    if not local:
        from huggingface_hub import hf_hub_download
        options = dict(cache_dir=cache_dir,
                       token=token,
                       local_files_only=local_files_only)
        config = hf_hub_download(model_id, 'config.json', revision=revision, **options)
        directory = Path(config).parent
        if re.fullmatch('[0-9a-f]{40}', revision or '') and revision != directory.name:
            raise RuntimeError('Hub returned a different TensorRT model revision')
        revision = directory.name
        if not re.fullmatch('[0-9a-f]{40}', revision):
            raise RuntimeError('Cannot establish the immutable snapshot revision')
    meta = json.loads((directory / 'config.json').read_text(encoding='utf-8'))
    if (meta.get('format_version') != 1 or meta.get('base_revision') != BASE_REVISION or
            meta.get('model_type') != 'openocrv2_tensorrt'):
        raise ValueError(
            'Expected an OpenOCRv2 TensorRT snapshot with a compatible base version')
    v = meta['variants'][key]
    if key != _variant(v['kind'], v['precision']):
        raise ValueError('Model variant does not match the requested profile')

    stages = _STAGES[task]
    selected = choose_mode(mode, meta['runtime'], target)
    assets = v['files']
    sources = v.get('sources', {})
    if mode == 'auto' and selected == 'prebuilt' and (local or local_files_only):
        # A CPU-prefetched snapshot may only have the portable files.
        if (not all(r in assets and (directory / _safe_path(assets[r])).is_file()
                    for r in stages) and
                all(r in sources and (directory / _safe_path(sources[r])).is_file()
                    for r in stages)):
            selected = 'build'
    roles = ['metadata']
    if task != 'rec' or v['kind'] == 'ar':
        roles.append('aux')
    if any(r not in assets for r in roles):
        raise ValueError('The requested model metadata is missing')
    files = {r: assets[r] for r in roles}
    for r in stages:
        if selected == 'build':
            if r not in sources or sources[r].get('recipe', {}).get('role') != r:
                raise ValueError(
                    f'Missing or invalid {r} ONNX build settings in config.json')
            files[r] = sources[r]
        elif r in assets:
            files[r] = assets[r]
        else:
            raise ValueError(f'Missing {r} engine in config.json')

    paths = {}
    for role, file in files.items():
        path = _safe_path(file)
        if not local:
            cached = hf_hub_download(model_id, str(path), revision=revision, **options)
            if Path(cached) != directory / path:
                raise RuntimeError(
                    'TensorRT components came from different Hub snapshots')
        f = directory / path
        if not f.is_file():
            raise FileNotFoundError(
                f'Missing {path} for task={task!r}, engine={selected!r}. Prefetch the same profile.'
            )
        if f.stat().st_size != file['bytes'] or digest(f) != file['sha256']:
            raise RuntimeError(
                f'Failed integrity check for {path}. Check the local files or Hub cache.'
            )
        paths[role] = f
    return directory, v, selected, paths, revision


def download_model(kind='ctc',
                   precision='int8',
                   *,
                   task='ocr',
                   model_id=MODEL_ID,
                   revision='main',
                   cache_dir=None,
                   local_files_only=False,
                   engine='auto',
                   token=None):
    """Prefetch only the selected components. Auto uses ONNX on CPU-only hosts."""
    _variant(kind, precision, task)
    target = current_target() if engine == 'auto' else None
    return _resolve(kind,
                    precision,
                    engine,
                    target,
                    task=task,
                    model_id=model_id,
                    revision=revision,
                    cache_dir=cache_dir,
                    local_files_only=local_files_only,
                    token=token)[0]


def _load_stages(variant, paths, *, cuda_crops, graph_cache, encoder_graphs):
    """Instantiate the requested stages on the active CUDA device."""
    config = json.loads(paths['metadata'].read_text(encoding='utf-8'))
    detector = recognizer = None
    if 'aux' in paths:
        from safetensors.torch import load_file
        tensors = load_file(str(paths['aux']))
    if 'detector' in paths:
        from .pipeline import Detector
        from .upstream import modeling_openocrv2_det as detector_code
        det = NS(_source=detector_code,
                 basis=tensors.pop('basis').cuda(),
                 config=NS(decode_config=config['decode_config'],
                           image_size=variant['side']))
        detector = Detector(det, paths['detector'], cuda_crops=cuda_crops)
        if detector.image_size != variant['side']:
            raise RuntimeError('Detector and config.json have different input sizes')
    if 'recognizer' in paths:
        from .compact import make_recognizer
        kind = variant['kind']
        if kind == 'ar':
            from .upstream import modeling_openocrv2_rec_ar as recognizer_code
        else:
            from .upstream import modeling_openocrv2_rec_ctc as recognizer_code
        rec = NS(_source=recognizer_code,
                 characters=config['characters'],
                 config=NS(variant=kind))
        if kind == 'ar':
            from .ar_quant import restore_ar
            from .ar_int4 import restore_ar4
            # Recognition-only loads the same auxiliary file as OCR, but does
            # not instantiate a detector or copy its basis to the GPU.
            tensors.pop('basis', None)
            decoder = recognizer_code.AutoregressiveDecoder(in_channels=384,
                                                            **config['decoder'])
            decoder.load_state_dict(restore_ar(restore_ar4(tensors)), strict=True)
            rec.model = NS(decoder=decoder.eval().cuda())
        recognizer = make_recognizer(rec,
                                     paths['recognizer'],
                                     variant['widths'],
                                     graph_cache=graph_cache,
                                     encoder_graphs=encoder_graphs,
                                     ar_mode=variant['ar_mode'])
        if kind == 'ar':
            recognizer.rec.model.decoder = recognizer.graph.decoder
    return detector, recognizer


def load_models(kind='ctc',
                precision='int8',
                *,
                task='ocr',
                model_id=MODEL_ID,
                revision='main',
                cache_dir=None,
                local_files_only=False,
                engine='auto',
                engine_cache_dir=None,
                rebuild=False,
                encoder_graphs=0,
                graph_cache=128,
                cuda_crops=True,
                token=None):
    """Return (detector, recognizer), using None for any unrequested stage."""
    _variant(kind, precision, task)
    if rebuild:
        if engine not in ('auto', 'build'):
            raise ValueError("rebuild=True requires engine='auto' or 'build'")
        engine = 'build'
    target = current_target()
    check_target(target)
    if task != 'rec':
        check_cublas(target)
    from .runtime import PlanLoadError

    while True:
        _, variant, selected, paths, revision = _resolve(
            kind,
            precision,
            engine,
            target,
            task=task,
            model_id=model_id,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            token=token,
        )
        if selected == 'build':
            cache = cache_directory(engine_cache_dir, cache_dir)
            for role in _STAGES[task]:
                paths[role] = cached_plan(cache,
                                          target,
                                          variant['sources'][role],
                                          paths[role],
                                          rebuild=rebuild)
        try:
            return _load_stages(variant,
                                paths,
                                cuda_crops=cuda_crops,
                                graph_cache=graph_cache,
                                encoder_graphs=encoder_graphs)
        except PlanLoadError:
            if engine != 'auto' or selected != 'prebuilt' or not variant.get('sources'):
                raise
            # A single retry, pinned to the same commit. Exiting the exception
            # block releases any partially loaded engines before rebuilding.
            logging.getLogger(__name__).warning(
                'Prebuilt plan rejected. Building from the same revision.')
            engine = 'build'
