"""Resolve the model family before fetching any artifacts."""
import importlib.util
import json
from pathlib import Path
import sys

_REVISIONS = {
    'cpu': '36b196a78beb0964a2714b638598170da871249b',
    'tensorrt': '2fcc2def00e4787cc17690d87abbb198c6ebe3b0',
    'torch': '8737eab03a270d2707c0b8ae7ad62b21b55650c7',
}
_REPOS = {
    'Yesianrohn/OpenOCRv2-CPU': 'cpu',
    'Yesianrohn/OpenOCRv2-TensorRT': 'tensorrt',
    'Yesianrohn/OpenOCRv2': 'torch',
}


def _family(path):
    if not path.is_dir():
        raise FileNotFoundError(f'Expected a local OpenOCRv2 model directory: {path}')
    config = path / 'config.json'
    if config.is_file():
        name = json.loads(config.read_text(encoding='utf-8')).get('model_type')
        if name == 'openocrv2_cpu':
            return 'cpu'
        if name == 'openocrv2_tensorrt':
            return 'tensorrt'
    if any((path / p / 'config.json').is_file() for p in ('det', 'rec_ctc', 'rec_ar')):
        return 'torch'
    raise ValueError(f'Unknown OpenOCRv2 model directory: {path}')


def _missing_gpu_dependencies():
    return [
        name for name in ('tensorrt', 'torch', 'transformers', 'safetensors')
        if importlib.util.find_spec(name) is None
    ]


def onnx_paths(det_path, rec_path, model_dir, kind, precision, task):
    """Resolve V1-style paths against the manifest containing V2's vocabulary and basis."""
    paths = {
        role: Path(path).expanduser().absolute()
        for role, path in (('detector', det_path), ('recognizer', rec_path))
        if path is not None
    }
    if task == 'rec' and det_path is not None or task == 'det' and rec_path is not None:
        raise ValueError('Provide model paths only for the requested task')
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    if model_dir is None:
        model_dir = next((folder for folder in next(iter(paths.values())).parents
                          if (folder / 'config.json').is_file()), None)
    if model_dir is None or _family(Path(model_dir).expanduser()) != 'cpu':
        raise ValueError(
            'V2 ONNX files must belong to an OpenOCRv2 ONNX snapshot with config.json')
    root = Path(model_dir).expanduser().absolute()
    variants = json.loads(
        (root / 'config.json').read_text(encoding='utf-8'))['variants']
    for profile in ([precision] if precision else ['int8', 'fp16', 'fp32', 'int4']):
        for decoder in ([kind] if kind else ['ctc', 'ar']):
            variant = variants.get(f'{decoder}/{profile}')
            if variant and all(root / variant['files'][r]['path'] == p
                               for r, p in paths.items()):
                return root, decoder, profile
    raise ValueError(
        'ONNX paths, kind and precision must match a single OpenOCRv2 snapshot')


def select(task, kind, precision, backend, use_gpu, model_dir, model_id, revision,
           cache_dir, auto_download, engine):
    if sys.version_info < (3, 10):
        raise RuntimeError('OpenOCRv2 requires Python 3.10+ and a compatible runtime')
    if task not in ('ocr', 'det', 'rec') or kind not in ('ctc', 'ar'):
        raise ValueError("Choose task='ocr', 'det' or 'rec' and kind='ctc' or 'ar'")
    if backend == 'onnx':
        backend = 'ort'
    if backend not in ('auto', 'ort', 'openvino', 'tensorrt', 'torch'):
        raise ValueError('backend must be auto, onnx, ort, openvino, tensorrt or torch')
    gpu = str(use_gpu).lower()
    if gpu not in ('auto', 'true', 'false') or type(auto_download) is not bool:
        raise ValueError(
            "use_gpu must be 'auto', True or False and auto_download must be boolean")
    if engine not in ('auto', 'build', 'prebuilt'):
        raise ValueError('engine must be auto, build or prebuilt')
    if model_dir is not None and model_id is not None:
        raise ValueError('Choose only one of model_dir and model_id')
    if model_dir is not None:
        model_id = Path(model_dir).expanduser().resolve()
        required = _family(model_id)
    elif model_id is not None:
        if model_id not in _REPOS:
            raise ValueError(
                'Unknown model_id. Use an official Hub ID or model_dir for local files')
        required = _REPOS[model_id]
    else:
        required = None
    # "cpu" names the shared ONNX model repository. The execution device
    # is selected independently when ONNX Runtime opens each verified graph.
    if backend == 'auto':
        backend = required if required in ('torch', 'tensorrt') else 'ort'
    family = 'cpu' if backend in ('ort', 'openvino') else backend
    if required and family != required:
        raise ValueError(f'The supplied model requires the {required} backend')
    if backend == 'openvino' and gpu == 'true':
        raise ValueError(
            "The OpenVINO profile uses CPU. Select backend='onnx' for GPU.")
    if family == 'tensorrt' and gpu == 'false':
        raise ValueError('TensorRT requires GPU access')
    if engine != 'auto' and family != 'tensorrt':
        raise ValueError('engine only applies to TensorRT')
    if precision is None:
        precision = 'fp32' if family == 'torch' else 'int8'
    if precision not in ('fp32', 'fp16', 'int8', 'int4'):
        raise ValueError('precision must be fp32, fp16, int8 or int4')
    if family == 'torch' and precision != 'fp32':
        raise ValueError("The PyTorch reference backend requires precision='fp32'")
    opts = dict(kind=kind,
                precision=precision,
                task=task,
                model_id=model_id,
                revision=revision or _REVISIONS[family],
                cache_dir=cache_dir,
                local_files_only=not auto_download)
    if family == 'cpu':
        from . import cpu as runtime
    elif family == 'torch':
        from . import reference as runtime
    else:
        from . import trt as runtime
        opts['engine'] = engine
    return runtime, family, backend, opts


def load(runtime, family, backend, opts, *, num_threads, use_gpu, engine_cache_dir,
         rebuild, encoder_graphs, rec_batch_num):
    if family != 'tensorrt' and (engine_cache_dir is not None or rebuild or
                                 encoder_graphs):
        raise ValueError(
            'engine_cache_dir, rebuild and encoder_graphs require the TensorRT backend')
    if family == 'cpu':
        if importlib.util.find_spec('safetensors') is None or importlib.util.find_spec(
                'threadpoolctl') is None:
            raise ImportError(
                'Install openocr-python with dependencies for OpenOCRv2 inference')
        args = dict(backend=backend,
                    use_gpu=use_gpu,
                    num_threads=num_threads,
                    batch_size=min(rec_batch_num, 8))
    elif family == 'torch':
        args = dict(use_gpu=use_gpu, num_threads=num_threads)
    else:
        missing = _missing_gpu_dependencies()
        if missing:
            raise ImportError(
                f"Missing GPU dependencies: {', '.join(missing)}. "
                'Install openocr-python[v2-trt] and matching CUDA PyTorch and TensorRT 10.x'
            )
        args = dict(engine_cache_dir=engine_cache_dir,
                    rebuild=rebuild,
                    encoder_graphs=encoder_graphs)
    return runtime.load_models(**opts, **args)
