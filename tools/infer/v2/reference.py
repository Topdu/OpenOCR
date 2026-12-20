"""OpenOCRv2 FP32 reference models using the bundled PyTorch implementation.

Only configuration and SafeTensors data are loaded from a model directory or
the Hub. Never import code from a snapshot or evaluate its auto_map entries.
"""
from hashlib import sha256
import json
from pathlib import Path

MODEL_ID = 'Yesianrohn/OpenOCRv2'
REVISION = '8737eab03a270d2707c0b8ae7ad62b21b55650c7'

# Fingerprints of the published parameters and configuration (including the
# full recognition vocabularies). Alternate revisions must have compatible data.
_CHECKSUMS = {
    'det': {
        'config.json':
        '2691298a325b947501ed7604385fa57e25797dde5db4ac1e72ef64e2391d24c3',
        'model.safetensors':
        '80583f18760ebf1d4280a7889afd8c30198709b2bc445dc58504cf95f972b782',
    },
    'rec_ctc': {
        'config.json':
        'e74fda3c8a98ff632346cd9edda1cf494147bf757d3eff0fc2b227c987a2f8a0',
        'model.safetensors':
        '6fc673c155236dcd019e93569ad42a09eebca6f657296afd8d4e61f5a925d2aa',
    },
    'rec_ar': {
        'config.json':
        '2d2ddacc0ccf79b3c3c660176426705038cec8f868dd81d8a8c79b7065593ce4',
        'model.safetensors':
        'a7b3c3276dcb7e2341da435e38ce878b986b19174e9e61ab7c3c347f02f3b0a1',
    },
}


def _parts(kind, precision, task):
    if precision != 'fp32':
        raise ValueError("The PyTorch reference backend requires precision='fp32'")
    if kind not in ('ctc', 'ar'):
        raise ValueError("kind must be 'ctc' or 'ar'")
    if task not in ('ocr', 'det', 'rec'):
        raise ValueError("task must be 'ocr', 'det' or 'rec'")
    if task == 'det':
        return ('det', )
    if task == 'rec':
        return ('rec_' + kind, )
    return ('det', 'rec_' + kind)


def _verify(path, expected):
    if not path.is_file():
        raise FileNotFoundError(f'Missing OpenOCRv2 reference file: {path}')
    h = sha256()
    if path.suffix == '.json':
        # A local Git checkout may use Windows line endings.
        h.update(path.read_bytes().replace(b'\r\n', b'\n'))
    else:
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                h.update(block)
    if h.hexdigest() != expected:
        raise ValueError(
            f'OpenOCRv2 SHA-256 mismatch for {path}. Expected data from {REVISION}.')


def download_model(kind='ctc',
                   precision='fp32',
                   *,
                   task='ocr',
                   model_id=None,
                   revision=REVISION,
                   cache_dir=None,
                   local_files_only=False):
    """Verify the files for one task, without loading PyTorch or model code."""
    parts = _parts(kind, precision, task)
    local = model_id is not None and model_id != MODEL_ID
    if local:
        root = Path(model_id).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(
                f'Missing local OpenOCRv2 reference directory: {root}')
    else:
        from huggingface_hub import hf_hub_download

        root = None
        revision = revision or REVISION
    for part in parts:
        for filename, expected in _CHECKSUMS[part].items():
            if not local:
                path = Path(
                    hf_hub_download(
                        MODEL_ID,
                        f'{part}/{filename}',
                        revision=revision,
                        cache_dir=cache_dir,
                        local_files_only=local_files_only,
                    ))
                if root is None:
                    # Keep the snapshot path, not the resolved symlink to blobs.
                    root = path.parents[1]
                    if len(revision) == 40 and all(
                            c in '0123456789abcdef'
                            for c in revision) and root.name != revision:
                        raise RuntimeError(
                            'Hub returned a different OpenOCRv2 reference revision')
                    revision = root.name
                if path != root / part / filename:
                    raise RuntimeError(
                        'Hub returned inconsistent OpenOCRv2 snapshot paths')
            _verify(root / part / filename, expected)
    return root


def _load(root, part, device):
    from safetensors.torch import load_file

    if part == 'det':
        from .trt.upstream import modeling_openocrv2_det as source

        config_cls = source.OpenOCRv2DetConfig
        model_cls = source.OpenOCRv2DetModel
    elif part == 'rec_ctc':
        from .trt.upstream import modeling_openocrv2_rec_ctc as source

        config_cls = source.OpenOCRv2RecConfig
        model_cls = source.OpenOCRv2RecCTCModel
    else:
        from .trt.upstream import modeling_openocrv2_rec_ar as source

        config_cls = source.OpenOCRv2RecConfig
        model_cls = source.OpenOCRv2RecARModel
    folder = root / part
    config = config_cls(**json.loads((folder /
                                      'config.json').read_text(encoding='utf-8')))
    model = model_cls(config).float()
    model.load_state_dict(load_file(str(folder / 'model.safetensors')), strict=True)
    model._source = source
    return model.eval().to(device)


def load_models(kind='ctc',
                precision='fp32',
                *,
                task='ocr',
                model_id=None,
                revision=REVISION,
                cache_dir=None,
                local_files_only=False,
                use_gpu='auto',
                num_threads=4):
    """Return a (detector, recognizer) pair, with None for unused components.

    A CPU thread limit applies to the process-wide PyTorch intra-op pool.
    Pass num_threads=None to keep the caller's existing thread setting.
    """
    parts = _parts(kind, precision, task)
    gpu = str(use_gpu).lower()
    if gpu not in ('auto', 'true', 'false'):
        raise ValueError("use_gpu must be 'auto', 'true' or 'false'")
    if num_threads is not None and (type(num_threads) is not int or num_threads <= 0):
        raise ValueError('num_threads must be a positive integer or None')
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            'Install "openocr-python[v2-torch]" for the PyTorch backend') from exc
    use_cuda = gpu != 'false' and torch.cuda.is_available()
    if gpu == 'true' and not use_cuda:
        raise RuntimeError(
            'use_gpu=True requires a CUDA-capable PyTorch installation and GPU')
    root = download_model(kind,
                          precision,
                          task=task,
                          model_id=model_id,
                          revision=revision,
                          cache_dir=cache_dir,
                          local_files_only=local_files_only)
    if not use_cuda and num_threads is not None and torch.get_num_threads(
    ) != num_threads:
        torch.set_num_threads(num_threads)
    device = torch.device('cuda' if use_cuda else 'cpu')
    try:
        models = {part: _load(root, part, device) for part in parts}
    except ImportError as exc:
        raise ImportError(
            'Install "openocr-python[v2-torch]" for the PyTorch backend') from exc
    return models.get('det'), models.get('rec_' + kind)
