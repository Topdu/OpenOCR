"""Resolve compatible plans. Compile a checked ONNX graph once per GPU and toolchain."""
from hashlib import sha256
from importlib import metadata
import json
import logging
from pathlib import Path
import platform
from tempfile import NamedTemporaryFile

log = logging.getLogger(__name__)


def digest(path):
    h = sha256()
    with Path(path).open('rb') as src:
        for block in iter(lambda: src.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _trt_cuda_major(version):
    # Non-pip installations do not necessarily ship Python package metadata.
    majors = set()
    for major in (11, 12, 13):
        for component in ('bindings', 'libs'):
            try:
                package = metadata.version(f'tensorrt-cu{major}-{component}')
            except metadata.PackageNotFoundError:
                continue
            if package.split('+')[0] == version.split('+')[0]:
                majors.add(major)
    if len(majors) > 1:
        raise RuntimeError(
            'Multiple TensorRT CUDA packages detected. Install one CUDA family in a clean environment.'
        )
    return next(iter(majors), None)


def current_target():
    """Return None on download-only machines without the GPU runtime."""
    try:
        import torch
        if not torch.cuda.is_available() or not torch.version.cuda:
            return None
        import tensorrt as trt
    except (ImportError, OSError):
        return None
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    target = dict(device=props.name,
                  capability=[props.major, props.minor],
                  multiprocessors=props.multi_processor_count,
                  tensorrt=trt.__version__,
                  cuda_major=int(torch.version.cuda.split('.')[0]),
                  cuda=torch.version.cuda,
                  platform=platform.system().lower() + '-' + platform.machine().lower())
    major = _trt_cuda_major(trt.__version__)
    if major is not None and major != target['cuda_major']:
        raise RuntimeError(
            f'TensorRT uses CUDA {major}, PyTorch uses CUDA {torch.version.cuda}. '
            'Install matching CUDA packages for TensorRT and PyTorch.')
    return target


def choose_mode(mode, runtime, target):
    if mode not in ('auto', 'build', 'prebuilt'):
        raise ValueError("engine must be 'auto', 'build' or 'prebuilt'")
    matches = target is not None and all(
        target.get(k) == runtime[k]
        for k in ('device', 'capability', 'tensorrt',
                  'platform')) and target.get('cuda_major') == runtime.get(
                      'cuda_major', 11)
    if mode == 'prebuilt' and target is not None and not matches:
        raise RuntimeError(
            "The prebuilt plans do not match this GPU or software stack. Use engine='auto' or 'build'."
        )
    if mode == 'auto':
        return 'prebuilt' if matches else 'build'
    return mode


def check_target(target):
    if not target:
        raise RuntimeError(
            'Install CUDA-enabled PyTorch and TensorRT 10.x on a supported NVIDIA GPU. '
            'For CPU-only prefetch, use download_model().')
    if target['platform'] != 'linux-x86_64':
        raise RuntimeError(
            'This release uses the Linux x86-64 CUDA driver and TensorRT plugins.')
    parts = target['tensorrt'].split('.')
    if int(parts[0]) != 10 or int(parts[1]) < 8:
        raise RuntimeError(
            'Use TensorRT 10.8 or a newer 10.x release compatible with the selected GPU.'
        )
    if tuple(target['capability']) < (7, 5):
        raise RuntimeError(
            'This deployment requires an NVIDIA GPU with compute capability 7.5 or newer.'
        )
    if target['capability'][0] >= 10 and tuple(map(
            int, target['cuda'].split('.')[:2])) < (12, 8):
        raise RuntimeError(
            'Use PyTorch with CUDA 12.8 or newer and a matching TensorRT build for this GPU.'
        )


def check_cublas(target):
    # The deformable convolution plugin loads cuBLAS dynamically during inference.
    import ctypes
    name = f"libcublas.so.{target['cuda_major']}"
    try:
        ctypes.CDLL(name)
    except OSError as exc:
        raise RuntimeError(
            f'The detector plugin requires {name}. Check the CUDA libraries '
            'and install matching PyTorch and TensorRT builds.') from exc


def cache_directory(engine_cache_dir, cache_dir):
    if engine_cache_dir is not None:
        return Path(engine_cache_dir).expanduser()
    if cache_dir is None:
        from huggingface_hub.constants import HF_HOME
        cache_dir = HF_HOME
    return Path(cache_dir).expanduser() / 'openocrv2_tensorrt' / 'engines'


def cache_key(target, spec):
    # No device ordinal or PCI bus ID. Identical GPUs can reuse builds.
    key = dict(format=1, hardware=target, source=spec['sha256'], recipe=spec['recipe'])
    return sha256(json.dumps(key, sort_keys=True,
                             separators=(',', ':')).encode()).hexdigest()


def cached_plan(directory, target, spec, source, *, rebuild=False):
    """Serialize concurrent builds, including those in other worker processes."""
    import fcntl
    from .builder import build_engine
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True, mode=0o700)
    if spec['recipe']['role'] not in ('detector', 'recognizer'):
        raise ValueError('Invalid TensorRT engine cache role')
    key = cache_key(target, spec)
    stem = spec['recipe']['role'] + '-' + key
    path = directory / (stem + '.plan')
    checksum = directory / (stem + '.sha256')
    with (directory / (stem + '.lock')).open('a+b') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if (not rebuild and path.is_file() and path.stat().st_size and
                checksum.is_file() and
                checksum.read_bytes().strip() == digest(path).encode('ascii')):
            log.info('Reusing local TensorRT engine %s', path)
            return path
        log.warning(
            'Building %s for %s with TensorRT %s. First use can take several minutes.',
            spec['path'], target['device'], target['tensorrt'])
        build_engine(source, path, recipe=spec['recipe'])
        with NamedTemporaryFile(dir=directory, delete=False) as output:
            tmp = Path(output.name)
            output.write((digest(path) + '\n').encode('ascii'))
        try:
            tmp.replace(checksum)
        finally:
            tmp.unlink(missing_ok=True)
        return path
