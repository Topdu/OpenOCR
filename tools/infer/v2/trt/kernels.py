"""Inference-only CUDA kernels for Linux. Compile on first use, before graph capture."""

import ctypes as C
from functools import lru_cache
from pathlib import Path
from threading import RLock

import torch

_ptr, _i, _u, _s = C.c_void_p, C.c_int, C.c_uint, C.c_char_p
_lock = RLock()


def _bind(lib, name, *types):
    fn = getattr(lib, name)
    fn.argtypes = types
    fn.restype = _i
    return fn


def _check(code, name):
    if code:
        raise RuntimeError(f'{name} failed with error {code}')


@lru_cache(maxsize=1)
def _load_nvrtc():
    # PyTorch pip CUDA wheels install their libraries in a sibling nvidia package.
    root = Path(torch.__file__).resolve().parents[1] / 'nvidia'
    family = int(torch.version.cuda.split('.')[0])
    soname = 'libnvrtc.so.11.2' if family == 11 else f'libnvrtc.so.{family}'
    candidates = []
    for directory in (root / 'cuda_nvrtc/lib', root / f'cu{family}/lib'):
        candidates.extend(sorted(directory.glob(soname + '*')))
    candidates.extend([soname, 'libnvrtc.so'])
    for candidate in candidates:
        try:
            nv = C.CDLL(str(candidate))
            major, minor = _i(), _i()
            version = _bind(nv, 'nvrtcVersion', C.POINTER(_i), C.POINTER(_i))
            if version(C.byref(major), C.byref(minor)) == 0 and major.value == family:
                return nv
        except (OSError, AttributeError):
            continue
    raise RuntimeError(
        f'Missing NVRTC for CUDA {family}. Install NVRTC matching PyTorch CUDA.')


def _ptx_arch(nv, major, minor):
    # PTX from a lower virtual architecture can be JIT compiled on a newer GPU.
    count = _i()
    _check(
        _bind(nv, 'nvrtcGetNumSupportedArchs', C.POINTER(_i))(C.byref(count)),
        'nvrtcGetNumSupportedArchs')
    archs = (_i * count.value)()
    _check(
        _bind(nv, 'nvrtcGetSupportedArchs', C.POINTER(_i))(archs),
        'nvrtcGetSupportedArchs')
    supported = [value for value in archs if value <= major * 10 + minor]
    if not supported:
        raise RuntimeError(
            f'Your NVRTC package does not support compute capability {major}.{minor}.')
    return max(supported)


@lru_cache(maxsize=None)
def _ptx(major, minor, filename, precise):
    nv = _load_nvrtc()
    create = _bind(nv, 'nvrtcCreateProgram', C.POINTER(_ptr), _s, _s, _i, _ptr, _ptr)
    compile_program = _bind(nv, 'nvrtcCompileProgram', _ptr, _i, C.POINTER(_s))
    destroy = _bind(nv, 'nvrtcDestroyProgram', C.POINTER(_ptr))
    prog = _ptr()
    source = Path(__file__).with_name(filename).read_bytes()
    _check(create(C.byref(prog), source, filename.encode(), 0, None, None),
           'nvrtcCreateProgram')

    def read_result(kind):
        size = C.c_size_t()
        name = 'nvrtcGet' + kind
        _check(
            _bind(nv, name + 'Size', _ptr, C.POINTER(C.c_size_t))(prog, C.byref(size)),
            name + 'Size')
        data = C.create_string_buffer(size.value)
        _check(_bind(nv, name, _ptr, _ptr)(prog, data), name)
        return data.value

    try:
        arch = _ptx_arch(nv, major, minor)
        flags = [f'--gpu-architecture=compute_{arch}'.encode(), b'--std=c++14']
        if precise:
            flags.append(b'--fmad=false')
        options = (_s * len(flags))(*flags)
        status = compile_program(prog, len(options), options)
        if status:
            log = read_result('ProgramLog').decode(errors='replace')
            raise RuntimeError(f'NVRTC compilation failed ({status})\n{log}')
        return read_result('PTX')
    finally:
        destroy(C.byref(prog))


@lru_cache(maxsize=1)
def _driver():
    driver = C.CDLL('libcuda.so.1')
    _bind(driver, 'cuCtxGetCurrent', C.POINTER(_ptr))
    _bind(driver, 'cuModuleLoadData', C.POINTER(_ptr), _s)
    _bind(driver, 'cuModuleGetFunction', C.POINTER(_ptr), _ptr, _s)
    _bind(driver, 'cuLaunchKernel', _ptr, _u, _u, _u, _u, _u, _u, _u, _ptr, _ptr, _ptr)
    return driver


@lru_cache(maxsize=None)
def _functions(device, context, filename, names, precise=True):
    # CUDA modules belong to a context. Keep these alive for graph replay.
    driver = _driver()
    module = _ptr()
    ptx = _ptx(*torch.cuda.get_device_capability(device), filename, precise)
    _check(driver.cuModuleLoadData(C.byref(module), ptx), 'cuModuleLoadData')
    functions = {}
    for name in names:
        func = _ptr()
        _check(driver.cuModuleGetFunction(C.byref(func), module, name.encode()), name)
        functions[name] = func
    return functions


def _launch(name, inputs, outputs, blocks, threads, *scalars):
    device = inputs[0].device
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        driver = _driver()
        context = _ptr()
        _check(driver.cuCtxGetCurrent(C.byref(context)), 'cuCtxGetCurrent')
        if not context.value:
            raise RuntimeError('No active CUDA context')
        with _lock:
            kernel = _functions(device,
                                context.value,
                                'kernels.cu', ('ctc_top1_f32', 'polygon_decode_f32'),
                                precise=False)[name]
        for tensor in inputs:
            tensor.record_stream(stream)
        params = [_ptr(x.data_ptr()) for x in inputs + outputs] + list(scalars)
        args = (_ptr * len(params))(*(C.addressof(x) for x in params))
        _check(
            driver.cuLaunchKernel(kernel, blocks, 1, 1, threads, 1, 1, 0,
                                  stream.cuda_stream, args, None), name)


def _validate(tensor, dtype, name):
    if not (tensor.is_cuda and tensor.dtype == dtype and tensor.is_contiguous()):
        raise ValueError(f'{name} must be contiguous CUDA {dtype}')


def ctc_top1(logits):
    """Return FP32 top probabilities and int32 first-max IDs for [B,T,V] logits."""
    _validate(logits, torch.float32, 'logits')
    if logits.ndim != 3 or not 0 < logits.size(-1) <= 20480:
        raise ValueError('Expected logits [B,T,V] with 1 <= V <= 20480')
    b, t, v = logits.shape
    scores = torch.empty((b, t), dtype=torch.float32, device=logits.device)
    ids = torch.empty((b, t), dtype=torch.int32, device=logits.device)
    if b * t:
        _launch('ctc_top1_f32', (logits, ), (scores, ids), b * t, 512, _i(v))
    return scores, ids


def polygon_decode(coeff, basis, indices, stride):
    """Decode selected flat spatial indices to FP32 [N,28]. Invalid indices yield NaNs."""
    _validate(coeff, torch.float32, 'coeff')
    _validate(basis, torch.float32, 'basis')
    _validate(indices, torch.int64, 'indices')
    if coeff.device != basis.device or coeff.device != indices.device:
        raise ValueError('All inputs must be on the same CUDA device')
    if coeff.ndim != 4 or coeff.shape[:2] != (1, 14) or basis.shape != (14, 28):
        raise ValueError('Expected coeff [1,14,H,W] and basis [14,28]')
    h, w = coeff.shape[-2:]
    n = indices.numel()
    if indices.ndim != 1 or n > (2 ** 31 -
                                 1) // 28 or not 0 < h * w <= (2 ** 31 - 1) // 14:
        raise ValueError('Invalid spatial extent or index vector')
    out = torch.empty((n, 28), dtype=torch.float32, device=coeff.device)
    if n:
        _launch('polygon_decode_f32', (coeff, basis, indices), (out, ), (n + 3) // 4,
                128, _i(n), _i(w), _i(h * w), C.c_float(stride))
    return out
