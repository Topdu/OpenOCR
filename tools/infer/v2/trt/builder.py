"""Build and inspect OpenOCRv2 plans locally on the active PyTorch CUDA device."""

from pathlib import Path
from tempfile import NamedTemporaryFile

_DET_INPUT = (1, 3, 1600, 1600)
_DET_OUTPUTS = {
    'dense_logits': (1, 1, 400, 400),
    'sparse_logits': (1, 1, 400, 400),
    'sparse_coefficients': (1, 14, 400, 400),
}
_REC_PROFILE = ((1, 3, 32, 64), (4, 3, 32, 160), (8, 3, 32, 640))


def _settings(recipe):
    role, precision = recipe.get('role'), recipe.get('precision')
    level = recipe.get('level', 1)
    workspace = recipe.get('workspace_mib', 2048)
    if role not in ('detector', 'recognizer'):
        raise ValueError(f'Unknown TensorRT model role {role!r}')
    if precision not in ('fp32', 'fp16', 'mixed', 'int8', 'int4'):
        raise ValueError(f'Unknown TensorRT build precision {precision!r}')
    if type(level) is not int or level not in (1, 2, 3):
        raise ValueError('TensorRT optimization level must be 1, 2 or 3')
    if type(workspace) is not int or workspace <= 0:
        raise ValueError('workspace_mib must be a positive integer')
    return role, precision, level, workspace


def _check_io(trt, role, inputs, outputs):
    """Check the shared ONNX/engine contract before running any inference."""
    expected = _DET_INPUT if role == 'detector' else (-1, 3, 32, -1)
    if inputs != {'images': (expected, trt.float32)}:
        raise ValueError(f'Expected FP32 images {expected}, received {inputs}')
    if role == 'detector':
        valid_names = outputs.keys() == _DET_OUTPUTS.keys()
    else:
        valid_names = set(outputs) in ({'logits'}, {'memory'})
    if not valid_names or any(dtype != trt.float32 for dtype in outputs.values()):
        raise ValueError(f'Unexpected {role} outputs {outputs}')


def _configure(trt, net, config, precision):
    config.clear_flag(trt.BuilderFlag.TF32)
    if precision == 'fp32':
        return
    config.set_flag(trt.BuilderFlag.FP16)
    if precision == 'fp16':
        return
    if precision == 'mixed':
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
    lt = trt.LayerType
    quantize = dequantize = False
    for index in range(net.num_layers):
        layer = net.get_layer(index)
        quantize |= layer.type == lt.QUANTIZE
        dequantize |= layer.type == lt.DEQUANTIZE
        if precision == 'mixed':
            # Match the reference AR encoder's RMSNorm, normalization and
            # softmax rules. Do not assign a floating type to integer shape ops.
            sensitive = layer.type in (lt.REDUCE, lt.NORMALIZATION, lt.SOFTMAX) or (
                'norm' in layer.name.lower() and
                layer.type in (lt.UNARY, lt.ELEMENTWISE))
            if sensitive and layer.num_outputs == 1 and layer.get_output(
                    0).dtype == trt.float32:
                layer.precision = trt.float32
                layer.set_output_type(0, trt.float32)
    if precision == 'int8':
        if not (quantize and dequantize):
            raise ValueError('INT8 requires an ONNX export with calibrated Q/DQ nodes')
        config.set_flag(trt.BuilderFlag.INT8)
    if precision == 'int4' and not dequantize:
        # Explicit INT4 weights use a blocked DQ plus FP16 tactics. There is
        # no separate INT4 builder flag, and this path never runs a calibrator.
        raise ValueError(
            'INT4 requires the ONNX export with blocked weight dequantization')


def _serialize(trt, logger, source, role, precision, level, workspace):
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(source)):
        errors = '\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(
            errors or
            'ONNX parsing failed. Check the TensorRT parser and plugin installation.')
    images = [network.get_input(i) for i in range(network.num_inputs)]
    outputs = [network.get_output(i) for i in range(network.num_outputs)]
    _check_io(trt, role, {x.name: (tuple(x.shape), x.dtype)
                          for x in images}, {x.name: x.dtype
                                             for x in outputs})
    config = builder.create_builder_config()
    config.builder_optimization_level = level
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace << 20)
    _configure(trt, network, config, precision)
    if role == 'recognizer':
        profile = builder.create_optimization_profile()
        # Bindings may raise on an invalid shape and return None on success.
        if profile.set_shape('images', *_REC_PROFILE) is False:
            raise RuntimeError(
                f'TensorRT rejected the recognition profile {_REC_PROFILE}')
        if config.add_optimization_profile(profile) < 0:
            raise RuntimeError('TensorRT failed to register the recognition profile')
    # Keep the parser alive until serialization has finished. Release the
    # builder and its temporary allocations before creating a runtime context.
    blob = builder.build_serialized_network(network, config)
    data = bytes(blob) if blob is not None else b''
    if not data:
        raise RuntimeError(
            'No engine was built. Check the TensorRT log for unsupported tactics or GPU memory limits.'
        )
    return data


def _validate(trt, logger, data, role):
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(data)
    if engine is None:
        raise RuntimeError('The freshly built plan could not be deserialized')
    inputs, outputs = {}, {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        dtype = engine.get_tensor_dtype(name)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            inputs[name] = (tuple(engine.get_tensor_shape(name)), dtype)
        else:
            outputs[name] = dtype
    _check_io(trt, role, inputs, outputs)
    if role == 'recognizer':
        profile = tuple(tuple(s) for s in engine.get_tensor_profile_shape('images', 0))
        if profile != _REC_PROFILE:
            raise RuntimeError(f'Unexpected recognition profile {profile}')
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError(
            'TensorRT could not allocate a validation context. Check free GPU memory.')
    for shape in _REC_PROFILE if role == 'recognizer' else (_DET_INPUT, ):
        if role == 'recognizer' and not context.set_input_shape('images', shape):
            raise RuntimeError(f'TensorRT could not bind recognition input {shape}')
        batch, _, _, width = shape
        if role == 'detector':
            expected = _DET_OUTPUTS
        elif 'logits' in outputs:
            expected = {'logits': (batch, width // 4, 19685)}
        else:
            expected = {'memory': (batch, width, 384)}
        actual = {name: tuple(context.get_tensor_shape(name)) for name in outputs}
        if actual != expected:
            raise RuntimeError(
                f'For input {shape}, expected {expected}, received {actual}')


def build_engine(onnx_path, dest, *, recipe) -> None:
    """Build and validate one trusted ONNX model, then atomically install its plan.

    Select a GPU with torch.cuda.device before calling. The caller manages the
    cache key and lock. No network access or independent device selection occurs.
    """
    role, precision, level, workspace = _settings(recipe)
    source, dest = Path(onnx_path).resolve(), Path(dest)
    if not source.is_file():
        raise FileNotFoundError(f'Missing ONNX model {source}')
    if dest.resolve() == source:
        raise ValueError('The engine and source ONNX file require distinct paths')
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            'Local TensorRT builds require CUDA-enabled PyTorch and a visible NVIDIA GPU'
        )
    try:
        import tensorrt as trt
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            'Install TensorRT 10.x with its matching CUDA runtime and Python bindings'
        ) from exc
    version = trt.__version__
    if version.split('.')[0] != '10':
        raise RuntimeError(f'Expected the TensorRT 10 builder API, found {version}')
    device = torch.cuda.current_device()
    with torch.cuda.device(device):
        gpu = torch.cuda.get_device_name(device)
        try:
            logger = trt.Logger(trt.Logger.WARNING)
            if trt.init_libnvinfer_plugins(logger, '') is False:
                raise RuntimeError('Failed to initialize the TensorRT plugin library')
            data = _serialize(trt, logger, source, role, precision, level, workspace)
            _validate(trt, logger, data, role)
        except Exception as exc:
            raise RuntimeError(
                f'Failed to build {source.name} ({role}, {precision}) with TensorRT {version} '
                f'on cuda:{device} ({gpu}). {exc}') from exc
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile(dir=dest.parent,
                                prefix=dest.name + '.',
                                suffix='.tmp',
                                delete=False) as f:
            tmp = Path(f.name)
            f.write(data)
        tmp.replace(dest)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
