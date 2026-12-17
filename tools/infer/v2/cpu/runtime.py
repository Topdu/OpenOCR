"""ONNX Runtime for OpenOCRv2, with OpenVINO available by explicit request."""
import warnings


def _use_cuda(ort, use_gpu):
    mode = str(use_gpu).lower()
    if mode not in ('auto', 'true', 'false'):
        raise ValueError("use_gpu must be 'auto', 'true' or 'false'")
    if mode == 'false':
        return False
    if 'CUDAExecutionProvider' not in ort.get_available_providers():
        if mode == 'true':
            raise RuntimeError(
                'use_gpu=True requires ONNX Runtime with CUDAExecutionProvider')
        return False
    if mode == 'true':
        return True
    # Match OpenOCR's automatic CUDA check. A forced GPU request needs no Torch.
    try:
        import torch
        return torch.cuda.is_available()
    except (ImportError, RuntimeError, OSError, AttributeError):
        return False


class Ort:

    def __init__(self, path, threads, use_gpu):
        import onnxruntime as ort
        self.path = str(path)
        self.options = ort.SessionOptions()
        self.options.intra_op_num_threads = threads
        self.options.inter_op_num_threads = 1
        self.options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        self.options.add_session_config_entry('session.inter_op.allow_spinning', '0')
        self.auto = str(use_gpu).lower() == 'auto'
        self.session = None
        if _use_cuda(ort, use_gpu):
            try:
                gpu = ort.InferenceSession(
                    self.path,
                    self.options,
                    providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
                if 'CUDAExecutionProvider' not in gpu.get_providers():
                    raise RuntimeError(
                        'ONNX Runtime could not activate CUDAExecutionProvider')
                gpu.disable_fallback()
                self.session = gpu
            except Exception as exc:
                if not self.auto:
                    raise
                warnings.warn(f'CUDA initialization failed, using CPU. {exc}',
                              RuntimeWarning)
        if self.session is None:
            self.session = self._cpu()
        self.names = [out.name for out in self.session.get_outputs()]
        self.input = self.session.get_inputs()[0].name

    def _cpu(self):
        import onnxruntime as ort
        return ort.InferenceSession(self.path,
                                    self.options,
                                    providers=['CPUExecutionProvider'])

    @property
    def provider(self):
        return self.session.get_providers()[0]

    def __call__(self, x):
        feed = {self.input: x}
        try:
            values = self.session.run(None, feed)
        except Exception as exc:
            if not self.auto or self.provider != 'CUDAExecutionProvider':
                raise
            if type(exc).__name__ == 'InvalidArgument' or isinstance(
                    exc, (ValueError, TypeError)):
                raise
            # Retry once, preserving the same image, graph, task and precision.
            cpu = self._cpu()
            values = cpu.run(None, feed)
            self.session = cpu
            warnings.warn(f'CUDA inference failed, using CPU. {exc}', RuntimeWarning)
        return dict(zip(self.names, values, strict=True))


class OV:

    def __init__(self, core, path, threads):
        import openvino as ov
        cfg = {
            'INFERENCE_NUM_THREADS': threads,
            'NUM_STREAMS': 1,
            'ENABLE_CPU_PINNING': False,
            'PERFORMANCE_HINT': 'LATENCY',
            'INFERENCE_PRECISION_HINT': ov.Type.f32
        }
        self.compiled = core.compile_model(core.read_model(str(path)), 'CPU', cfg)
        self.req = self.compiled.create_infer_request()
        self.names = [out.any_name for out in self.compiled.outputs]

    def __call__(self, x):
        # The caller consumes all views before invoking the same request again.
        values = self.req.infer([x], share_inputs=True, share_outputs=True).values()
        return dict(zip(self.names, values, strict=True))


def sessions(backend, paths, threads, use_gpu='auto'):
    if type(threads) is not int or threads < 1:
        raise ValueError('num_threads must be positive')
    if backend in ('auto', 'ort', 'onnx'):
        return 'ort', [Ort(path, threads, use_gpu) for path in paths]
    if backend == 'openvino':
        if str(use_gpu).lower() == 'true':
            raise ValueError('The OpenVINO profile uses CPU')
        import openvino as ov
        core = ov.Core()
        return 'openvino', [OV(core, path, threads) for path in paths]
    raise ValueError("backend must be 'auto', 'openvino', 'onnx' or 'ort'")
