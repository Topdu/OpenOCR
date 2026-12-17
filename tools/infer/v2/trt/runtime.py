"""TensorRT 10 Python API: device tensors only, no ONNX Runtime in the hot path."""
from pathlib import Path
import torch
import tensorrt as trt


class PlanLoadError(RuntimeError):
    """A plan could not be deserialized by the current TensorRT runtime."""


class Engine:
    """One inference stream per instance. Only load plans from trusted sources."""

    def __init__(self, plan):
        self.path = Path(plan)
        if not self.path.is_file():
            raise FileNotFoundError(
                f'Missing {plan}. Prefetch the selected engine mode.')
        self.device = torch.cuda.current_device()
        self.log = trt.Logger(trt.Logger.ERROR)
        if trt.init_libnvinfer_plugins(self.log, '') is False:
            raise RuntimeError('TensorRT plugins could not be initialized')
        self.runtime = trt.Runtime(self.log)
        try:
            self.engine = self.runtime.deserialize_cuda_engine(self.path.read_bytes())
        except RuntimeError as exc:
            raise PlanLoadError(
                f"Cannot load {plan}. Retry with engine='build', rebuild=True."
            ) from exc
        if self.engine is None:
            raise PlanLoadError(
                f"Cannot deserialize {plan}. Retry with engine='build', rebuild=True.")
        self.ctx = self.engine.create_execution_context()
        if self.ctx is None:
            raise RuntimeError('Failed to create TensorRT execution context')
        names = [
            self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)
        ]
        self.outputs = [
            n for n in names
            if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT
        ]
        if set(names) - set(self.outputs) != {'images'}:
            raise ValueError(names)
        if any(self.engine.get_tensor_dtype(n) != trt.float32 for n in names):
            raise TypeError('The exports require floating-point 32-bit I/O')
        self.shape = None
        self.stream_id = None

    def __call__(self, images):
        if (images.device.index != self.device or not images.is_cuda or
                images.dtype != torch.float32 or not images.is_contiguous()):
            raise ValueError('Expected contiguous float32 images on the engine device')
        stream = torch.cuda.current_stream(self.device)
        if self.stream_id is not None and stream.cuda_stream != self.stream_id:
            raise RuntimeError('Use a separate Engine per stream')
        self.stream_id = stream.cuda_stream
        if tuple(images.shape) != self.shape:
            if not self.ctx.set_input_shape('images', tuple(images.shape)):
                raise ValueError(f'Input {tuple(images.shape)} outside engine profile')
            self.shapes = {n: tuple(self.ctx.get_tensor_shape(n)) for n in self.outputs}
            if any(min(s) <= 0 for s in self.shapes.values()):
                raise ValueError(self.shapes)
            self.shape = tuple(images.shape)
        out = {
            n: torch.empty(s, device=images.device, dtype=torch.float32)
            for n, s in self.shapes.items()
        }
        for name, x in [('images', images), *out.items()]:
            if not self.ctx.set_tensor_address(name, x.data_ptr()):
                raise RuntimeError('TensorRT binding failed for ' + name)
        images.record_stream(stream)
        if not self.ctx.execute_async_v3(stream.cuda_stream):
            raise RuntimeError('TensorRT enqueue failed: ' + str(self.path))
        return out
