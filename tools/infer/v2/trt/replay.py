"""Optional, bounded CUDA graph cache for hot recognition shapes."""
from collections import OrderedDict
import torch
import tensorrt as trt
from .kernels import ctc_top1


class Replays:
    """Serial inference only. Captured contexts share an aligned workspace.

    A capture belongs to one exact shape, engine, device and stream. The model
    never modifies a captured TRT context. Return values use private storage.
    """

    def __init__(self, engines, capacity):
        self.capacity = capacity
        self.cache = OrderedDict()
        self.captures = 0
        self.stream = torch.cuda.current_stream()
        self.scratch = torch.empty(max(
            1, max(e.engine.device_memory_size_v2 for e in engines.values())),
                                   device='cuda',
                                   dtype=torch.uint8)
        self.side = torch.cuda.Stream()
        self.ctc_logits = None

    @torch.inference_mode()
    def __call__(self, engine, x, ctc):
        if self.stream != torch.cuda.current_stream():
            raise RuntimeError('CUDA graphs must be used on the original stream')
        key = (id(engine), tuple(x.shape))
        if key not in self.cache:
            if len(self.cache) >= self.capacity:
                self.stream.synchronize()
                self.cache.popitem(last=False)
            self.cache[key] = self.capture(engine, x, ctc)
            self.captures += 1
        self.cache.move_to_end(key)
        ctx, graph, binding, out, vals = self.cache[key]
        binding.copy_(x)
        graph.replay()
        if ctc:
            return tuple(t.clone() for t in vals)
        return out.clone()

    def capture(self, owner, x, ctc):
        ctx = owner.engine.create_execution_context(
            trt.ExecutionContextAllocationStrategy.USER_MANAGED)
        if not ctx or not ctx.set_input_shape('images', tuple(x.shape)):
            raise ValueError(f'Cannot create context for {x.shape}')
        ctx.set_device_memory(self.scratch.data_ptr(), self.scratch.numel())
        name = 'logits' if ctc else 'memory'
        inp = x.clone()
        shape = tuple(ctx.get_tensor_shape(name))
        if ctc:
            # Exact shapes are replayed serially on one stream. Top-1 is
            # captured in the same graph and never exposes the logits.
            if self.ctc_logits is None:
                self.ctc_logits = torch.empty(8 * 160 * shape[-1],
                                              device=x.device,
                                              dtype=torch.float32)
            size = shape[0] * shape[1] * shape[2]
            if size > self.ctc_logits.numel():
                raise ValueError('CTC replay supports up to 8 crops and 160 timesteps')
            out = self.ctc_logits[:size].view(shape)
        else:
            out = torch.empty(shape, device=x.device, dtype=torch.float32)
        if not (ctx.set_tensor_address('images', inp.data_ptr()) and
                ctx.set_tensor_address(name, out.data_ptr())):
            raise RuntimeError('Unable to bind replay buffers')

        def run():
            if not ctx.execute_async_v3(self.side.cuda_stream):
                raise RuntimeError('TensorRT capture enqueue failed')
            return ctc_top1(out) if ctc else None

        self.side.wait_stream(self.stream)
        with torch.cuda.stream(self.side):
            for _ in range(2):
                run()
            self.side.synchronize()
            graph = torch.cuda.CUDAGraph()
            # Avoid torch.cuda.graph's process-wide empty_cache/GC on every shape.
            graph.capture_begin(capture_error_mode='thread_local')
            try:
                vals = run()
            finally:
                graph.capture_end()
        self.stream.wait_stream(self.side)
        return ctx, graph, inp, out, vals
