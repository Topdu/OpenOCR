"""Run the frozen HF preprocessing, page assembly and text cleaning with native plans."""
from pathlib import Path
from collections import Counter
import torch
from .kernels import ctc_top1, polygon_decode
from .runtime import Engine
from .staging import RGBPipeline

DEFAULT_SCORES = {'ctc': 0.60, 'ar': 0.55}


def decode_sparse(det, out, content, scale):
    """Threshold first. Preserve original grid order, score cap and stable CPU NMS."""
    cfg, mod = det.config.decode_config, det._source
    step = cfg['stride']
    conf = (out['dense_logits'].sigmoid() * out['sparse_logits'].sigmoid())[0, 0]
    h, w = content
    conf[(h + step - 1) // step:] = 0
    conf[:, (w + step - 1) // step:] = 0
    scores = conf.flatten()
    ix = torch.nonzero(scores > cfg['score_threshold'], as_tuple=True)[0]
    if len(ix) > cfg['max_candidates']:
        ix = ix[scores[ix].topk(cfg['max_candidates']).indices]
    scores = scores[ix]
    polygons = polygon_decode(out['sparse_coefficients'].contiguous(), det.basis,
                              ix.contiguous(), step)
    if len(ix):
        flat = polygons.view(len(ix), -1, 2)
        boxes = torch.cat((flat.amin(dim=1), flat.amax(dim=1)), dim=1)
        keep = mod.nms(boxes, scores, cfg['nms_threshold'])
        polygons, scores = polygons[keep], scores[keep]
        keep = mod._drop_degenerate(polygons, content, cfg)
        polygons, scores = polygons[keep], scores[keep]
        if len(scores) and cfg['deduplicate_nested']:
            polygons, scores = mod._suppress_contained(polygons, scores,
                                                       cfg['contain_threshold'],
                                                       cfg['contain_area_ratio'])
        polygons[:, 0::2].clamp_(0, w - 1)
        polygons[:, 1::2].clamp_(0, h - 1)
        polygons = polygons / torch.as_tensor(scale, device=polygons.device).repeat(14)
    return {'polygons': polygons.cpu().numpy(), 'scores': scores.cpu().numpy()}


class Detector:

    def __init__(self, det, plan, sparse=True, gpu_pre=True, cuda_crops=True):
        self.det = det
        self.engine = Engine(plan)
        shape = tuple(self.engine.engine.get_tensor_shape('images'))
        if shape[:2] != (1, 3) or shape[-1] != shape[-2] or shape[-1] <= 0:
            raise ValueError('Expected a static square detector')
        self.image_size = shape[-1]
        self.sparse = sparse
        self.gpu_pre = gpu_pre
        self.cuda_crops = cuda_crops

    @torch.no_grad()
    def detect(self, images, batch_size=1):
        mod = self.det._source
        results = []
        for image in images:
            if self.gpu_pre:
                from .preprocess import detection_tensor
                x, scale, content = detection_tensor(image, self.image_size)
            else:
                arr, scale, content = mod.detection_tensor(image, self.image_size)
                x = torch.from_numpy(arr).cuda()
            # Our TRT 10.8 DCN plan produced different raw logits on a non-default
            # stream even with identical synchronized inputs. Fence this plan only.
            stream = torch.cuda.current_stream(x.device)
            default = torch.cuda.default_stream(x.device)
            if stream == default:
                outputs = self.engine(x)
            else:
                default.wait_stream(stream)
                with torch.cuda.stream(default):
                    outputs = self.engine(x)
                stream.wait_stream(default)
                for value in outputs.values():
                    value.record_stream(stream)
            if self.sparse:
                result = decode_sparse(self.det, outputs, content, scale)
            else:
                result = mod.decode_detection(outputs,
                                              self.det.basis,
                                              self.det.config.decode_config,
                                              content_shape=content,
                                              scale=scale)[0]
            results.append(result)
        return results

    def with_recognizer(self,
                        rec,
                        *,
                        reading_order='layout',
                        deduplicate=True,
                        drop_score=None,
                        batch_size=32,
                        workers=4,
                        rgb_fast=True):
        if drop_score is None:
            drop_score = DEFAULT_SCORES[rec.kind]
        if not 0 <= drop_score <= 1:
            raise ValueError('drop_score must be between 0 and 1')
        if batch_size < 1 or workers < 1:
            raise ValueError('batch_size and workers must be positive')
        base = self.det._source.OCRPipeline(self,
                                            rec,
                                            reading_order=reading_order,
                                            deduplicate=deduplicate,
                                            drop_score=drop_score,
                                            batch_size=batch_size)
        return RGBPipeline(base, workers, self.cuda_crops) if rgb_fast else base

    def ocr(self,
            image,
            rec,
            batch_size=32,
            drop_score=None,
            *,
            reading_order='layout',
            deduplicate=True,
            workers=4,
            color='rgb'):
        runner = self.with_recognizer(rec,
                                      reading_order=reading_order,
                                      deduplicate=deduplicate,
                                      drop_score=drop_score,
                                      batch_size=batch_size,
                                      workers=workers)
        try:
            return runner(image, color=color)
        finally:
            runner.close()

    def ocr_batch(self, images, rec, *, page_batch=4, color='rgb', **options):
        """Read an iterable of pages in input order. See with_recognizer for options."""
        with self.with_recognizer(rec, **options) as runner:
            return list(runner.many(images, page_batch=page_batch, color=color))


class Recognizer:

    def __init__(self,
                 rec,
                 path='build',
                 *,
                 precision='fp32',
                 graph_cache=128,
                 micro=8,
                 kernel='auto',
                 static_128=False,
                 encoder_graphs=0,
                 ar_mode='fused',
                 defer_ctc=True,
                 single_plan=None):
        self.rec = rec
        self.kind = rec.config.variant
        self.defer_ctc = defer_ctc
        self.graph = None
        if self.kind == 'ar':
            options = dict(check_interval=4,
                           cuda_graph=graph_cache > 0,
                           cuda_top1=False,
                           graph_cache_size=max(1, graph_cache))
            if ar_mode == 'static':
                from .ar import StaticARDecoder
                self.graph = StaticARDecoder(rec, **options).eval()
            elif ar_mode in ('fp16', 'bf16', 'head'):
                from .ar_speed import SpeedARDecoder
                self.graph = SpeedARDecoder(
                    rec,
                    **options,
                    scope='head' if ar_mode == 'head' else 'full',
                    precision='bf16' if ar_mode == 'bf16' else 'fp16').eval()
            else:
                from .ar_opt import OptimizedARDecoder
                self.graph = OptimizedARDecoder(rec, mode=ar_mode, **options).eval()
        self.micro = micro
        if not 1 <= micro <= 8:
            raise ValueError(
                'Expected 1..8 crops per inference for the supplied profiles')
        self.kernel = kernel
        self.calls = Counter()
        profiles = ['64x64', '48x96', '40x112', 'wide']
        if static_128:
            profiles.append('32x128')
        self.single_plan = single_plan
        if single_plan is not None:
            self.engines = {'wide': Engine(single_plan)}
        else:
            self.engines = {
                s: Engine(Path(path) / f'{self.kind}_{s}.{precision}.plan')
                for s in profiles
            }
        self.replays = None
        if encoder_graphs and kernel == 'torch' and self.kind == 'ctc':
            raise ValueError(
                "CTC graph capture requires CUDA top-1. Select kernel='cuda' or disable encoder graphs"
            )
        if encoder_graphs < 0:
            raise ValueError('encoder_graphs must be nonnegative')
        if encoder_graphs:
            from .replay import Replays
            self.replays = Replays(self.engines, encoder_graphs)

    @torch.no_grad()
    def recognize(self, crops, batch_size=32):
        mod, rec = self.rec._source, self.rec
        return self.recognize_batches(
            mod.recognition_batches(crops, rec.config.preprocess_config, batch_size),
            len(crops))

    @torch.no_grad()
    def recognize_batches(self, batches, size):
        mod, rec = self.rec._source, self.rec
        result = [None] * size
        queue = []

        def finish(group, tokens, scores, decode):
            texts, confidence = decode(tokens, scores, rec.characters)
            for i, text, score in zip(group, texts, confidence, strict=True):
                result[i] = (mod._clean(text, score), score)

        for ids, arr in batches:
            h, w = arr.shape[-2:]
            key = f'{h}x{w}'
            if key not in self.engines:
                if h != 32 or not 64 <= w <= 640 or w % 16:
                    raise ValueError(f'Unexpected recognizer resolution {key}')
                key = 'wide'
            for first in range(0, len(ids), self.micro):
                group = ids[first:first + self.micro]
                x = arr[first:first + self.micro]
                if not isinstance(x, torch.Tensor):
                    x = torch.from_numpy(x).cuda()
                self.calls[f'{len(group)}x{h}x{w}'] += 1
                engine = self.engines[key]
                if self.replays is not None and self.kind == 'ctc':
                    scores, tokens = self.replays(engine, x, True)
                elif self.kind == 'ctc':
                    out = engine(x)
                    logits = out['logits']
                    if self.kernel == 'cuda' or (
                            self.kernel == 'auto' and
                            logits.shape[0] * logits.shape[1] >= 64):
                        scores, tokens = ctc_top1(logits)
                    else:
                        scores, tokens = logits.softmax(-1).max(-1)
                else:
                    memory = self.replays(
                        engine, x,
                        False) if self.replays is not None else engine(x)['memory']
                    tokens, scores = self.graph(memory)
                if self.kind == 'ctc' and self.defer_ctc:
                    queue.append((group, tokens, scores))
                else:
                    decode = mod.decode_ar if self.kind == 'ar' else mod.decode_ctc
                    finish(group, tokens.cpu().numpy(), scores.cpu().numpy(), decode)
        if queue:
            # A single page-level transfer, including variable-length groups.
            ids = torch.cat([t.flatten().int() for _, t, _ in queue])
            probs = torch.cat([s.flatten() for _, _, s in queue])
            host = torch.stack((ids, probs.view(torch.int32))).cpu()
            pos = 0
            for group, t, _ in queue:
                stop = pos + t.numel()
                vals = host[:, pos:stop].view(2, *t.shape)
                finish(group, vals[0].numpy(), vals[1].view(torch.float32).numpy(),
                       mod.decode_ctc)
                pos = stop
        return result
