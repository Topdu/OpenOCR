"""Public OpenOCRv2 interface. No runtime imports until a model is requested."""
from copy import copy
from functools import partial
from itertools import islice
from math import isfinite

from . import loading


def _positive(name, value):
    if type(value) is not int or value < 1:
        raise ValueError(f'{name} must be a positive integer')


def _kind(mode, kind):
    aliases = {'mobile': 'ctc', 'server': 'ar'}
    if mode is not None:
        if mode not in aliases:
            raise ValueError("mode must be 'mobile' or 'server'")
        if kind is not None and aliases[mode] != kind:
            raise ValueError('Conflicting mode and kind. Use mobile/ctc or server/ar')
        return aliases[mode]
    return 'ctc' if kind is None else kind


def _format(value):
    if value not in ('native', 'legacy'):
        raise ValueError("result_format must be 'native' or 'legacy'")
    return value


def _confidence(value):
    return float(value) if value is not None and isfinite(value) else None


def _clean(page, threshold):
    # Some reference decoders report an undefined confidence on empty lines.
    keep = []
    for row in page['regions']:
        score = _confidence(row['rec_score'])
        if threshold and (score is None or score < threshold or
                          not row['text'].strip()):
            continue
        row['rec_score'] = score
        keep.append(row)
    return {'text': [r['text'] for r in keep], 'regions': keep}


class OpenOCRv2:
    """OpenOCRv2 for pages, detection only or recognition of pre-cropped lines.

    Positional NumPy images default to RGB. The img_numpy and img_numpy_list
    keywords default to OpenCV's BGR. Use color to override either convention.
    A single OCR page yields a dictionary with text and regions. Lists, folders
    and PDFs yield page lists. Recognition always returns a list of pairs.
    Instances own mutable inference sessions. Use one instance per worker.
    """

    def __init__(self,
                 task='ocr',
                 use_gpu='auto',
                 mode=None,
                 backend='onnx',
                 onnx_det_model_path=None,
                 onnx_rec_model_path=None,
                 *,
                 kind=None,
                 precision=None,
                 model_dir=None,
                 model_id=None,
                 revision=None,
                 cache_dir=None,
                 auto_download=True,
                 num_threads=4,
                 rec_batch_num=32,
                 reading_order='layout',
                 deduplicate=True,
                 drop_score=None,
                 result_format='native',
                 det_box_type='quad',
                 engine='auto',
                 engine_cache_dir=None,
                 rebuild=False,
                 encoder_graphs=0):
        _positive('num_threads', num_threads)
        _positive('rec_batch_num', rec_batch_num)
        task = task.lower() if isinstance(task, str) else task
        if onnx_det_model_path is not None or onnx_rec_model_path is not None:
            model_dir, kind, precision = loading.onnx_paths(
                onnx_det_model_path, onnx_rec_model_path, model_dir,
                _kind(mode, kind) if mode is not None else kind, precision, task)
        kind = _kind(mode, kind)
        self.mode = 'mobile' if kind == 'ctc' else 'server'
        self.use_gpu = use_gpu
        if type(encoder_graphs) is not int or encoder_graphs < 0 or type(
                rebuild) is not bool:
            raise ValueError(
                'encoder_graphs must be a nonnegative integer and rebuild a boolean')
        if reading_order not in ('layout', 'top_left') or type(deduplicate) is not bool:
            raise ValueError(
                "Choose reading_order='layout' or 'top_left' and a boolean deduplicate")
        if drop_score is None:
            drop_score = 0.60 if kind == 'ctc' else 0.55
        if isinstance(drop_score, bool) or not 0 <= drop_score <= 1:
            raise ValueError('drop_score must be between 0 and 1')
        if det_box_type not in ('quad', 'poly'):
            raise ValueError("det_box_type must be 'quad' or 'poly'")
        self.result_format = _format(result_format)
        self.task, self.kind, self.det_box_type = task, kind, det_box_type
        self.rec_batch_num = rec_batch_num
        self.reading_order, self.deduplicate, self.drop_score = reading_order, deduplicate, float(
            drop_score)
        runtime, self._family, backend, opts = loading.select(
            task, kind, precision, backend, use_gpu, model_dir, model_id, revision,
            cache_dir, auto_download, engine)
        self.precision = opts['precision']
        self.revision = opts['revision'] if model_dir is None else None
        self.det, self.rec = loading.load(runtime,
                                          self._family,
                                          backend,
                                          opts,
                                          num_threads=num_threads,
                                          use_gpu=use_gpu,
                                          engine_cache_dir=engine_cache_dir,
                                          rebuild=rebuild,
                                          encoder_graphs=encoder_graphs,
                                          rec_batch_num=rec_batch_num)
        self.backend = self._family
        if self._family == 'cpu':
            self.backend = (self.det if self.det is not None else self.rec).backend
        self._pipe = self._pipeline(self.det, self.rec) if task == 'ocr' else None
        self._closed = False

    @property
    def providers(self):
        """Return the active ONNX provider for each loaded stage."""
        if self.backend != 'ort' or self._closed:
            return {}
        return {
            key: stage.run.provider
            for key, stage in (('det', self.det), ('rec', self.rec))
            if stage is not None
        }

    @staticmethod
    def download_model(task='ocr',
                       *,
                       kind=None,
                       mode=None,
                       precision=None,
                       backend='onnx',
                       use_gpu='auto',
                       model_dir=None,
                       model_id=None,
                       revision=None,
                       cache_dir=None,
                       auto_download=True,
                       engine='auto'):
        """Prefetch or verify a single task and return its snapshot directory."""
        kind = _kind(mode, kind)
        runtime, _, _, opts = loading.select(task, kind, precision, backend, use_gpu,
                                             model_dir, model_id, revision, cache_dir,
                                             auto_download, engine)
        return runtime.download_model(**opts)

    @classmethod
    def from_pretrained(cls, path_or_id, **kwargs):
        """Load an official Hub ID or a trusted local snapshot."""
        key = 'model_id' if path_or_id in loading._REPOS else 'model_dir'
        kwargs.setdefault('backend', 'auto')
        return cls(**{key: path_or_id}, **kwargs)

    def _pipeline(self, det, rec):
        options = dict(reading_order=self.reading_order,
                       deduplicate=self.deduplicate,
                       drop_score=self.drop_score,
                       batch_size=self.rec_batch_num)
        if self._family == 'cpu':
            return partial(det.ocr, rec=rec, **options)
        if self._family == 'torch':
            return det._source.OCRPipeline(det, rec, **options)
        return det.with_recognizer(rec, **options)

    def _require(self, task):
        if self._closed:
            raise RuntimeError('This OpenOCRv2 instance is closed')
        if self.task not in (task, 'ocr'):
            raise RuntimeError(
                f'task={self.task!r} did not load the models needed for {task!r}')

    def _detect(self, rgb):
        import numpy as np
        from .cpu.pages import _quad
        raw = self.det.detect(rgb) if self._family == 'cpu' else self.det.detect([rgb
                                                                                  ])[0]
        polygons, scores, quads = [], [], []
        for poly, score in zip(raw['polygons'], raw['scores'], strict=True):
            box = _quad(poly, *rgb.shape[:2])
            if box is not None:
                polygons.append(poly)
                scores.append(score)
                quads.append(box[0])
        return dict(polygons=np.asarray(polygons, dtype=np.float32).reshape(-1, 28),
                    scores=np.asarray(scores, dtype=np.float32),
                    quads=np.asarray(quads, dtype=np.float32).reshape(-1, 4, 2))

    def _recognize(self, images):
        if self._family == 'cpu':
            rows = self.rec(images)
        else:
            import numpy as np
            bgr = [np.ascontiguousarray(rgb[:, :, ::-1]) for rgb in images]
            rows = self.rec.recognize(bgr, batch_size=self.rec_batch_num)
        return [(text, _confidence(score)) for text, score in rows]

    def _iter(self, task, source, color, page_batch):
        from .inputs import iter_images
        self._require(task)
        _positive('page_batch', page_batch)
        pages = iter_images(source, color=color)
        if task == 'det':
            for name, rgb in pages:
                yield name, self._detect(rgb)
            return
        if task == 'ocr' and (self._family != 'tensorrt' or page_batch == 1):
            for name, rgb in pages:
                yield name, _clean(self._pipe(rgb, color='rgb'), self.drop_score)
            return
        size = self.rec_batch_num if task == 'rec' else page_batch
        while True:
            group = list(islice(pages, size))
            if not group:
                return
            names, images = zip(*group)
            if task == 'rec':
                results = self._recognize(images)
            else:
                batch = self._pipe.many(images, page_batch=size, color='rgb')
                results = (_clean(p, self.drop_score) for p in batch)
            yield from zip(names, results, strict=True)

    def iter_pages(self, source, *, color='rgb', page_batch=4):
        """Yield (filename or None, native result) in input order."""
        yield from self._iter(self.task, source, color, page_batch)

    def ocr_batch(self, images, *, color='rgb', page_batch=4):
        """Return native pages, grouping TensorRT recognition across pages."""
        return [p for _, p in self._iter('ocr', images, color, page_batch)]

    def ocr(self, image, *, color='rgb'):
        from .inputs import is_multi
        pages = self.ocr_batch(image,
                               color=color,
                               page_batch=4 if is_multi(image) else 1)
        return pages if is_multi(image) else pages[0]

    def detect(self, image, *, color='rgb'):
        from .inputs import is_multi
        pages = [p for _, p in self._iter('det', image, color, 1)]
        return pages if is_multi(image) else pages[0]

    def recognize(self, images, *, color='rgb'):
        """Return (text, confidence) pairs for already cropped text lines."""
        return [row for _, row in self._iter('rec', images, color, 1)]

    def __call__(self,
                 image=None,
                 *,
                 image_path=None,
                 img_numpy=None,
                 img_numpy_list=None,
                 color=None,
                 result_format=None,
                 save_dir=None,
                 is_visualize=False,
                 rec_batch_num=None,
                 batch_num=None,
                 page_batch=4,
                 crop_infer=False,
                 return_mask=False):
        """Accept OpenOCR input and saving options without changing native returns."""
        self._require(self.task)
        if crop_infer or return_mask:
            raise ValueError(
                'OpenOCRv2 does not expose crop_infer or a DB detection mask')
        if batch_num is not None and self.task != 'rec':
            raise ValueError(
                "batch_num applies to task='rec'. For OCR use rec_batch_num")
        if batch_num is not None and rec_batch_num is not None:
            raise ValueError('Specify only one recognition batch size')
        size = batch_num if batch_num is not None else rec_batch_num
        if size is not None:
            _positive('batch size', size)
        if size is not None and size != self.rec_batch_num:
            # Reuse the loaded models. Do not mutate the next call's batch size.
            view = copy(self)
            view.rec_batch_num = size
            if view.task == 'ocr':
                view._pipe = view._pipeline(view.det, view.rec)
            with view:
                return view(image,
                            image_path=image_path,
                            img_numpy=img_numpy,
                            img_numpy_list=img_numpy_list,
                            color=color,
                            result_format=result_format,
                            save_dir=save_dir,
                            is_visualize=is_visualize,
                            page_batch=page_batch)
        from .inputs import is_multi
        sources = [
            v for v in (image, image_path, img_numpy, img_numpy_list) if v is not None
        ]
        if len(sources) != 1:
            raise ValueError(
                'Pass exactly one of image, image_path, img_numpy, img_numpy_list')
        if color is None:
            color = 'bgr' if img_numpy is not None or img_numpy_list is not None else 'rgb'
        source = sources[0]
        fmt = self.result_format if result_format is None else _format(result_format)
        _positive('page_batch', page_batch)
        if is_visualize and self.task == 'rec':
            raise ValueError("is_visualize requires task='ocr' or 'det'")
        if is_visualize and save_dir is None:
            save_dir = 'e2e_results'
        if fmt == 'legacy':
            from .legacy import convert
            return convert(self, source, color, save_dir, is_visualize)
        multi = is_multi(source)
        if save_dir is not None:
            from .cli import save_results
            rows = save_results(self, source, color, save_dir, is_visualize,
                                page_batch if multi else 1)
        else:
            rows = [
                r for _, r in self.iter_pages(
                    source, color=color, page_batch=page_batch if multi else 1)
            ]
        return rows if multi or self.task == 'rec' else rows[0]

    def close(self):
        """Release any pipeline workers and drop this object's session references."""
        if not self._closed:
            if hasattr(self._pipe, 'close'):
                self._pipe.close()
            self._pipe = self.det = self.rec = None
            self._closed = True

    def __enter__(self):
        self._require(self.task)
        return self

    def __exit__(self, *exc):
        self.close()
