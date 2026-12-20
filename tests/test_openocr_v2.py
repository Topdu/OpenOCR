"""Offline unit tests. Run against the installed wheel outside the checkout."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from openocr import OpenOCR, OpenOCRv2
from openocr.tools.infer.v2 import loading
from openocr.tools.infer.v2.__main__ import main
from openocr.tools.infer.v2.api import _clean
from openocr.tools.infer.v2.inputs import iter_images


class DummyDet:
    backend = 'ort'

    def detect(self, rgb):
        return {'polygons': np.empty((0, 28)), 'scores': np.empty(0)}

    def ocr(self, image, rec, **kwargs):
        self.rgb = image
        self.kwargs = kwargs
        self.detect(image)
        return {'text': [], 'regions': []}


class DummyRec:
    backend = 'ort'

    def __call__(self, crops):
        return [(str(c[0, 0, 0]), .9) for c in crops]


class TestOpenOCRv2(unittest.TestCase):

    def setUp(self):
        self.rgb = np.zeros((10, 15, 3), np.uint8)
        self.rgb[:, :, 0] = 220
        self.dir = TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)

    def test_separate_entry(self):
        self.assertEqual(OpenOCR.__module__, 'openocr.openocr')
        self.assertEqual(OpenOCRv2.__module__, 'openocr.tools.infer.v2.api')

    def test_strict_options(self):
        for options in (dict(task='doc'), dict(kind='xxx'),
                        dict(drop_score=float('nan')), dict(drop_score=-.1),
                        dict(deduplicate=1), dict(precision='int2'),
                        dict(reading_order='auto'), dict(num_threads=0),
                        dict(rec_batch_num=0), dict(use_gpu=False, backend='tensorrt'),
                        dict(use_gpu=True,
                             backend='openvino'), dict(backend='torch',
                                                       precision='int8'),
                        dict(backend='ort', engine='build'), dict(result_format='bad'),
                        dict(backend='auto', use_gpu='invalid')):
            with self.subTest(options=options), self.assertRaises(ValueError):
                OpenOCRv2(**options)

    def test_missing_snapshot(self):
        with self.assertRaises(FileNotFoundError):
            OpenOCRv2(model_dir=self.root / 'missing')
        with self.assertRaises(ValueError):
            OpenOCRv2(model_dir=self.root)
        (self.root / 'config.json').write_text('{"model_type":"openocrv2_cpu"}')
        with self.assertRaises(ValueError):
            OpenOCRv2(model_dir=self.root, backend='tensorrt')

    def test_auto_and_explicit_cpu(self):
        with patch.object(loading, '_missing_gpu_dependencies', return_value=[]) as probe, \
                patch.object(loading, 'load', return_value=(DummyDet(), None)) as loader:
            self.assertEqual(OpenOCRv2(task='det', use_gpu=False).backend, 'ort')
            self.assertEqual(OpenOCRv2(task='det', backend='onnx').backend, 'ort')
            probe.assert_not_called()
            self.assertEqual(OpenOCRv2(task='det').backend, 'ort')
            self.assertEqual(OpenOCRv2(task='det', use_gpu=True).backend, 'ort')
            self.assertTrue(loader.call_args.kwargs['use_gpu'])
            probe.assert_not_called()
            self.assertEqual(loader.call_args.args[3]['precision'], 'int8')
            self.assertEqual(OpenOCRv2(task='det', backend='torch').precision, 'fp32')

    def test_offline_prefetch(self):
        with patch('openocr.tools.infer.v2.cpu.download_model', return_value=self.root) as get:
            self.assertEqual(
                OpenOCRv2.download_model(task='rec',
                                         backend='onnx',
                                         auto_download=False), self.root)
            self.assertTrue(get.call_args.kwargs['local_files_only'])
            self.assertEqual(get.call_args.kwargs['revision'],
                             loading._REVISIONS['cpu'])
            self.assertEqual(get.call_args.kwargs['task'], 'rec')

    def test_partial_gpu_environment(self):
        with patch.object(loading, '_missing_gpu_dependencies', return_value=['transformers']), \
                patch.object(loading.sys, 'platform', 'linux'):
            with patch.object(loading, 'load', return_value=(DummyDet(), None)):
                self.assertEqual(OpenOCRv2(task='det').backend, 'ort')
            with self.assertRaisesRegex(ImportError, 'transformers'):
                OpenOCRv2(backend='tensorrt')

    def test_hub_snapshot_mismatch(self):
        fake = self.root / ('0' * 40) / 'config.json'
        with patch('huggingface_hub.hf_hub_download', return_value=str(fake)):
            for backend in ('onnx', 'torch', 'tensorrt'):
                with self.subTest(backend=backend), self.assertRaisesRegex(
                        RuntimeError, 'revision'):
                    OpenOCRv2.download_model(
                        backend=backend,
                        cache_dir=self.root,
                        auto_download=False,
                        engine='build' if backend == 'tensorrt' else 'auto')

    def test_options_and_color(self):
        det = DummyDet()
        with patch.object(loading, 'load', return_value=(det, DummyRec())):
            with OpenOCRv2(backend='onnx') as model:
                self.assertEqual(model(self.rgb)['text'], [])
                self.assertEqual(det.kwargs['reading_order'], 'layout')
                self.assertTrue(det.kwargs['deduplicate'])
                self.assertEqual(det.kwargs['drop_score'], .60)
                model(img_numpy=self.rgb[:, :, ::-1])
                np.testing.assert_array_equal(det.rgb, self.rgb)
                self.assertEqual(model.detect(self.rgb)['quads'].shape, (0, 4, 2))
                self.assertEqual(model.recognize(self.rgb), [('220', .9)])
                with self.assertRaises(ValueError):
                    model(self.rgb, img_numpy=self.rgb)
            with self.assertRaises(RuntimeError):
                model(self.rgb)
            self.assertEqual(OpenOCRv2(backend='onnx', kind='ar').drop_score, .55)
            self.assertEqual(OpenOCRv2(backend='onnx', drop_score=0).drop_score, 0)

    def test_rec_batch(self):
        with patch.object(loading, 'load', return_value=(None, DummyRec())):
            rec = OpenOCRv2(task='rec', backend='onnx', rec_batch_num=2)
            rows = rec([self.rgb, self.rgb[:, :, ::-1], self.rgb])
            self.assertEqual(rows, [('220', .9), ('0', .9), ('220', .9)])
            self.assertEqual(rec([]), [])
            with self.assertRaises(RuntimeError):
                rec.detect(self.rgb)

    def test_empty_scores(self):
        data = {
            'regions': [{
                'text': 'a',
                'rec_score': float('nan')
            }, {
                'text': 'b',
                'rec_score': 0.0
            }]
        }
        self.assertEqual(_clean(data, .6)['text'], [])
        self.assertIsNone(_clean(data, 0)['regions'][0]['rec_score'])

    def test_directory_and_cli(self):
        for name in ['2.png', '1.png']:
            Image.fromarray(self.rgb).save(self.root / name)
        path = self.root / 'result.jsonl'
        with patch.object(loading, 'load', return_value=(None, DummyRec())):
            main([
                str(self.root), '--task', 'rec', '--backend', 'onnx', '--output_path',
                str(path)
            ])
        records = [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]
        self.assertEqual([r['image'] for r in records], ['1.png', '2.png'])
        self.assertEqual(records[0]['text'], '220')

    def test_pdf(self):
        try:
            import pymupdf as fitz
        except ImportError:
            import fitz
        with fitz.open() as doc:
            doc.new_page(width=60, height=80)
            doc.new_page(width=1001, height=70)
            source = io.BytesIO(doc.tobytes())
        it = iter_images(source)
        self.assertEqual(next(it)[1].shape, (160, 120, 3))
        name, img = next(it)
        self.assertEqual((name, img.shape), ('input.pdf_1', (70, 1001, 3)))
        self.assertEqual(list(it), [])


if __name__ == '__main__':
    unittest.main()
