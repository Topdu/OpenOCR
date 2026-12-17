"""OpenOCRv2 API and ONNX Runtime selection tests. No network or GPU required."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np
import onnxruntime as ort
from openocr import OpenOCRv2
from openocr.tools.infer.v2.cpu.runtime import Ort, _use_cuda
from openocr.tools.infer.v2.api import _kind

GPU = 'CUDAExecutionProvider'
CPU = 'CPUExecutionProvider'


def model(provider):
    session = Mock()
    session.get_providers.return_value = [provider]
    session.get_outputs.return_value = [SimpleNamespace(name='y')]
    session.get_inputs.return_value = [SimpleNamespace(name='x')]
    session.run.return_value = [1]
    return session


class Alignment(unittest.TestCase):

    def test_modes(self):
        self.assertEqual(_kind('mobile', None), 'ctc')
        self.assertEqual(_kind('server', None), 'ar')
        self.assertEqual(_kind(None, 'ar'), 'ar')
        with self.assertRaises(ValueError):
            _kind('mobile', 'ar')

    def test_cpu_without_torch(self):
        with patch.dict(sys.modules,
                        {'torch': None}), patch.object(ort,
                                                       'get_available_providers',
                                                       return_value=[GPU, CPU]):
            self.assertFalse(_use_cuda(ort, 'auto'))
            self.assertTrue(_use_cuda(ort, 'true'))
            self.assertFalse(_use_cuda(ort, False))

    def test_cpu_only_runtime(self):
        with patch.object(ort, 'get_available_providers', return_value=[CPU]):
            self.assertFalse(_use_cuda(ort, 'auto'))
            with self.assertRaises(RuntimeError):
                _use_cuda(ort, True)

    def test_auto_cuda(self):
        fake = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
        with patch.dict(sys.modules, {'torch': fake}), patch.object(
                ort, 'get_available_providers', return_value=['TensorrtExecutionProvider', GPU, CPU]), \
                patch.object(ort, 'InferenceSession', return_value=model(GPU)) as make:
            runner = Ort('model', 4, 'auto')
            self.assertEqual(runner.provider, GPU)
            self.assertEqual(make.call_args.kwargs['providers'], [GPU, CPU])
            fake.cuda.is_available = lambda: False
            self.assertFalse(_use_cuda(ort, 'auto'))

    def test_init_fallback(self):
        with patch('openocr.tools.infer.v2.cpu.runtime._use_cuda', return_value=True), \
                patch.object(ort, 'InferenceSession', side_effect=[RuntimeError('no CUDA'), model(CPU)]), \
                self.assertWarns(RuntimeWarning):
            self.assertEqual(Ort('model', 4, 'auto').provider, CPU)

    def test_run_fallback(self):
        gpu = model(GPU)
        gpu.run.side_effect = RuntimeError('lost device')
        with patch('openocr.tools.infer.v2.cpu.runtime._use_cuda', return_value=True), \
                patch.object(ort, 'InferenceSession', side_effect=[gpu, model(CPU)]):
            runner = Ort('model', 4, 'auto')
            with self.assertWarns(RuntimeWarning):
                self.assertEqual(runner(1), {'y': 1})
            self.assertEqual(runner.provider, CPU)

    def test_native_output_saved(self):
        det = Mock(backend='ort')
        det.ocr.return_value = {'text': [], 'regions': []}
        with TemporaryDirectory() as folder, patch(
                'openocr.tools.infer.v2.loading.load', return_value=(det, Mock())):
            ocr = OpenOCRv2(task='ocr', mode='mobile', use_gpu='false')
            result = ocr(img_numpy=np.zeros((20, 20, 3), np.uint8),
                         save_dir=folder,
                         is_visualize=True,
                         rec_batch_num=7)
            self.assertEqual(result, {'text': [], 'regions': []})
            self.assertTrue((Path(folder) / 'ocrv2_results.jsonl').exists())
            self.assertTrue((Path(folder) / 'vis' / 'image_0.png').exists())
            self.assertEqual(det.ocr.call_args.kwargs['batch_size'], 7)
            self.assertEqual(ocr.rec_batch_num, 32)

    def test_call_batch_num(self):
        rec = Mock(backend='ort')
        rec.side_effect = lambda items: [('a', .9)] * len(items)
        with patch('openocr.tools.infer.v2.loading.load', return_value=(None, rec)):
            r = OpenOCRv2(task='rec', mode='server')
            result = r(img_numpy_list=[np.zeros((25, 25, 3), np.uint8)] * 3,
                       batch_num=2)
            self.assertEqual(result, [('a', .9)] * 3)
            self.assertEqual(rec.call_count, 2)
            self.assertEqual(r.kind, 'ar')


if __name__ == '__main__':
    unittest.main(verbosity=2)
