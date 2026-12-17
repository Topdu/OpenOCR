"""Release regression checks. Use an isolated installation of the built wheel."""
import ast
import io
import json
from contextlib import redirect_stdout, redirect_stderr
from importlib.metadata import distribution
from pathlib import Path
import re
import shlex
import sys
import tempfile
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import openocr
from openocr import OpenOCR, OpenOCRv2
from openocr import main as cli

description = distribution('openocr-python').read_text('METADATA').split('\n\n', 1)[1]


class ReleaseTests(TestCase):

    def test_version(self):
        self.assertEqual(openocr.__version__, '0.2.0')
        self.assertIn('pip install openocr-python==0.2.0', description)
        self.assertNotIn('rc3', description)
        self.assertNotIn('openocr-python[v2]', description)
        self.assertIn(
            '## For More Information\n\nVisit: [https://github.com/Topdu/OpenOCR](https://github.com/Topdu/OpenOCR)\n',
            description)
        self.assertLess(description.index('### OpenOCRv2 Demo'),
                        description.index('### OpenOCR Demo'))
        self.assertNotIn('local release candidate', description.lower())

    def test_cli_entry_point(self):
        scripts = {ep.name: ep for ep in distribution('openocr-python').entry_points
                   if ep.group == 'console_scripts'}
        self.assertEqual(scripts['openocr'].value, 'openocr.openocr:main')
        self.assertIs(scripts['openocr'].load(), cli)
        self.assertEqual(scripts['openocr-v2'].value,
                         'openocr.tools.infer.v2.__main__:main')
        self.assertTrue(callable(scripts['openocr-v2'].load()))

    def test_tensorrt_sources(self):
        trt = Path(openocr.__file__).parent / 'tools' / 'infer' / 'v2' / 'trt'
        for name in ('ar_opt.cu', 'kernels.cu', 'preprocess.cu', 'rec_resize.cu', 'warp.cu'):
            self.assertTrue((trt / name).is_file(), name)

    def test_cli_help(self):
        for args, expected in [
                (['--help'], ['ocrv2', 'detv2', 'recv2', 'launch_openocrv2_demo',
                              'launch_openocr_demo', 'unirec', 'doc']),
                (['--task', 'ocrv2', '--help'], ['--kind', '--offline']),
                (['--task=launch_openocrv2_demo', '--help'], ['--server_port']),
                (['--task', 'ocr', '--help'], ['--return_mask']),
        ]:
            with self.subTest(args=args), redirect_stdout(io.StringIO()) as out, \
                    self.assertRaises(SystemExit) as exc:
                cli(args)
            self.assertEqual(exc.exception.code, 0)
            for value in expected:
                self.assertIn(value, out.getvalue())

    def test_api_examples(self):
        doc = description.split('## Python API Usage')[1].split(
            '## Common Parameters')[0]
        for name in ['OCR', 'Detection', 'Recognition']:
            section = doc.split('### ' + name + ' Task')[1].split('### ')[0]
            examples = re.findall(r'```python\n(.*?)```', section, flags=re.S)
            self.assertEqual(len(examples), 2)
            for source, cls in zip(examples, (OpenOCRv2, OpenOCR)):
                tree = ast.parse(source)
                self.assertTrue(
                    any(
                        isinstance(x, ast.ImportFrom) and x.module == 'openocr' and
                        x.names[0].name == cls.__name__ for x in tree.body))
                compile(source, '<example>', 'exec')

    def test_cli_examples(self):
        sections = description.split('## Command Line Usage')[1].split(
            '## Launch Interactive Demos')[0]
        tasks = [('ocrv2', 'ocr'), ('detv2', 'det'), ('recv2', 'rec')]
        for heading, pair in zip(sections.split('### ')[1:], tasks):
            blocks = re.findall(r'```bash\n(.*?)```', heading, flags=re.S)
            self.assertEqual(len(blocks), 2)
            for block, task in zip(blocks, pair):
                self.assertIn('openocr --task ' + task + ' ', block)
        for command in re.findall('^openocr --task .+$', description, flags=re.M):
            args = shlex.split(command)[1:]
            with self.subTest(command=command), patch(
                    'argparse.ArgumentParser.parse_args',
                    autospec=True,
                    side_effect=self._validate_parser), self.assertRaisesRegex(
                        RuntimeError, 'validated'):
                cli(args)

    @staticmethod
    def _validate_parser(parser, argv=None):
        _, rest = parser.parse_known_args(argv)
        if rest:
            raise AssertionError(rest)
        raise RuntimeError('validated')

    def test_v1_route(self):
        with patch.object(OpenOCR, '_init_ocr_task') as init:
            OpenOCR(task='ocr')
            self.assertEqual(init.call_args.kwargs['backend'], 'onnx')
            self.assertEqual(init.call_args.kwargs['drop_score'], .5)
        with patch('openocr.openocr.OpenOCR') as original:
            original.return_value.return_value = ([], [])
            cli(['--task', 'ocr', '--input_path', 'page.png'])
            self.assertEqual(original.call_args.kwargs['backend'], 'onnx')
            self.assertEqual(original.return_value.call_args.kwargs['rec_batch_num'], 6)

    def test_v2_route(self):
        for task in ['ocr', 'det', 'rec']:
            with self.subTest(task=task), tempfile.TemporaryDirectory() as tmp, \
                    patch('openocr.tools.infer.v2.OpenOCRv2') as cls, redirect_stdout(io.StringIO()):
                folder = Path(tmp)
                sample = folder / 'test.jpg'
                sample.touch()
                fake = cls.return_value.__enter__.return_value
                fake.iter_pages.return_value = [
                    ('test.jpg', ('sample', .8) if task == 'rec' else {})
                ]
                cli([
                    '--input_path',
                    str(sample), '--task=' + task + 'v2', '--output_path',
                    str(folder), '--offline', '--kind', 'ar'
                ])
                options = cls.call_args.kwargs
                self.assertEqual(options['task'], task)
                self.assertEqual(options['kind'], 'ar')
                self.assertEqual(options['rec_batch_num'], 32)
                self.assertIsNone(options['drop_score'])
                self.assertEqual(options['backend'], 'onnx')
                self.assertFalse(options['auto_download'])
                row = json.loads(
                    (folder / (task + 'v2_results.jsonl')).read_text(encoding='utf-8'))
                self.assertEqual(row['image'], 'test.jpg')

    def test_download_without_loading(self):
        with patch.object(OpenOCRv2, 'download_model', return_value='cache') as download, \
                redirect_stdout(io.StringIO()) as out:
            cli(['--task', 'detv2', '--download-only', '--offline'])
            self.assertEqual(download.call_args.kwargs['task'], 'det')
            self.assertFalse(download.call_args.kwargs['auto_download'])
            self.assertEqual(out.getvalue().strip(), 'cache')

    def test_legacy_demo_is_separate(self):
        with patch.dict(sys.modules, {'demo_gradio': SimpleNamespace(launch_demo=lambda **kwargs: None)}), \
                patch('openocr.tools.infer.v2.demo.launch_demo') as new:
            cli(['--task', 'launch_openocr_demo', '--server_port', '7860'])
            new.assert_not_called()
            cli([
                '--task', 'launch_openocrv2_demo', '--server_port', '7863', '--kind',
                'ar'
            ])
            self.assertFalse(new.call_args.kwargs['share'])
            self.assertEqual(new.call_args.kwargs['server_name'], '127.0.0.1')
            self.assertEqual(new.call_args.kwargs['kind'], 'ar')
            self.assertEqual(new.call_args.kwargs['server_port'], 7863)

    def test_missing_input(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            cli(['--task', 'ocrv2'])
        self.assertEqual(exc.exception.code, 2)


if __name__ == '__main__':
    main(verbosity=2)
