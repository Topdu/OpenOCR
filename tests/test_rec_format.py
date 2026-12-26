"""Offline tests for expected-format decoding of recognized text."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from openocr import OpenOCR
from openocr import main as cli
from openocr.openrec.postprocess import build_post_process
from openocr.openrec.postprocess.rec_format import RecFormat

CHARS = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-'


def make_preds(*chars):
    """Build CTC output of shape (1, frames, classes) from one dict per character.

    Each dict maps characters to probabilities. The highest one is what plain
    decoding reads, and a blank frame follows every character.
    """
    preds = np.full((1, 2 * len(chars), len(CHARS) + 1), 1e-9, np.float32)
    for i, probs in enumerate(chars):
        for char, prob in probs.items():
            preds[0, 2 * i, CHARS.index(char) + 1] = prob
        preds[0, 2 * i + 1, 0] = 1.0
    return preds


def clear(text):
    return [{char: 0.99} for char in text]


ZERO_OR_O = {'0': 0.97, 'O': 0.02}
O_OR_ZERO = {'O': 0.97, '0': 0.02}


class RecFormatDecodeTests(unittest.TestCase):

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dict_path = str(Path(folder.name) / 'dict.txt')
        Path(self.dict_path).write_text('\n'.join(CHARS), encoding='utf-8')

    def decoder(self, rec_format=None):
        return build_post_process({
            'name': 'CTCLabelDecode',
            'character_dict_path': self.dict_path
        }, {'rec_format': rec_format})

    def read(self, rec_format, *chars):
        result = self.decoder(rec_format)(make_preds(*chars),
                                          torch_tensor=False)
        return result[0][0]

    def test_letter_position_reads_zero_as_o(self):
        self.assertEqual(self.read('AA999', ZERO_OR_O, *clear('B101')),
                         'OB101')

    def test_digit_position_reads_o_as_zero(self):
        self.assertEqual(self.read('AAA9', *clear('ABC'), O_OR_ZERO), 'ABC0')

    def test_without_format_text_is_unchanged(self):
        for empty in (None, [], ''):
            with self.subTest(rec_format=empty):
                self.assertEqual(
                    self.read(empty, ZERO_OR_O, *clear('B101')), '0B101')

    def test_format_of_matching_length_is_used(self):
        formats = ['AA999', '9999']
        self.assertEqual(self.read(formats, ZERO_OR_O, *clear('B101')),
                         'OB101')
        self.assertEqual(self.read(formats, *clear('123'), O_OR_ZERO), '1230')

    def test_most_probable_format_wins(self):
        chars = [{'8': 0.90, 'B': 0.05}, {'0': 0.60, 'O': 0.39}]
        for formats in (['A9', '9A'], ['9A', 'A9']):
            with self.subTest(formats=formats):
                self.assertEqual(self.read(formats, *chars), '8O')

    def test_other_length_is_unchanged(self):
        self.assertEqual(self.read('AA999', ZERO_OR_O, *clear('B10')), '0B10')

    def test_word_that_does_not_fit_is_unchanged(self):
        self.assertEqual(self.read('AA999', *clear('TOTAL')), 'TOTAL')

    def test_punctuation_matches_itself(self):
        self.assertEqual(self.read('AA-99', ZERO_OR_O, *clear('B-10')),
                         'OB-10')
        self.assertEqual(self.read('AA-99', ZERO_OR_O, *clear('B110')),
                         '0B110')

    def test_repeated_frames_are_one_character(self):
        preds = np.repeat(make_preds(ZERO_OR_O, *clear('B11')), 3, axis=1)
        self.assertEqual(
            self.decoder('AA99')(preds, torch_tensor=False)[0][0], 'OB11')

    def test_score_is_that_of_plain_decoding(self):
        preds = make_preds(ZERO_OR_O, *clear('B101'))
        plain = self.decoder()(preds, torch_tensor=False)[0][1]
        self.assertEqual(
            self.decoder('AA999')(preds, torch_tensor=False)[0][1], plain)

    def test_batch_items_are_independent(self):
        preds = np.concatenate([
            make_preds(ZERO_OR_O, *clear('B101')),
            make_preds(*clear('TOTAL')),
        ])
        result = self.decoder('AA999')(preds, torch_tensor=False)
        self.assertEqual([text for text, _ in result], ['OB101', 'TOTAL'])

    def test_empty_text_is_unchanged(self):
        preds = np.zeros((1, 4, len(CHARS) + 1), np.float32)
        preds[..., 0] = 1.0
        self.assertEqual(self.decoder('99')(preds, torch_tensor=False)[0][0],
                         '')

    def test_number_from_yaml_is_accepted(self):
        self.assertEqual(self.read(9999, *clear('123'), O_OR_ZERO), '1230')
        self.assertEqual(self.read([9999], *clear('123'), O_OR_ZERO), '1230')

    def test_unknown_symbol_is_rejected(self):
        for bad in ('AB101', 'aa99', ['AA999', '']):
            with self.subTest(rec_format=bad), self.assertRaisesRegex(
                    ValueError, 'rec_format'):
                self.decoder(bad)

    def test_symbol_missing_from_dictionary_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'dictionary'):
            self.decoder('99/99')

    def test_only_single_characters_of_the_dictionary_are_used(self):
        fit = RecFormat('A', ['blank', '', 'AB', 'A'])
        self.assertEqual(fit(np.array([[0.0, 0.5, 0.3, 0.2]])), 'A')

    def test_decoder_without_format_support_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'CTCLabelDecode'):
            build_post_process({
                'name': 'NRTRLabelDecode',
                'character_dict_path': self.dict_path
            }, {'rec_format': 'AA999'})


class FakeEngine:
    """Stands in for the ONNX recognizer and reads every image as 0B101."""

    def __init__(self, *args, **kwargs):
        pass

    def run(self, images):
        from tools.infer_rec import DEFAULT_DICT_PATH_REC
        with open(DEFAULT_DICT_PATH_REC, encoding='utf-8') as fin:
            chars = fin.read().splitlines()
        preds = np.full((len(images), 10, len(chars) + 2), 1e-9, np.float32)
        preds[:, 1::2, 0] = 1.0
        for i, probs in enumerate([ZERO_OR_O, *clear('B101')]):
            for char, prob in probs.items():
                preds[:, 2 * i, chars.index(char) + 1] = prob
        return [preds]


class FakeDetector:

    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, **kwargs):
        box = [[0, 0], [90, 0], [90, 30], [0, 30]]
        return [{'boxes': np.array([box], np.float32)}]


@patch('tools.infer.onnx_engine.ONNXEngine', FakeEngine)
class RecFormatInterfaceTests(unittest.TestCase):
    image = np.zeros((32, 96, 3), np.uint8)

    def read_rec(self, **kwargs):
        model = OpenOCR(task='rec', onnx_rec_model_path='rec.onnx', **kwargs)
        return model(img_numpy=self.image)[0]['text']

    def read_ocr(self, **kwargs):
        with patch('tools.infer_e2e.OpenDetector', FakeDetector):
            model = OpenOCR(task='ocr',
                            onnx_rec_model_path='rec.onnx',
                            **kwargs)
        return model(img_numpy=self.image)[0][0][0]['transcription']

    def test_rec_task(self):
        self.assertEqual(self.read_rec(rec_format=['AA999', '9999']), 'OB101')
        self.assertEqual(self.read_rec(), '0B101')

    def test_ocr_task(self):
        self.assertEqual(self.read_ocr(rec_format=['AA999', '9999']), 'OB101')
        self.assertEqual(self.read_ocr(), '0B101')

    def test_cli(self):
        for task in ('rec', 'ocr'):
            for extra, expected in ((['--rec_format', 'AA999', '9999'],
                                     ['AA999', '9999']), ([], None)):
                with self.subTest(task=task, extra=extra), \
                        TemporaryDirectory() as folder, \
                        patch('openocr.openocr.OpenOCR') as model:
                    (Path(folder) / 'bib.jpg').touch()
                    result = {'text': '', 'score': 0.0, 'elapse': 0.0}
                    model.return_value.return_value = ([result], [])
                    cli(['--task', task, '--input_path', folder,
                         '--output_path', folder, *extra])
                    self.assertEqual(model.call_args.kwargs['rec_format'],
                                     expected)


if __name__ == '__main__':
    unittest.main()
