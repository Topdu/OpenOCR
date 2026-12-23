from unittest import TestCase
from unittest.mock import Mock

import torch

from openrec.postprocess.mgp_postprocess import MPGLabelDecode


class WordPieceDecodeTests(TestCase):

    def setUp(self):
        self.decoder = MPGLabelDecode(only_char=True)
        self.decoder.wp_tokenizer = Mock()

    def test_missing_separator_keeps_last_character_and_probability(self):
        self.decoder.wp_tokenizer.decode.return_value = 'cats'
        result = self.decoder.wp_decode(torch.tensor([[4937, 2015]]),
                                        torch.tensor([[0.9, 0.2]]))
        self.assertEqual(result[0][0], 'cats')
        self.assertAlmostEqual(result[0][1], 0.18)

    def test_missing_separator_does_not_inflate_fusion_confidence(self):
        self.decoder.wp_tokenizer.decode.return_value = 'cats'
        result = self.decoder.wp_decode(torch.tensor([[4937, 2015]]),
                                        torch.tensor([[0.9, 0.2]]))
        fused = self.decoder.final_decode([('cars', 0.6)], [('caps', 0.4)],
                                          result)
        self.assertEqual(fused, [('cars', 0.6)])

    def test_separator_ends_text_and_is_included_in_confidence(self):
        self.decoder.wp_tokenizer.decode.return_value = 'cat [SEP] [PAD]'
        result = self.decoder.wp_decode(torch.tensor([[4937, 102, 0]]),
                                        torch.tensor([[0.9, 0.5, 0.1]]))
        self.assertEqual(result[0][0], 'cat ')
        self.assertAlmostEqual(result[0][1], 0.45)

    def test_single_token_without_probabilities(self):
        self.decoder.wp_tokenizer.decode.return_value = 'a'
        self.assertEqual(self.decoder.wp_decode(torch.tensor([[1037]])),
                         [('a', 1.0)])
