"""Use the expected format of a text to settle characters that look alike."""
import string

import numpy as np

SYMBOLS = {'A': set(string.ascii_uppercase), '9': set(string.digits)}

# A format is rejected if it needs a character less probable than this, so that
# text which is not in the format (a word next to a race number) is kept.
MIN_PROB = 1e-4


class RecFormat(object):
    """Fit CTC output to one or more expected formats.

    In a format, `A` is an uppercase letter, `9` is a digit and punctuation
    stands for itself, so `AA-999` describes `HM-432`.
    """

    def __init__(self, formats, character):
        """
        Args:
            formats (str | list[str]): one or more expected formats.
            character (list[str]): characters of the decoder, blank included.
        """
        if not isinstance(formats, (list, tuple)):
            formats = [formats]
        self.character = character
        # YAML reads the format 9999 as a number.
        self.formats = [self._parse(str(fmt)) for fmt in formats]

    def _parse(self, fmt):
        """Return the class indices allowed at each position of a format."""
        if not fmt:
            raise ValueError('rec_format must not contain an empty format.')
        positions = []
        for symbol in fmt:
            if symbol not in SYMBOLS and symbol not in string.punctuation:
                raise ValueError(
                    f"Unknown symbol '{symbol}' in rec_format '{fmt}'. Use 'A' "
                    "for an uppercase letter, '9' for a digit, and punctuation "
                    'for itself.')
            allowed = SYMBOLS.get(symbol, {symbol})
            index = [i for i, c in enumerate(self.character) if c in allowed]
            if not index:
                raise ValueError(
                    f"rec_format '{fmt}' needs '{symbol}', which is not in the "
                    'character dictionary of the model.')
            positions.append(np.array(index))
        return positions

    def __call__(self, probs):
        """Return the text in the most probable format, or None if none fits.

        Args:
            probs (numpy.ndarray): probabilities of shape (frames, classes).
        """
        chars = self._split(probs)
        best_text, best_score = None, -np.inf
        for positions in self.formats:
            if len(positions) != len(chars):
                continue
            index = [
                allowed[char[allowed].argmax()]
                for char, allowed in zip(chars, positions)
            ]
            prob = np.array([char[i] for char, i in zip(chars, index)])
            if prob.min() < MIN_PROB:
                continue
            score = np.log(prob).sum()
            if score > best_score:
                best_text = ''.join(self.character[i] for i in index)
                best_score = score
        return best_text

    @staticmethod
    def _split(probs):
        """Return the class probabilities of each character read by CTC."""
        index = probs.argmax(axis=1)
        starts = np.flatnonzero(np.diff(index)) + 1
        return [
            frames.max(axis=0) for frames in np.split(probs, starts)
            if len(frames) and frames[0].argmax() != 0
        ]
