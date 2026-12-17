"""Share one H=32 plan across all aspect ratios. Keep the full recognition alphabet."""
from pathlib import Path
from types import SimpleNamespace


def ladder(step=32, cap=640, alignment=32, minimum=64):
    """Map the original 20 aspect ratios to a smaller set of image widths."""
    if not (12 <= step <= 40 and alignment in (16, 32, 64, 96, 128) and
            64 <= minimum <= cap <= 640 and minimum % 16 == 0 and cap % 16 == 0):
        raise ValueError('Invalid recognition width ladder')
    return [
        min(cap, max(minimum,
                     round(ratio * step / alignment) * alignment))
        for ratio in range(1, 21)
    ]


def compact_config(widths):
    if (len(widths) != 20 or list(widths) != sorted(widths) or
            any(type(w) is not int or w % 16 or not 64 <= w <= 640 for w in widths)):
        raise ValueError('Need 20 non-decreasing widths in [64,640] in steps of 16')
    return dict(base_shape=[[w, 32] for w in widths],
                base_h=32,
                ceil=False,
                max_ratio=20)


def make_recognizer(rec, plan, widths, **options):
    from .pipeline import Recognizer
    cfg = compact_config(widths)
    # The accelerated CTC path needs the original decode functions and vocabulary,
    # but no encoder or FC parameters from PyTorch.
    proxy = SimpleNamespace(_source=rec._source,
                            characters=rec.characters,
                            config=SimpleNamespace(preprocess_config=cfg,
                                                   variant=rec.config.variant))
    if rec.config.variant == 'ar':
        proxy.model = rec.model
    engine = Recognizer(proxy, single_plan=Path(plan), **options)
    low, _, high = engine.engines['wide'].engine.get_tensor_profile_shape('images', 0)
    if low[2] != 32 or high[2] != 32 or low[3] > min(widths) or high[3] < max(
            widths) or high[0] < engine.micro:
        raise ValueError(
            'Selected engine does not cover the width ladder and microbatch')
    return engine
