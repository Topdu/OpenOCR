# SPDX-License-Identifier: Apache-2.0
"""Optional, locally hosted Gradio interface for the OpenOCRv2 page pipeline."""
from concurrent.futures import ThreadPoolExecutor
from inspect import signature
from math import isfinite
from time import perf_counter

from .api import OpenOCRv2

_HEADER = """
<div style="text-align:center; padding:1.25rem 0">
  <h1 style="margin:0">OpenOCRv2</h1>
  <p style="margin:.5rem 0 1rem">Multilingual text detection and recognition
    &middot; FVL Lab, OpenOCR Team</p>
  <nav style="display:flex;gap:1.75rem;justify-content:center;flex-wrap:wrap">
    <a href="https://github.com/Topdu/OpenOCR" target="_blank" rel="noopener">GitHub</a>
    <a href="https://github.com/Topdu/OpenOCR/blob/main/docs/openocrv2.md"
       target="_blank" rel="noopener">Quick start</a>
    <a href="https://huggingface.co/Yesianrohn/OpenOCRv2"
       target="_blank" rel="noopener">Model card</a>
  </nav>
</div>
"""


def _gradio():
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError(
            'Install a compatible Gradio release with pip install -U "gradio>=6" '
            'and the OpenOCRv2 backend of your choice.') from exc
    return gr


def _score(value):
    return float(value) if value is not None and isfinite(value) else None


class _Runner:
    """All stateful sessions, including TensorRT streams, stay on one worker."""

    def __init__(self, options):
        self.options = options
        self.models = {}
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='openocr-v2')

    def __call__(self, image, kind, threshold):
        return self.worker.submit(self._process, image, kind, threshold).result()

    def _process(self, image, kind, threshold):
        import numpy as np
        from .visualize import draw_boxes

        if kind not in ('ctc', 'ar') or not 0 <= threshold <= 1:
            raise ValueError(
                'Choose CTC or AR and a confidence threshold between 0 and 1.')
        if kind not in self.models:
            self.models[kind] = OpenOCRv2(kind=kind,
                                          drop_score=threshold,
                                          **self.options)
        model = self.models[kind]
        if model.drop_score != threshold:
            # Bind the new cutoff before deduplication and layout sorting. Keep
            # the existing detector, recognizer and compiled engine caches.
            previous = model._pipe
            model.drop_score = threshold
            model._pipe = model._pipeline(model.det, model.rec)
            if hasattr(previous, 'close'):
                previous.close()

        start = perf_counter()
        page = model.ocr(image, color='rgb')
        elapsed = perf_counter() - start
        field = 'polygon' if model.det_box_type == 'poly' else 'quad'
        boxes, rows, details = [], [], []
        for index, region in enumerate(page['regions'], 1):
            box = np.asarray(region[field]).reshape(-1, 2)
            boxes.append(box)
            det, rec = _score(region['det_score']), _score(region['rec_score'])
            rows.append([index, region['text'], det, rec])
            details.append(
                dict(id=index,
                     text=region['text'],
                     det_score=det,
                     rec_score=rec,
                     points=box.tolist()))
        label = 'region' if len(rows) == 1 else 'regions'
        status = (
            f'**{len(rows)} {label}** · {model.backend} · {model.precision.upper()} · '
            f'{elapsed:.2f} s for OCR')
        if not rows:
            status += ' · Try lowering the recognition threshold.'
        return draw_boxes(image, boxes), '\n'.join(page['text']), status, rows, details


def create_demo(**options):
    """Return Gradio Blocks. Model options are forwarded to OpenOCRv2 on first use."""
    gr = _gradio()
    kind = options.pop('kind', 'ctc')
    fixed = options.pop('drop_score', None)
    if kind not in ('ctc', 'ar'):
        raise ValueError("kind must be 'ctc' or 'ar'")
    if fixed is not None and (isinstance(fixed, bool) or not 0 <= fixed <= 1):
        raise ValueError('drop_score must be between 0 and 1')

    def cutoff(choice):
        if fixed is not None:
            return float(fixed)
        return 0.60 if choice == 'ctc' else 0.55

    runner = _Runner(options)

    def recognize(image, choice, threshold):
        if image is None:
            raise gr.Error('Upload an image before running OCR.')
        return runner(image, choice, threshold)

    # Gradio 6 moved the theme from Blocks to launch.
    style = {
        'theme': gr.themes.Soft()
    } if 'theme' in signature(gr.Blocks).parameters else {}
    with gr.Blocks(title='OpenOCRv2', analytics_enabled=False, **style) as demo:
        gr.HTML(_HEADER)
        with gr.Row():
            with gr.Column():
                image = gr.Image(label='Input image',
                                 type='numpy',
                                 image_mode='RGB',
                                 height=380)
                recognizer = gr.Radio(
                    [('CTC', 'ctc'), ('AR', 'ar')],
                    value=kind,
                    label='Recognizer',
                    info='Choose CTC for speed or AR for autoregressive decoding.')
                threshold = gr.Slider(
                    0,
                    1,
                    value=cutoff(kind),
                    step=0.01,
                    label='Minimum recognition confidence',
                    info='Lower the threshold to include less certain text.')
                with gr.Row():
                    run = gr.Button('Run OCR', variant='primary', scale=3)
                    clear = gr.ClearButton(value='Clear', scale=1)
                gr.Markdown(
                    'The model loads on first use. The first run may take longer.')
            with gr.Column():
                annotated = gr.Image(label='Numbered regions',
                                     interactive=False,
                                     height=380,
                                     format='png')
                status = gr.Markdown()
                text = gr.Textbox(label='Recognized text', lines=7, interactive=False)
        table = gr.Dataframe(headers=['#', 'Text', 'Detection', 'Recognition'],
                             datatype=['number', 'str', 'number', 'number'],
                             label='Regions and confidence scores',
                             type='array',
                             interactive=False,
                             wrap=True)
        with gr.Accordion('Region coordinates in pixels', open=False):
            details = gr.JSON(label='Regions')
        outputs = [annotated, text, status, table, details]
        recognizer.change(cutoff, inputs=recognizer, outputs=threshold, queue=False)
        run.click(recognize,
                  inputs=[image, recognizer, threshold],
                  outputs=outputs,
                  concurrency_limit=1,
                  api_name='ocr')
        clear.add([image, *outputs])
    return demo


def launch_demo(*, share=False, server_name='127.0.0.1', server_port=7863, **options):
    """Launch the OpenOCRv2 demo on loopback unless explicitly configured otherwise."""
    demo = create_demo(**options)
    style = {
        'theme': _gradio().themes.Soft()
    } if 'theme' in signature(demo.launch).parameters else {}
    demo.queue().launch(share=share,
                        server_name=server_name,
                        server_port=server_port,
                        **style)
    return demo
