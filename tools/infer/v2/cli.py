"""Run OpenOCRv2 on images, PDFs or directories and write one JSON object per page."""

import argparse
from contextlib import contextmanager, redirect_stdout
import json
import math
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return number


def _score(value):
    score = float(value)
    if not 0 <= score <= 1:
        raise argparse.ArgumentTypeError('expected a finite score from 0 to 1')
    return score


def _parser():
    parser = argparse.ArgumentParser(
        prog='openocr-v2',
        description=__doc__,
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  openocr-v2 page.jpg
  openocr-v2 --input_path pages/ --backend openvino --output_path pages.jsonl
  openocr-v2 word.png --task rec --kind ar --backend onnx
  openocr-v2 --download-only --backend onnx --precision int8""",
    )
    add = parser.add_argument
    add('image', nargs='?', help='Image, PDF or directory')
    add('--input_path', '--input-path', help='Alternative to the positional input')
    add('--output_path',
        '--output-path',
        type=Path,
        help='UTF-8 JSONL file (default: stdout)')
    add('--task',
        choices=('ocr', 'det', 'rec'),
        default='ocr',
        help='Full OCR, detection only, or recognition only (default: ocr)')
    _model_arguments(parser)
    return parser


def _model_arguments(parser, *, demo=False):
    add = parser.add_argument
    family = parser.add_mutually_exclusive_group()
    family.add_argument('--kind',
                        choices=('ctc', 'ar'),
                        help='Recognizer family (default: ctc)')
    family.add_argument('--mode',
                        choices=('mobile', 'server'),
                        help='mobile selects CTC, server selects AR')
    add('--backend',
        choices=('auto', 'onnx', 'ort', 'openvino', 'tensorrt', 'torch'),
        default='onnx',
        help='Inference backend (default: ONNX Runtime)')
    add('--precision',
        choices=('fp32', 'fp16', 'int8', 'int4'),
        help='Model profile (default: selected by the backend)')
    add('--use_gpu',
        '--use-gpu',
        choices=('auto', 'true', 'false'),
        default='auto',
        help=('Prefer GPU with CPU fallback (auto), require GPU (true), '
              'or force CPU (false)'))
    add('--threads',
        type=_positive,
        default=4,
        help='CPU inference threads (default: 4)')
    add('--model_dir', '--model-dir', help='Local model directory')
    add('--cache_dir', '--cache-dir', help='Model cache directory')
    add('--offline',
        '--no_auto_download',
        action='store_true',
        help='Use local files only')
    if not demo:
        add('--onnx_det_model_path', help='Detector file inside a V2 ONNX snapshot')
        add('--onnx_rec_model_path', help='Recognizer file inside a V2 ONNX snapshot')
        add('--download-only',
            '--download_only',
            action='store_true',
            help=('Fetch or verify the selected model and print its directory '
                  'without running OCR'))
    add('--revision', help='Hugging Face model revision or commit hash')
    add('--engine',
        choices=('auto', 'prebuilt', 'build'),
        default='auto',
        help='TensorRT engine selection (default: auto)')
    add('--rebuild', action='store_true', help='Force a fresh TensorRT engine build')
    add('--reading_order',
        '--reading-order',
        choices=('layout', 'top_left'),
        default='layout',
        help='OCR reading order (default: layout)')
    add('--no-deduplicate',
        '--no_deduplicate',
        action='store_true',
        help='Keep overlapping OCR regions')
    add('--drop_score',
        '--drop-score',
        type=_score,
        help='Minimum OCR recognition confidence, from 0 to 1')
    add('--rec_batch_num',
        '--rec-batch-num',
        type=_positive,
        default=32,
        help='Maximum recognition crop group size (default: 32)')


def _json_value(value):
    """Convert NumPy scalars/arrays recursively and map nonfinite scores to null."""
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, 'tolist'):
        return _json_value(value.tolist())
    return value


@contextmanager
def _output(path, stdout):
    if path is None or path == Path('-'):
        yield stdout
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode='w',
                                encoding='utf-8',
                                dir=path.parent,
                                delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            yield stream
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def standalone_main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.image is not None and args.input_path is not None:
        parser.error('use either a positional input or --input_path')
    image = args.image or args.input_path
    if not image and not args.download_only:
        parser.error('supply an image, PDF or directory, or use --download-only')
    if args.download_only and (args.rebuild or args.output_path is not None):
        parser.error('--download-only does not build engines or write OCR results')
    if args.output_path is not None and args.output_path != Path('-'):
        if args.output_path.is_dir() or args.output_path.resolve() == Path(
                image).resolve():
            parser.error('--output_path must be a file distinct from the input')

    common = _model_options(args)
    stdout = sys.stdout
    # Keep library messages off the JSONL stream, including during initialization.
    with redirect_stdout(sys.stderr):
        from . import OpenOCRv2

        if args.download_only:
            print(OpenOCRv2.download_model(**common), file=stdout)
            return
        with OpenOCRv2(**common, **_inference_options(args)) as ocr:
            with _output(args.output_path, stdout) as out:
                for name, result in ocr.iter_pages(image):
                    _write_row(out, args.task, name, result)


def _model_options(args):
    from .api import _kind
    from .loading import onnx_paths
    if getattr(args, 'onnx_det_model_path', None) or getattr(
            args, 'onnx_rec_model_path', None):
        args.model_dir, args.kind, args.precision = onnx_paths(
            args.onnx_det_model_path, args.onnx_rec_model_path, args.model_dir,
            _kind(args.mode, args.kind) if args.mode else args.kind, args.precision,
            _TASKS.get(args.task, args.task))
    return dict(task=args.task,
                kind=_kind(args.mode, args.kind),
                precision=args.precision,
                backend=args.backend,
                use_gpu=args.use_gpu,
                model_dir=args.model_dir,
                cache_dir=args.cache_dir,
                auto_download=not args.offline,
                revision=args.revision,
                engine=args.engine)


def _inference_options(args):
    return dict(rebuild=args.rebuild,
                num_threads=args.threads,
                reading_order=args.reading_order,
                deduplicate=not args.no_deduplicate,
                drop_score=args.drop_score,
                rec_batch_num=args.rec_batch_num)


def _write_row(out, task, name, result):
    if task == 'rec':
        text, score = result
        result = {'text': text, 'score': score}
    row = _json_value({'image': str(name), **result})
    print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=out, flush=True)


_TASKS = {'ocrv2': 'ocr', 'detv2': 'det', 'recv2': 'rec'}


def save_results(ocr, source, color, save_dir, is_visualize, page_batch):
    """Use the same filenames and JSONL schema as the unified CLI."""
    folder = Path(save_dir).expanduser()
    if is_visualize:
        from .visualize import visualized_pages
        rows = visualized_pages(ocr, source, folder / 'vis', ocr.det_box_type, color)
    else:
        rows = ocr.iter_pages(source, color=color, page_batch=page_batch)
    results = []
    with _output(folder / f'{ocr.task}v2_results.jsonl', sys.stdout) as out:
        for index, (name, result) in enumerate(rows):
            _write_row(out, ocr.task, name or f'image_{index}', result)
            results.append(result)
    return results


def unified_main(argv=None, *, demo=False):
    """Use the existing openocr --task convention, including directory output."""
    parser = argparse.ArgumentParser(
        prog='openocr',
        allow_abbrev=False,
        description='Launch the OpenOCRv2 demo'
        if demo else 'OpenOCRv2 image and PDF inference',
    )
    add = parser.add_argument
    if demo:
        add('--task', choices=['launch_openocrv2_demo'], required=True)
        add('--server_port',
            type=_positive,
            default=7863,
            help='Local port (default 7863)')
        add('--server_name',
            default='127.0.0.1',
            help='Bind address (default 127.0.0.1)')
        add('--share', action='store_true', help='Create a public Gradio share link')
    else:
        add('--task', choices=list(_TASKS), required=True)
        add('--input_path', '--input-path', type=Path, help='Image, PDF or directory')
        add('--output_path',
            '--output-path',
            type=Path,
            help='Output directory (default openocr_output/{task})')
        add('--is_vis',
            '--is-vis',
            '--is_visualize',
            action='store_true',
            help='Draw OCR or detection boxes')
        add('--det_box_type',
            '--det-box-type',
            choices=['quad', 'poly'],
            default='quad',
            help='Geometry to draw for --is_vis (default quad)')
    _model_arguments(parser, demo=demo)
    args = parser.parse_args(argv)
    common = _model_options(args)
    runtime = _inference_options(args)
    if demo:
        from .demo import launch_demo
        common.pop('task')
        if args.server_port > 65535:
            parser.error('--server_port must be between 1 and 65535')
        launch_demo(share=args.share,
                    server_name=args.server_name,
                    server_port=args.server_port,
                    **common,
                    **runtime)
        return

    from . import OpenOCRv2
    task = common['task'] = _TASKS[args.task]
    if args.download_only:
        if args.rebuild or args.output_path or args.is_vis:
            parser.error('--download-only does not build engines or write results')
        print(OpenOCRv2.download_model(**common))
        return
    if not args.input_path:
        parser.error('--input_path is required for inference')
    source = args.input_path.expanduser()
    if not source.exists():
        parser.error(f'Input does not exist: {source}')
    if args.is_vis and task == 'rec':
        parser.error('--is_vis requires ocrv2 or detv2')
    directory = (args.output_path or Path('openocr_output') / args.task).expanduser()
    if directory.exists() and not directory.is_dir():
        parser.error('--output_path must be a directory')
    dest = directory / f'{args.task}_results.jsonl'
    if source.resolve() == dest.resolve():
        parser.error('Input and result paths must differ')
    count = 0
    with OpenOCRv2(**common, **runtime) as ocr, _output(dest, sys.stdout) as out:
        if args.is_vis:
            from .visualize import visualized_pages
            rows = visualized_pages(ocr, source, directory / 'vis', args.det_box_type)
        else:
            rows = ocr.iter_pages(source)
        for name, result in rows:
            _write_row(out, task, name, result)
            count += 1
        if not count:
            parser.error('The input contains no supported images or PDF pages')
    print(f'Saved {count} result(s) to {dest}')
