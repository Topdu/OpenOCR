# OpenOCR: An Open-Source Toolkit for General-OCR Research and Applications

## For More Information

Visit: [https://github.com/Topdu/OpenOCR](https://github.com/Topdu/OpenOCR)

## Recent Updates

- **0.2.0** adds multilingual OCR with `OpenOCRv2`, the `ocrv2`, `detv2` and `recv2` tasks, and a Gradio demo for CTC and AR recognition.
- **0.1.5** fixes a syntax error in the PDF page naming code that prevented OpenDoc from loading on Python 3.11 and earlier.
- **0.1.4** adds PDF input, parallel recognition of document elements and skill documentation.
- **0.1.3** unifies the OCR, document parsing and UniRec interfaces.
- **0.0.10** removes OpenCV version restrictions.
- **0.0.9** fixes a PyTorch inference bug.
- **0.0.8** adds automatic ONNX model downloads.
- **0.0.7** adds ONNX model export.

# Quick Start Guide

## Installation

Use a fresh Python 3.11 or later environment. One installation includes both OpenOCRv2 and OpenOCR.

```bash
# Install from PyPI after the 0.2.0 release
pip install openocr-python==0.2.0
```

Both versions default to `backend='onnx'` and `use_gpu='auto'`. Automatic device selection checks `torch.cuda.is_available()`. If PyTorch is missing or reports no CUDA device, inference runs on the CPU.

GPU inference requires ONNX Runtime's `CUDAExecutionProvider`. Use `use_gpu='true'` or `--use_gpu true` to request CUDA directly. Use `use_gpu='false'` or `--use_gpu false` to force CPU inference.

On first use, OpenOCRv2 downloads the ONNX models from [ModelScope](https://modelscope.cn/models/OpenOCRv2/OpenOCRv2-CPU). If the mirror is unavailable, it tries [Hugging Face](https://huggingface.co/Yesianrohn/OpenOCRv2-CPU). Subsequent runs reuse the cached files.

```bash
# Or build from the OpenOCR repository
git clone https://github.com/Topdu/OpenOCR.git
cd OpenOCR
python build_package.py
pip install ./build/dist/openocr_python-*.whl
```

Run Python examples outside the source checkout so that `openocr.py` does not shadow the installed package.

## OpenOCRv2

[Try OpenOCRv2 on Hugging Face Spaces](https://huggingface.co/spaces/hugging-apps/openocrv2) or see the [model guide](https://github.com/Topdu/OpenOCR/blob/main/docs/openocrv2.md) for the Transformers API and training instructions.

## Command Line Usage

### 1. Text Detection + Recognition (OCR)

Detect and recognize text in one step. OpenOCRv2 supports 229 languages across 10 scripts. OpenOCR supports Chinese and English.

**OpenOCRv2**

```bash
# Basic usage (mobile mode, CTC)
openocr --task ocrv2 --input_path path/to/img

# With visualization
openocr --task ocrv2 --input_path path/to/img --is_vis

# Process a directory with custom output
openocr --task ocrv2 --input_path ./images --output_path ./results --is_vis

# Read a PDF in server mode (AR)
openocr --task ocrv2 --input_path document.pdf --mode server
```

**OpenOCR**

```bash
# Basic usage
openocr --task ocr --input_path path/to/img

# With visualization
openocr --task ocr --input_path path/to/img --is_vis

# Process directory with custom output
openocr --task ocr --input_path ./images --output_path ./results --is_vis

# Use server mode (higher accuracy)
pip install torch torchvision
openocr --task ocr --input_path path/to/img --mode server --backend torch
```

### 2. Text Detection Only

Detect text regions without recognition.

**OpenOCRv2**

```bash
# Basic detection
openocr --task detv2 --input_path path/to/img

# With visualization
openocr --task detv2 --input_path path/to/img --is_vis

# Draw polygons for curved text
openocr --task detv2 --input_path path/to/img --det_box_type poly --is_vis
```

**OpenOCR**

```bash
# Basic detection
openocr --task det --input_path path/to/img

# With visualization
openocr --task det --input_path path/to/img --is_vis
```

### 3. Text Recognition Only

Recognize text from cropped words or lines.

**OpenOCRv2**

```bash
# Recognize a cropped word or line with CTC
openocr --task recv2 --input_path path/to/word.jpg --mode mobile

# Use the autoregressive recognizer
openocr --task recv2 --input_path path/to/word.jpg --kind ar

# Batch processing
openocr --task recv2 --input_path ./word_images --rec_batch_num 16
```

**OpenOCR**

```bash
# Basic recognition
openocr --task rec --input_path path/to/img

# Use server mode (higher accuracy)
pip install torch torchvision
openocr --task rec --input_path path/to/img --mode server --backend torch

# Batch processing
openocr --task rec --input_path ./word_images --rec_batch_num 16
```

### 4. Universal Recognition (UniRec)

Recognize text, formulas and tables with a vision-language model.

```bash
# Basic usage
openocr --task unirec --input_path path/to/img

# Process directory
openocr --task unirec --input_path ./images --output_path ./results
```

### 5. Document Parsing (OpenDoc)

Parse documents with layout analysis and text, formula and table recognition.

```bash
# Full document parsing with all outputs
openocr --task doc --input_path path/to/img --use_layout_detection --save_vis --save_json --save_markdown

# Parse PDF document
openocr --task doc --input_path document.pdf --use_layout_detection --save_vis --save_json --save_markdown

# Custom layout threshold
openocr --task doc --input_path path/to/img --use_layout_detection --save_vis --save_json --save_markdown --layout_threshold 0.5
```

## Launch Interactive Demos

```bash
# Install gradio
pip install gradio
```

### OpenOCRv2 Demo

Upload an image, choose CTC or AR and inspect the recognized text, numbered regions and confidence scores. You can also [try OpenOCRv2 online](https://huggingface.co/spaces/hugging-apps/openocrv2).

```bash
# Local access only
openocr --task launch_openocrv2_demo --server_port 7863

# Public share link
openocr --task launch_openocrv2_demo --server_port 7863 --share
```

### OpenOCR Demo

Launch the Gradio interface for OCR.

```bash
# Local access only
openocr --task launch_openocr_demo --server_port 7860

# Public share link
openocr --task launch_openocr_demo --server_port 7860 --share
```

### UniRec Demo

Launch the Gradio interface for universal recognition.

```bash
openocr --task launch_unirec_demo --server_port 7861 --share
```

### OpenDoc Demo

Launch the Gradio interface for document parsing.

```bash
openocr --task launch_opendoc_demo --server_port 7862 --share
```

## Python API Usage

### OCR Task

**OpenOCRv2**

```python
from openocr import OpenOCRv2

# Initialize OCR engine
ocr = OpenOCRv2(task='ocr', mode='mobile')

# Process a single image
result = ocr(
    image_path='path/to/image.jpg',
    save_dir='./output',
    is_visualize=True
)

# A single image returns a dictionary with text in reading order and region details
print(result['text'])
for region in result['regions']:
    print(region['text'], region['rec_score'], region['quad'])
```

For OpenOCRv2, `mode='mobile'` selects CTC (`kind='ctc'`, the default) and `mode='server'` selects autoregressive recognition (`kind='ar'`). Both modes use the selected backend.

For a PDF or directory, use `for name, page in ocr.iter_pages(path):` to read one page at a time. For OpenCV images, use `ocr(img_numpy=bgr)`.

**OpenOCR**

```python
import json
from openocr import OpenOCR

# Initialize OCR engine
ocr = OpenOCR(task='ocr', mode='mobile')

# Process single image
results, time_dicts = ocr(
    image_path='path/to/image.jpg',
    save_dir='./output',
    is_visualize=True
)

# Access results
for result in results:
    image_name, ocr_result = result.split('\t')
    ocr_result = json.loads(ocr_result)
    print(f"✅ OCR: {image_name} results: {ocr_result}")
```

### Detection Task

**OpenOCRv2**

```python
from openocr import OpenOCRv2

# Initialize detector
detector = OpenOCRv2(task='det')

# Detect text regions
result = detector(image_path='path/to/image.jpg')

# Access detection boxes
boxes = result['quads']
print(f"Found {len(boxes)} text regions")
```

**OpenOCR**

```python
from openocr import OpenOCR

# Initialize detector
detector = OpenOCR(task='det')

# Detect text regions
results = detector(image_path='path/to/image.jpg')

# Access detection boxes
boxes = results[0]['boxes']
print(f"Found {len(boxes)} text regions")
```

### Recognition Task

**OpenOCRv2**

```python
from openocr import OpenOCRv2

# Initialize recognizer
recognizer = OpenOCRv2(task='rec', mode='server')

# Recognize a cropped word or line
results = recognizer(image_path='path/to/word.jpg', batch_num=16)

# Access the recognition result
text, score = results[0]
print(f"Text: {text}, Confidence: {score}")
```

**OpenOCR**

```python
from openocr import OpenOCR

# Initialize recognizer
recognizer = OpenOCR(task='rec', mode='server', backend='torch') # pip install torch torchvision

# Recognize text
results = recognizer(image_path='path/to/word.jpg')

# Access recognition result
text = results[0]['text']
score = results[0]['score']
print(f"Text: {text}, Confidence: {score}")
```

### UniRec Task

```python
from openocr import OpenOCR

# Initialize UniRec
unirec = OpenOCR(task='unirec')

# Recognize text/formula/table
result_text, generated_ids = unirec(
    image_path='path/to/image.jpg',
    max_length=2048
)
print(f"Result: {result_text}")
```

### Document Parsing Task

```python
from openocr import OpenOCR

# Initialize OpenDoc
doc_parser = OpenOCR(
    task='doc',
    use_layout_detection=True,
)

# Parse document
result = doc_parser(image_path='path/to/document.jpg')

# Save results
doc_parser.save_to_markdown(result, './output')
doc_parser.save_to_json(result, './output')
doc_parser.save_visualization(result, './output')
```

## Common Parameters

- `--task` selects `ocrv2`, `detv2`, `recv2`, `ocr`, `det`, `rec`, `unirec`, `doc` or a demo.
- `--input_path` accepts an image, PDF or directory for supported tasks.
- `--output_path` sets the output directory. The default is `openocr_output/{task}/`.
- `--use_gpu` accepts `auto` (default), `true` or `false`. Use `--use_gpu false` to run on CPU.
- `--mode` selects `mobile` (default) or `server` for both versions.
- `--is_vis` saves visualizations for OCR and detection.
- `--rec_format` sets one or more expected text formats for `ocr` and `rec`, such as `AA999 9999`, where `A` is an uppercase letter and `9` is a digit. See [Expected Text Formats](https://github.com/Topdu/OpenOCR/blob/main/docs/openocr.md#4-expected-text-formats).
- `--save_vis`, `--save_json` and `--save_markdown` select OpenDoc outputs.

For OpenOCRv2, run `openocr --task ocrv2 --help` to see all options.

- `--backend onnx` is the default. OpenVINO, TensorRT and PyTorch require the corresponding runtime and an explicit choice of `--backend openvino`, `--backend tensorrt` or `--backend torch`.
- `--mode mobile` is equivalent to `--kind ctc`. Use `--mode server` or `--kind ar` for autoregressive recognition.
- `--precision` selects `int8`, `fp32`, `fp16` or `int4` where supported. PyTorch uses FP32.
- `--drop_score` filters OCR results below the given recognition confidence. Defaults are 0.60 for CTC and 0.55 for AR.
- `--reading_order` selects `layout` (default) or `top_left`. Use `--no-deduplicate` to keep overlapping results.
- `--download-only` fetches the selected model for later use with `--offline`.
- `--model_dir` points to a local OpenOCRv2 snapshot. Individual `--onnx_det_model_path` and `--onnx_rec_model_path` files must belong to the same V2 snapshot, including its vocabulary and metadata.

## Output Structure

The `openocr` command saves results under `openocr_output/{task}/` by default. Use `--output_path` to choose a different directory.

**OpenOCRv2**

Each JSONL line contains one page or crop. For OCR and detection, `--is_vis` also saves numbered images in the task's `vis/` directory.

```text
openocr_output/ocrv2/ocrv2_results.jsonl
openocr_output/detv2/detv2_results.jsonl
openocr_output/recv2/recv2_results.jsonl
```

**OpenOCR**

OpenOCR writes text files for OCR, detection and recognition. The OCR file includes pages with recognized text.

```text
openocr_output/ocr/system_results.txt
openocr_output/det/det_results.txt
openocr_output/rec/rec_results.txt
```

UniRec writes `unirec_results.txt`. OpenDoc saves JSON, Markdown and visualizations according to the selected flags.
