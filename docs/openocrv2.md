# OpenOCRv2: A general OCR system for scenes, documents, and multiple languages

⚡\[[Quick Start](#quick-start)\] \[[Live Demo](https://huggingface.co/spaces/hugging-apps/openocrv2)\] \[[Training](#model-training)\] \[[Technical Report](https://arxiv.org/abs/2612.19433)\] \[[Model](https://huggingface.co/Yesianrohn/OpenOCRv2)\] \[[Evaluation Data](https://huggingface.co/datasets/Yesianrohn/OpenOCRv2-Eval)\] \[[Leaderboard & Viewer](https://huggingface.co/spaces/Yesianrohn/OpenOCRv2-Eval-Viewer)\] \[[Citation](#citation)\]

## Introduction

OpenOCRv2 is the second-generation general OCR system from the OpenOCR Team. Its detector builds on [LRANet](https://github.com/ychensu/LRANet-PP) and [Prism](https://arxiv.org/abs/2611.26254). It predicts low-rank text contours with complementary dense and sparse supervision and uses a compact backbone with deformable feature adapters. The recognizers build on [SVTRv2](./svtrv2.md) and use a staged visual encoder with local convolutional blocks and global attention blocks.

The two pipelines share the detector and use independently trained recognizers. The AR recognizer prioritizes accuracy, and the CTC recognizer uses parallel decoding for faster inference. Both pipelines are evaluated on the ICDAR Series Benchmark, CC-OCR, and OCRBench v2 Subset.

## Language Support

Both the AR and CTC recognizers support **229 languages across 10 scripts**. You can use either recognizer without specifying the input language.

OpenOCRv2 supports Latin, Cyrillic, Chinese (Simplified and Traditional), Japanese, Korean, Arabic, Devanagari (Hindi), Bengali (Bangla), Thai, and Tibetan.

## Models

| Model | Parameters | Configuration | Pretrained weights |
| :--- | ---: | :--- | :--- |
| OpenOCRv2-Det | 9.4M | [Training](../configs/det/openocrv2/openocrv2_det.json), [Architecture](../configs/det/openocrv2/openocrv2_det_arch.yml) | [Hugging Face](https://huggingface.co/Yesianrohn/OpenOCRv2/tree/main/det) |
| OpenOCRv2-Rec-AR | 36.7M | [AR](../configs/rec/openocrv2/openocrv2_rec_ar.yml) | [Hugging Face](https://huggingface.co/Yesianrohn/OpenOCRv2/tree/main/rec_ar) |
| OpenOCRv2-Rec-CTC | 22.0M | [CTC](../configs/rec/openocrv2/openocrv2_rec_ctc.yml) | [Hugging Face](https://huggingface.co/Yesianrohn/OpenOCRv2/tree/main/rec_ctc) |

## Quick Start

[Try OpenOCRv2 on Hugging Face Spaces](https://huggingface.co/spaces/hugging-apps/openocrv2). Upload an image or select an example, choose AR or CTC, and click **Run OCR** to see the detected regions and recognized text. Thanks to Poli from Hugging Face for building the demo.

### Command Line Usage

Follow the [installation instructions](../QUICKSTART.md#installation) for `openocr-python` 0.2.0. Use `mobile` for CTC recognition or `server` for AR recognition.

```bash
# Text detection and recognition
openocr --task ocrv2 --input_path image.jpg --mode mobile
openocr --task ocrv2 --input_path image.jpg --mode server

# Text detection only
openocr --task detv2 --input_path image.jpg

# Text recognition only
openocr --task recv2 --input_path word.jpg
```

See [Python API Usage](../QUICKSTART.md#python-api-usage) and the [local demo](../QUICKSTART.md#openocrv2-demo).

### Transformers

Install the inference dependencies in the [Hugging Face model card](https://huggingface.co/Yesianrohn/OpenOCRv2) for your CPU or GPU environment. The pretrained models use the Transformers Python API.

```python
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel

repo = 'Yesianrohn/OpenOCRv2'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

with Image.open('image.jpg') as source:
    image = np.asarray(source.convert('RGB'))

det = AutoModel.from_pretrained(
    repo, subfolder='det', trust_remote_code=True).to(device).eval()
rec = AutoModel.from_pretrained(
    repo, subfolder='rec_ar', trust_remote_code=True).to(device).eval()
result = det.ocr(image, rec)

for region in result['regions']:
    print(region['text'], region['rec_score'], region['quad'].tolist())
```

Use `subfolder='rec_ctc'` for the CTC pipeline. `result['text']` contains the transcriptions in reading order. Use `reading_order='layout'` for layout-aware ordering and `deduplicate=True` to suppress overlapping regions. For detection only, call `det.detect([image])[0]`. For recognition only, pass a list of RGB text crops to `rec.recognize(crops)`.

## Model Training

Run the following commands from the OpenOCR repository root. Install compatible PyTorch and torchvision builds for your device before installing the training dependencies.

### Text Detection

Install the toolkit and [detection training dependencies](../configs/det/openocrv2/requirements.txt).

```bash
pip install -r requirements.txt -r configs/det/openocrv2/requirements.txt
```

Set `train.parquet_files` in [openocrv2_det.json](../configs/det/openocrv2/openocrv2_det.json) to your Parquet shards. Each record uses `image` for encoded image bytes and `label` for a JSON list of text regions, each with a `points` polygon. The configuration references the LRA contour basis in [assets](../assets/lra_totaltext_14.npz).

```bash
python tools/prepare_backbone.py \
    --backbone hgnetv2_b4 --deformable \
    --output output/det/openocrv2/weights/hgnetv2_b4_dcn_ssld_stage2.pt

torchrun --standalone --nproc-per-node=8 tools/train_openocrv2_det.py \
    --config configs/det/openocrv2/openocrv2_det.json \
    --backbone-weights output/det/openocrv2/weights/hgnetv2_b4_dcn_ssld_stage2.pt
```

Set the process count to the number of training GPUs. The backbone preparation command downloads the pretrained timm classification checkpoint. To use a local checkpoint, supply `--checkpoint PATH` to `tools/prepare_backbone.py`. To resume training, replace `--backbone-weights` with `--resume PATH/last.pt`.

The dedicated training loop supports distributed Parquet loading, EMA, and step-based checkpointing. To build the model, loss, and postprocessor through the toolkit registries, use [openocrv2_det_arch.yml](../configs/det/openocrv2/openocrv2_det_arch.yml).

### Text Recognition

Install the toolkit and [recognition training dependencies](../configs/rec/openocrv2/requirements.txt). These versions support the PARSeq image augmentation used in both configurations.

```bash
pip install -r requirements.txt -r configs/rec/openocrv2/requirements.txt
```

Set `Train.dataset.data_dir_list` and `Eval.dataset.data_dir_list` in the selected YAML to your LMDB text crop datasets. The AR and CTC configurations use the same [multilingual character dictionary](../tools/utils/mlt_dict.txt).

```bash
torchrun --nproc-per-node=8 tools/train_rec.py \
    --c configs/rec/openocrv2/openocrv2_rec_ar.yml

torchrun --nproc-per-node=8 tools/train_rec.py \
    --c configs/rec/openocrv2/openocrv2_rec_ctc.yml
```

The recognition trainer evaluates on the datasets configured under `Eval`. To evaluate a trained OpenOCR checkpoint separately, use the matching YAML and point `Global.pretrained_model` to the checkpoint.

```bash
python tools/eval_rec.py \
    --c configs/rec/openocrv2/openocrv2_rec_ar.yml \
    -o Global.pretrained_model=path/to/best.pth
```

## Evaluation

The [OpenOCRv2-Eval dataset](https://huggingface.co/datasets/Yesianrohn/OpenOCRv2-Eval) includes scores, predictions, and inference latency for the ICDAR Series Benchmark, CC-OCR, and OCRBench v2 Subset. Follow the [evaluation guide](https://huggingface.co/datasets/Yesianrohn/OpenOCRv2-Eval/blob/main/evaluation/README.md) to score your own predictions.

The [interactive leaderboard and viewer](https://huggingface.co/spaces/Yesianrohn/OpenOCRv2-Eval-Viewer) lets you compare models across 35 tasks, view predictions for the same image side by side, and load your own JSONL predictions.

## Citation

[OpenOCRv2 Technical Report: Towards the 2.0 Era of Open-Source General OCR Systems](https://arxiv.org/abs/2612.19433) · [Hugging Face Papers](https://huggingface.co/papers/2612.19433)

```bibtex
@misc{ye2026openocrv2technicalreport20,
  title={OpenOCRv2 Technical Report: Towards the 2.0 Era of Open-Source General OCR Systems},
  author={Xingsong Ye and Yongkun Du and Yuchen Su and Yanglin Huang and Zhixian Li and Cong Xu and Leyu Zhou and Conghan Yue and Zuxuan Wu and Yu-Gang Jiang and Zhineng Chen},
  year={2026},
  eprint={2612.19433},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.19433},
}
```
