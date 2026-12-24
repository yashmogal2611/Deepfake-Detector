<div align="center">

<img src="./assets/logo.svg" width="145" alt="Deepfake Detector logo">

# Deepfake Detector Model v1

**A three-model ensemble for explainable image and video deepfake detection**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Gradio](https://img.shields.io/badge/Gradio-UI-FF7C00?style=for-the-badge&logo=gradio&logoColor=white)](https://www.gradio.app/)
[![License](https://img.shields.io/badge/License-Apache_2.0-4C8BF5?style=for-the-badge)](./LICENSE)

[Overview](#overview) · [Visuals](#visual-results) · [Architecture](#architecture) · [Quick Start](#quick-start) · [Training](#training)

</div>

---

## Overview

Deepfake Detector Model v1 combines three complementary vision architectures:

| Model | Type | Ensemble Weight |
|:--|:--|--:|
| EfficientNet-B3 | CNN | 35% |
| FasterViT-2-224 | Vision Transformer | 50% |
| EfficientFormer-V2-S1 | Hybrid CNN/Transformer | 15% |

The system preprocesses an image, runs all three models, fuses their binary
logits, converts the result to a real-class probability with sigmoid, and
returns a real/fake verdict. It also generates Grad-CAM maps for explainability.

> [!IMPORTANT]
> This project is experimental and intended for research and forensic analysis.
> Predictions should not be treated as a guarantee of authenticity.

---

## Visual Results

The bundled test image and generated Grad-CAM visualization show the current
inference output.

<div align="center">

| Input | Ensemble Grad-CAM |
|:--:|:--:|
| <img src="./test.jpg" width="300" alt="Bundled test image"> | <img src="./assets/gradcam-output.jpg" width="300" alt="Generated Grad-CAM output"> |

</div>

The Gradio interface displays the ensemble verdict, confidence, and separate
Grad-CAM images for all three models.

---

## Architecture

```text
Image / Video Frame
        |
        v
Resize -> Center Crop -> ImageNet Normalize
        |
        +----------------------+----------------------+
        |                      |                      |
        v                      v                      v
EfficientNet-B3       FasterViT-2-224      EfficientFormer-V2-S1
        |                      |                      |
        +----------------------+----------------------+
                               |
                               v
                    Weighted Logit Fusion
                               |
                               v
                    Sigmoid Probability
                               |
                               v
                    Real / Fake Verdict

Each model also produces a Grad-CAM activation map.
```

### Inference flow

1. Convert input to RGB.
2. Resize to `256 × 256`.
3. Center-crop to `224 × 224`.
4. Normalize using ImageNet mean and standard deviation.
5. Run the three models in evaluation mode.
6. Fuse logits with weights `0.35`, `0.50`, and `0.15`.
7. Apply sigmoid to obtain the real-class probability.
8. Return the label, confidence, per-model probabilities, and Grad-CAM maps.

### Video flow

The video interface samples frames and extracts faces using MTCNN. If MTCNN
cannot be initialized, it falls back to OpenCV's Haar cascade. The largest
detected face from each sampled frame is passed through the image ensemble.
Frame predictions are then aggregated into a video-level verdict.

---

## Features

- Image classification with real/fake probability
- Per-model probabilities
- Per-model and ensemble Grad-CAM visualization
- Video face extraction and frame-level aggregation
- Gradio interface for image and video uploads
- Bundled inference checkpoints
- Offline backbone construction without pretrained download
- ImageFolder-based training pipeline
- Portable checkpoint paths relative to the project directory

---

## Quick Start

### 1. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For GPU acceleration, install a CUDA-compatible PyTorch and torchvision build
for your system before installing the remaining requirements.

### 3. Launch the web application

```bash
python app.py
```

Open `http://127.0.0.1:7860`.

### 4. Run the examples

**Image inference**

```bash
python test_inference.py
```

Reads `test.jpg`, prints the result, and writes `output.jpg`.

**Video inference**

```bash
python test_vid.py
```

Creates a short test video and runs the video pipeline.

---

## Programmatic Inference

```python
from PIL import Image
from inference.pipeline import EnsembleInferencePipeline

pipeline = EnsembleInferencePipeline()
image = Image.open("test.jpg")

result = pipeline.predict(image)

print(result["label"])
print(result["probability"])
print(result["per_model_probabilities"])
```

The returned dictionary contains:

- `prediction`: `0` or `1`
- `label`: `"fake"` or `"real"`
- `probability`: fused real-class probability
- `per_model_probabilities`: probability from each model
- `gradcam_visualization`: ensemble overlay as a NumPy array
- `combined_heatmap`: ensemble heatmap
- `per_model_heatmaps`: individual model heatmaps

---

## Training

The training pipeline expects an ImageFolder-style dataset:

```text
dataset/
├── train/
│   ├── real/
│   └── fake/
├── val/
│   ├── real/
│   └── fake/
└── test/
    ├── real/
    └── fake/
```

Train all supported models:

```bash
python train_run.py --dataset /path/to/dataset
```

Train selected models:

```bash
python train_run.py \
  --dataset /path/to/dataset \
  --models efficientnet_b3 faster_vit_2_224
```

Training checkpoints are written to `checkpoints/`.

---

## Project Structure

```text
.
├── app.py                         Gradio application
├── train_run.py                   Training CLI
├── requirements.txt               Runtime dependencies
├── checkpoints/                   Bundled inference checkpoints
├── ensemble/
│   └── fusion.py                  Weighted logit fusion
├── explainability/
│   └── gradcam.py                 Grad-CAM implementation
├── inference/
│   └── pipeline.py                Ensemble inference orchestration
├── models/
│   ├── efficientnet_model.py
│   ├── fastervit_model.py
│   └── efficientformer_model.py
├── preprocessing/
│   ├── transforms.py              ImageNet preprocessing
│   └── face_extraction.py         MTCNN/Haar face extraction
├── training/
│   ├── dataset.py                 Dataset and loader construction
│   ├── pipeline.py                Training orchestration
│   └── trainer.py                 Training/evaluation loops
├── test_inference.py              Image example
└── test_vid.py                    Video example
```

---

## Model Checkpoints

The repository includes three `.pth` checkpoint files under `checkpoints/`.
Inference constructs the model backbones without pretrained downloads and loads
the bundled checkpoint weights. The checkpoint files are stored using Git LFS.

---

## Limitations

- Predictions are experimental and may fail on unseen manipulation methods.
- Video confidence is an aggregate of sampled frame predictions.
- Face extraction quality affects video results.
- Training requires a user-provided dataset.
- Accuracy depends on the data and checkpoints used for training.

---

## License

Licensed under the [Apache License 2.0](./LICENSE).
