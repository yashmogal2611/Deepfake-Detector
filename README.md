<div align="center">

<img src="./assets/logo.svg" width="150" alt="Deepfake Detector logo"/>

# Deepfake Detector Model v1

### A multimodal ensemble for realistic, explainable deepfake detection

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Gradio](https://img.shields.io/badge/Gradio-UI-FF7C00?style=for-the-badge&logo=gradio&logoColor=white)](https://www.gradio.app/)
[![License](https://img.shields.io/badge/License-Apache_2.0-4C8BF5?style=for-the-badge)](./LICENSE)

**Image classification · Video analysis · Grad-CAM explainability · Three-model ensemble**

</div>

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#visual-results">Visual Results</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#features">Features</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#training">Training</a>
</p>

---

## Overview

**Deepfake Detector Model v1** combines convolutional and transformer-based
vision architectures to classify image and video content as **real** or
**fake**. The ensemble is designed to balance complementary strengths:

| Model | Architecture | Ensemble Weight |
|---|---|---:|
| EfficientNet-B3 | Convolutional neural network | 35% |
| FasterViT-2-224 | Vision transformer | 50% |
| EfficientFormer-V2-S1 | Hybrid CNN/transformer | 15% |

The pipeline performs ImageNet-style preprocessing, computes one binary logit
per model, applies the weighted ensemble, and converts the fused logit to a
real-class probability with sigmoid. It also generates per-model Grad-CAM
maps for explainability.

> [!IMPORTANT]
> This project is an experimental research system. Its predictions are not a
> guarantee of authenticity and should not be treated as a sole forensic verdict.

---

## Visual Results

The bundled test image and Grad-CAM output demonstrate the current inference
path. The Grad-CAM overlay is generated from the ensemble's model activations.

<div align="center">

| Input Image | Ensemble Grad-CAM |
|:---:|:---:|
| <img src="./test.jpg" width="320" alt="Bundled test image"/> | <img src="./assets/gradcam-output.jpg" width="320" alt="Generated ensemble Grad-CAM output"/> |

</div>

The web application presents three separate heatmaps for EfficientNet,
FasterViT, and EfficientFormer, alongside the ensemble verdict and confidence.

---

## Architecture

```mermaid
flowchart LR
    A[Image or Video Frame] --> B[Resize / Center Crop]
    B --> C[ImageNet Normalize]
    C --> D1[EfficientNet-B3]
    C --> D2[FasterViT-2-224]
    C --> D3[EfficientFormer-V2-S1]
    D1 --> E[Weighted Logit Fusion]
    D2 --> E
    D3 --> E
    E --> F[Sigmoid Probability]
    F --> G[Real / Fake Verdict]
    C --> H[Grad-CAM]
    D1 --> H
    D2 --> H
    D3 --> H
```

### Inference flow

1. Convert the input to RGB.
2. Resize to `256 × 256`, center-crop to `224 × 224`, and normalize with
   ImageNet statistics.
3. Run all three models in evaluation mode.
4. Fuse logits using weights `0.35`, `0.50`, and `0.15`.
5. Apply sigmoid to the fused logit.
6. Return a real/fake label, confidence, per-model probabilities, and Grad-CAM
   maps.

### Video flow

The video interface uses `facenet-pytorch` MTCNN for face detection and falls
back to OpenCV's Haar cascade if MTCNN is unavailable. It samples frames,
extracts the largest detected face, runs the image ensemble on each crop, then
aggregates frame probabilities and classifications into a video verdict.

---

## Features

- **Image inference** — one image, one ensemble verdict
- **Video inference** — sampled face crops with frame-level aggregation
- **Explainability** — per-model Grad-CAM maps and an ensemble overlay
- **Gradio interface** — image and video tabs with confidence reporting
- **Offline inference** — bundled checkpoints are used without pretrained
  backbone downloads
- **Training pipeline** — ImageFolder dataset support for all three models
- **Portable paths** — checkpoints resolve relative to the project directory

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

For GPU acceleration, install the CUDA-compatible PyTorch and torchvision
build for your system before installing the remaining requirements.

### 3. Launch the web application

```bash
python app.py
```

Open `http://127.0.0.1:7860`.

### 4. Try the examples

**Image**

```bash
python test_inference.py
```

This reads `test.jpg`, prints the ensemble result, and writes `output.jpg`.

**Video**

```bash
python test_vid.py
```

This creates a short test video and runs the video pipeline.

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

- `prediction` — `0` or `1`
- `label` — `"fake"` or `"real"`
- `probability` — fused real-class probability
- `per_model_probabilities` — one probability per model
- `gradcam_visualization` — ensemble overlay as a NumPy array
- `combined_heatmap` — ensemble heatmap
- `per_model_heatmaps` — individual model heatmaps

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
├── app.py                       Gradio web application
├── train_run.py                 Training CLI
├── requirements.txt             Runtime dependencies
├── checkpoints/                 Bundled inference checkpoints
├── ensemble/
│   └── fusion.py                Logit fusion utilities
├── explainability/
│   └── gradcam.py               Grad-CAM implementation
├── inference/
│   └── pipeline.py              Ensemble inference orchestration
├── models/
│   ├── efficientnet_model.py
│   ├── fastervit_model.py
│   └── efficientformer_model.py
├── preprocessing/
│   ├── transforms.py            ImageNet preprocessing
│   └── face_extraction.py       MTCNN/Haar video face extraction
├── training/
│   ├── dataset.py               Dataset and loader construction
│   ├── pipeline.py              Full training orchestration
│   └── trainer.py               Training/evaluation loops
├── test_inference.py            Image example
└── test_vid.py                  Video example
```

---

## Model Checkpoints

The repository includes three checkpoint files under `checkpoints/`. Inference
constructs backbones without pretrained downloads and loads the bundled
checkpoint weights. This keeps the application usable without network-backed
backbone initialization.

The checkpoint files are stored with Git LFS.

---

## Limitations

- The model is experimental and may fail on unseen manipulation methods.
- Video confidence is an aggregate of sampled frame predictions, not a
  forensic guarantee.
- Face extraction quality affects video results.
- Training requires a user-provided dataset.
- Accuracy depends on the dataset and checkpoint quality used for training.

---

## License

Licensed under the [Apache License 2.0](./LICENSE).
#   D e e p f a k e - D e t e c t o r  
 