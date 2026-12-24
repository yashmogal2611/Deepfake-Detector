# Deepfake Detector Model v1

A deepfake detection system that combines three vision models for image and video
classification:

- EfficientNet-B3
- FasterViT-2-224
- EfficientFormer-V2-S1

The project includes a Gradio web interface, ensemble inference, Grad-CAM
visualizations, video face extraction, and a training pipeline.

## Features

- Image classification with a real/fake probability
- Per-model probabilities and Grad-CAM heatmaps
- Video analysis using sampled face crops
- Gradio interface for image and video uploads
- Training pipeline for all three models
- Bundled model checkpoints for offline inference

## Requirements

- Python 3.10 or newer
- Windows, Linux, or macOS
- A compatible PyTorch installation

For GPU acceleration, install the CUDA-enabled PyTorch build that matches your
system before installing the remaining requirements.

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux or macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the Web Application

```bash
python app.py
```

Open `http://127.0.0.1:7860` in a browser.

## Run Image Inference

```bash
python test_inference.py
```

This reads `test.jpg` and saves the Grad-CAM result to `output.jpg`.

## Run Video Inference

```bash
python test_vid.py
```

The script creates a short test video and runs the video pipeline.

## Training

Provide a dataset containing ImageFolder-style class folders:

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

Run the training command:

```bash
python train_run.py --dataset /path/to/dataset
```

To train selected models:

```bash
python train_run.py --dataset /path/to/dataset --models efficientnet_b3 faster_vit_2_224
```

Checkpoints are written to the `checkpoints/` directory.

## Project Structure

```text
app.py                     Gradio web interface
train_run.py               Training command-line entry point
checkpoints/               Bundled inference checkpoints
ensemble/                  Ensemble fusion logic
explainability/            Grad-CAM implementation
inference/                 Inference orchestration
models/                    Model wrappers
preprocessing/             Image transforms and face extraction
training/                  Dataset and training pipeline
test_inference.py          Image inference example
test_vid.py                Video inference example
```

## Model Checkpoints

The application uses the checkpoints in `checkpoints/` and does not require
pretrained backbone downloads during inference.

## Disclaimer

This project is experimental and intended for research and forensic analysis.
No deepfake detector is guaranteed to be accurate against every new generation
or manipulation technique.

## License

Licensed under the Apache License 2.0. See [LICENSE](LICENSE).
