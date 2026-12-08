# 🍳 SmartRecipe CNN Evaluator

> **Part of the SmartRecipe Ecosystem** — Senior Graduation Project (*Comparative Analysis of CNN Architectures and LLM-Based Intelligent Recipe Assistant*, Project ID: `27111402`) at Erciyes University, Department of Computer Engineering.

[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Google Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=flat&logo=googlecolab&logoColor=white)](https://colab.research.google.com/)
[![Dataset](https://img.shields.io/badge/Dataset-Food--101-4CAF50?style=flat)](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/)

---

## 🔗 SmartRecipe Ecosystem

SmartRecipe is structured into three modular repositories separating computer vision evaluation, backend persistence/LLM orchestration, and the client interface:

| Module | Repository | Tech Stack | Role |
| :--- | :--- | :--- | :--- |
| **Frontend UI** | [`SmartRecipe-Dashboard`](https://github.com/gbusray/SmartRecipe-Dashboard) | Angular, TypeScript, Tailwind CSS | Interactive dashboard, profile & dietary restrictions, CNN Engine view, EN/TR i18n |
| **Backend API** | [`SmartRecipe-Backend`](https://github.com/gbusray/SmartRecipe-Backend) | Python, FastAPI, PostgreSQL | RESTful API, PostgreSQL profile & restriction persistence, LLM recipe orchestration |
| **CNN Vision Engine (Current)** | [`SmartRecipe-CNN-Evaluator`](https://github.com/gbusray/SmartRecipe-CNN-Evaluator) | PyTorch, Torchvision, Matplotlib | Food-101 benchmarking (`ResNet-50`, `EfficientNet-B1`, `MobileNetV3-Large`, `DenseNet-121`, `VGG-16`) |

---

## 📌 Overview

`SmartRecipe-CNN-Evaluator` is a comparative Deep Learning framework designed to benchmark five distinct Convolutional Neural Network (CNN) architectures for fine-grained food image classification across **101 food categories**.

Developed as the computer vision core of the SmartRecipe Graduation Project, this repository evaluates the trade-off between **Top-1 Classification Accuracy** and **Computational Efficiency** (model footprint & inference throughput) to power allergen-aware recipe generation.

---

## 🚀 Evaluated Architectures

1. **ResNet-50** — Residual learning with skip connections (`src/models/resnet.py`)
2. **EfficientNet-B1** — Compound-scaled architecture balancing depth, width, and resolution (`src/models/efficientnet.py`)
3. **MobileNetV3-Large** — Lightweight depthwise separable convolutions for mobile/edge inference (`src/models/mobilenet.py`)
4. **DenseNet-121** — Dense feature concatenation and multi-layer feature reuse (`src/models/densenet.py`)
5. **VGG-16** — Classical deep convolutional baseline (`src/models/vgg.py`)

---

## 📊 Experimental Results (10-Epoch Frozen Backbone)

All models were trained and validated on the **Food-101** validation split (25,250 images) using an NVIDIA T4 GPU:

| Architecture | Top-1 Accuracy | Macro F1 | Val Loss | Model Size | Inference Speed | Paradigm / Focus |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **ResNet-50** | **67.12%** | **0.6667** | **1.2570** | ~97.8 MB | 5.00 it/s | Accuracy Leader |
| **EfficientNet-B1** | 66.02% | 0.6536 | 1.3186 | 30.1 MB | 5.71 it/s | Optimal Efficiency |
| **MobileNetV3-Large** | 61.81% | 0.6126 | 1.4563 | **21.1 MB** | **5.92 it/s** | Edge / Mobile AI |
| **DenseNet-121** | 60.25% | 0.5972 | 1.5228 | ~30.8 MB | 5.38 it/s | Feature Reuse |
| **VGG-16** | 48.70% | 0.4803 | 2.1043 | 528.0 MB | 4.86 it/s | Classic CNN Baseline |

> **Key Takeaway:** While **ResNet-50** achieves the highest frozen-backbone Top-1 accuracy (`67.12%`), **EfficientNet-B1** offers the strongest efficiency-to-accuracy ratio (`66.02%` Top-1 accuracy with a ~69% smaller model footprint than ResNet-50) and is selected for full fine-tuning (`02_EfficientNet_FineTuning.ipynb`).

---

## 📂 Project Structure

```text
SmartRecipe-CNN-Evaluator/
├── src/
│   ├── models/                    # CNN architecture definitions & loaders
│   │   ├── __init__.py
│   │   ├── densenet.py
│   │   ├── efficientnet.py
│   │   ├── mobilenet.py
│   │   ├── resnet.py
│   │   └── vgg.py
│   ├── data_preprocessing.py      # Food-101 dataset ingestion & augmentation pipeline
│   ├── train.py                   # Single-architecture training script
│   ├── train_all.py               # Automated 5-model batch training pipeline
│   └── evaluate.py                # CLI evaluation and metric generation script
├── notebooks/
│   └── visual_test.ipynb          # Visual prediction inspection notebook
├── 02_EfficientNet_FineTuning.ipynb # Progressive fine-tuning workflow for EfficientNet-B1
├── SmartRecipe_Evaluation.ipynb   # Colab benchmark charts & comparative analysis
├── .gitignore                     # Excludes heavy dataset archives and .pth weights
├── requirements.txt               # Python environment dependencies
└── README.md
```

> **Note on Storage:** To keep the Git repository lightweight, all `.pth` model checkpoints and the `food-101.tar.gz` dataset archive are hosted externally on Google Drive and excluded via `.gitignore`.

---

## ⚙️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/gbusray/SmartRecipe-CNN-Evaluator.git
   cd SmartRecipe-CNN-Evaluator
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate      # macOS / Linux
   # .venv\Scripts\activate       # Windows
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 💻 Usage & CLI Execution

### Training
Run batch training across all five architectures or train a single model:
```bash
# Train all 5 benchmark models
python src/train_all.py

# Train a single architecture
python src/train.py --model EfficientNetB1 --epochs 10 --batch_size 64
```

### Evaluation
Evaluate a trained checkpoint on the Food-101 validation set:
```bash
python src/evaluate.py \
    --model ResNet50 \
    --weights "path/to/weights/resnet50_food101.pth" \
    --batch_size 64
```

**Supported `--model` arguments:**
- `ResNet50`
- `EfficientNetB1`
- `MobileNetV3`
- `DenseNet121`
- `VGG16`

---

## 📚 Additional Resources

- [Food-101 Dataset (ETH Zurich)](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/)
- [PyTorch Vision Models Documentation](https://pytorch.org/vision/stable/models.html)
