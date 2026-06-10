# Image Captioning on VizWiz Dataset 🖼️

Deep learning image captioning models trained on the [VizWiz dataset](https://vizwiz.org/), a challenging collection of images taken by visually impaired people. Built as part of the Deep Learning subject in the Master of Data Science & Innovation program at UTS Sydney.

## Results

| Model | Architecture | Decoding | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 |
|---|---|---|---|---|---|---|
| Model 1 (Phase 2) | MobileNetV3 + LSTM | Greedy | 0.5281 | 0.3261 | 0.1983 | 0.1216 |
| Model 2 (Phase 3) | ResNet101 + Bahdanau Attention + LSTM | Greedy | 0.3031 | 0.1940 | 0.1171 | 0.0668 |
| **Model 2 (Phase 3)** | **ResNet101 + Bahdanau Attention + LSTM** | **Beam Search (k=5)** | **0.5318** | **0.3552** | **0.2325** | **0.1506** |

Beam Search lifted Model 2's BLEU-4 from 0.0668 to **0.1506**, a major improvement over the greedy baseline.

## Dataset

[VizWiz](https://vizwiz.org/) is a real-world captioning dataset where images were taken by blind or visually impaired users asking visual questions. It is significantly harder than standard benchmarks like MS COCO due to:

- Blurry, poorly framed images
- Unusual lighting and angles
- Strong occlusion and truncation

Splits: ~23,000 train pairs, ~1,100 val, ~1,100 test.

## Notebooks

| Notebook | Description |
|---|---|
| `01_Shared_Data_Preparation.ipynb` | Shared data preprocessing: vocab building, annotation loading, split creation |
| `02_MobileNetV3_LSTM_Baseline.ipynb` | Phase 2 baseline: MobileNetV3 encoder + single-layer LSTM decoder |
| `Image_Captioning_VizWiz.ipynb` | Full implementation: both Phase 2 and Phase 3 architectures, training, evaluation, comparison |

## Architecture

### Model 1: MobileNetV3 + LSTM (Baseline)
- Pretrained MobileNetV3-Large encoder (frozen)
- Single image vector fed into LSTM decoder
- Greedy decoding
- Trained for 10 epochs, Adam optimiser

### Model 2: ResNet101 + Bahdanau Attention + LSTM (Refined)
- Pretrained ResNet101 encoder, 7x7 spatial feature maps
- Bahdanau attention over 49 spatial regions at each decoding step
- Single-layer LSTM (hidden=512, embed=512, dropout=0.4)
- Beam Search decoding (beam size=5)
- Trained for 10 epochs

## Setup

```bash
git clone https://github.com/Mitesh2412/image-captioning-vizwiz.git
cd image-captioning-vizwiz

pip install -r requirements.txt
jupyter lab
```

Dataset must be downloaded from [VizWiz](https://vizwiz.org/) and preprocessed using `01_Shared_Data_Preparation.ipynb`.

## Requirements

- Python 3.11
- PyTorch + torchvision
- CUDA GPU recommended for training

## Key Findings

- Beam Search (k=5) significantly outperforms Greedy decoding on Model 2
- ResNet101 spatial features + Attention > single MobileNetV3 vector for BLEU-4
- VizWiz's challenging image quality explains the lower absolute BLEU scores compared to MS COCO benchmarks
- Best BLEU-4 of 0.1506 represents a 24% improvement over the MobileNetV3 baseline

---

*Built with PyTorch, torchvision, NLTK*
