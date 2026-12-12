# pest-zeroshot-clip

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-CLIP%20ViT--B%2F32-FFD21E)](https://huggingface.co/openai/clip-vit-base-patch32)
[![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-20BEFF)](https://www.kaggle.com/code/elasmobranch/kaggle-pest-zeroshot)

**English** | [한국어](README.ko.md)

Zero-shot vs. supervised benchmark for 15-class agricultural pest classification (1,591 images), evaluating **OpenAI CLIP (`ViT-B/32`)** with life-stage text prompts (`adult`, `larva`, `pupa`, `egg`) against four fine-tuned CNN/ViT baselines (`EfficientViT-B0`, `ResNet-50`, `EfficientNet-B0`, `MobileNetV3-Small`).

## Pipeline Overview

```mermaid
flowchart LR
    D["Pest Images<br/>15 classes, n = 1,591"] --> Z["CLIP ViT-B/32<br/>Image Encoder"]
    P["Life-Stage Prompts (name.py)<br/>14 insects x 4 stages + Citrus Canker = 57"] --> T["CLIP ViT-B/32<br/>Text Encoder"]
    Z --> M["Cosine Similarity<br/>57-way Argmax"]
    T --> M
    M --> R["Strip Stage Prefix<br/>15-Class Zero-Shot (56.95%)"]
    D --> S["ImageFolder 80/20 Split<br/>1,579 non-GIF, val n = 316"]
    S --> B["Fine-Tuned CNN / ViT<br/>EfficientViT-B0 (74.05%) · ResNet-50 · EfficientNet-B0 · MobileNetV3"]
```

---

## Key Results

### Zero-Shot CLIP vs. Supervised Baselines

| Model | Paradigm | Evaluation Scope | Top-1 Accuracy |
|---|---|---|---:|
| **CLIP ViT-B/32** (`openai/clip-vit-base-patch32`) | Zero-shot (57 life-stage prompts) | Full dataset (`1,591` images) | **56.95%** (`906/1,591`) |
| **MobileNetV3-Small-100** | Supervised fine-tuning (42 epochs) | Val split (`n = 316` / `1,579`)* | 62.34% *(60.76% @ min loss)* |
| **EfficientNet-B0** | Supervised fine-tuning (52 epochs) | Val split (`n = 316` / `1,579`)* | 68.35% *(66.14% @ min loss)* |
| **ResNet-50** | Supervised fine-tuning (100 epochs) | Val split (`n = 316` / `1,579`)* | 72.47% *(70.57% @ min loss)* |
| **EfficientViT-B0** | Supervised fine-tuning (70 epochs) | Val split (`n = 316` / `1,579`)* | **74.05%** *(74.05% @ min loss)* |

*\*Note: `torchvision.datasets.ImageFolder` excludes 12 `.gif` files from the 1,591-image dataset, leaving 1,579 images (80/20 split: 1,263 train / 316 val). On the same 1,579 non-GIF images, CLIP zero-shot accuracy is 57.00% (`900/1,579`).*

<p align="center">
  <img src="assets/zeroshot_vs_supervised.png" width="82%" alt="Zero-shot CLIP vs supervised fine-tuned models"/>
</p>

### Per-Class Zero-Shot Analysis (CLIP ViT-B/32)

With zero training samples, CLIP ViT-B/32 achieved **90–96% accuracy** on morphologically distinct adult pests (`Africanized Honey Bees` 95.9%, `Colorado Potato Beetles` 94.6%, `Tomato Hornworms` 94.5%, `Brown Marmorated Stink Bugs` 90.4%), while struggling on visually similar lepidopteran larvae (`Cabbage Loopers` 6.7%, `Corn Earworms` 12.7%, `Corn Borers` 30.4%).

<p align="center">
  <img src="assets/class_accuracy.png" width="88%" alt="Per-class CLIP zero-shot accuracy across 15 pest classes"/>
</p>

<details>
<summary><b>Full per-class zero-shot breakdown (15 classes, n = 1,591)</b></summary>

| Pest Class | Images | Correct | Accuracy | Mean Confidence |
|---|---:|---:|---:|---:|
| Africanized Honey Bees (Killer Bees) | 97 | 93 | 95.9% | 0.463 |
| Colorado Potato Beetles | 112 | 106 | 94.6% | 0.500 |
| Tomato Hornworms | 109 | 103 | 94.5% | 0.348 |
| Brown Marmorated Stink Bugs | 114 | 103 | 90.4% | 0.481 |
| Fruit Flies | 101 | 84 | 83.2% | 0.412 |
| Aphids | 88 | 59 | 67.0% | 0.269 |
| Spider Mites | 119 | 79 | 66.4% | 0.269 |
| Citrus Canker | 104 | 67 | 64.4% | 0.470 |
| Western Corn Rootworms | 100 | 40 | 40.0% | 0.242 |
| Thrips | 109 | 42 | 38.5% | 0.279 |
| Fall Armyworms | 113 | 42 | 37.2% | 0.223 |
| Armyworms | 96 | 32 | 33.3% | 0.217 |
| Corn Borers | 115 | 35 | 30.4% | 0.247 |
| Corn Earworms | 110 | 14 | 12.7% | 0.230 |
| Cabbage Loopers | 104 | 7 | 6.7% | 0.217 |
| **Overall** | **1,591** | **906** | **56.9%** | **0.325** |

</details>

---

## Prompt Design (`name.py`)

Because agricultural pests look drastically different across developmental stages, `name.py` expands the 14 insect species across four life stages (`adult`, `larva`, `pupa`, `egg`) using the template `"a photo of {stage} {label}"`, plus `"a photo of Citrus Canker"` for the bacterial leaf disease — producing **57 unique prompts**. During inference (`zeroshot.py`), stage prefixes are stripped to map predictions back to the 15 target classes.

---

## Quick Start

```bash
pip install -r requirements.txt

# Run CLIP zero-shot evaluation on a folder-per-class pest dataset
python zeroshot.py --data-dir /path/to/farm_insects --out-dir results
```

- **Try online (simplified version):** [Kaggle Notebook (`kaggle-pest-zeroshot`)](https://www.kaggle.com/code/elasmobranch/kaggle-pest-zeroshot)

---

## Repository Structure

```text
.
├── name.py                 # Life-stage prompt generator (57 prompts across 15 pest classes)
├── zeroshot.py             # CLIP ViT-B/32 zero-shot evaluation & JSON/CSV/summary exporter
├── requirements.txt        # Python dependencies
├── DL_models/              # Supervised fine-tuning notebooks (EfficientViT-B0, ResNet-50, EfficientNet-B0, MobileNetV3-Small)
├── results/                # Recorded zero-shot outputs (JSON, CSV, summary text)
└── assets/                 # Evaluation charts embedded in this README
```

Every directory includes its own `README.md`.
