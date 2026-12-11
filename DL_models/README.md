# `DL_models/`

Supervised fine-tuning Jupyter notebooks (`timm`, `ImageFolder` over 1,579 non-GIF images with an 80/20 split: 1,263 train / 316 val) used as baselines against CLIP zero-shot classification on the 15-class agricultural pest dataset.

| Notebook | Backbone | Epochs | Best Val Acc | Val Acc @ Min Val Loss |
|---|---|---:|---:|---:|
| `classification_efficientvit_b0.ipynb` | EfficientViT-B0 | 70 | **74.05%** | 74.05% (`loss 0.7624`) |
| `classification_resnet50.ipynb` | ResNet-50 | 100 | 72.47% | 70.57% (`loss 0.8718`) |
| `classification_efficientnet_b0.ipynb` | EfficientNet-B0 | 52 | 68.35% | 66.14% (`loss 1.1936`) |
| `classification_mobilenetv3_small_100.ipynb` | MobileNetV3-Small-100 | 42 | 62.34% | 60.76% (`loss 1.4156`) |
