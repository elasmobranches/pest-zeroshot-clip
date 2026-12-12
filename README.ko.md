# pest-zeroshot-clip

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-CLIP%20ViT--B%2F32-FFD21E)](https://huggingface.co/openai/clip-vit-base-patch32)
[![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-20BEFF)](https://www.kaggle.com/code/elasmobranch/kaggle-pest-zeroshot)

[English](README.md) | **한국어**

15종 농작물 해충 데이터셋(1,591장)을 대상으로 **OpenAI CLIP(`ViT-B/32`) 생명주기 프롬프트 기반 제로샷 분류**와 **4종 지도학습 모델(`EfficientViT-B0`, `ResNet-50`, `EfficientNet-B0`, `MobileNetV3-Small`)**의 성능을 비교·분석한 프로젝트입니다.

## 파이프라인 개요

```mermaid
flowchart LR
    D["해충 이미지<br/>15종, n = 1,591"] --> Z["CLIP ViT-B/32<br/>이미지 인코더"]
    P["생명주기 프롬프트 (name.py)<br/>14곤충 x 4단계 + 감귤궤양병 = 57개"] --> T["CLIP ViT-B/32<br/>텍스트 인코더"]
    Z --> M["코사인 유사도<br/>57-way Argmax"]
    T --> M
    M --> R["단계 접두어 제거<br/>15클래스 제로샷 (56.95%)"]
    D --> S["ImageFolder 80/20 분할<br/>비-GIF 1,579장, val n = 316"]
    S --> B["지도학습 파인튜닝<br/>EfficientViT-B0 (74.05%) · ResNet-50 · EfficientNet-B0 · MobileNetV3"]
```

---

## 핵심 결과

### 제로샷 CLIP vs 지도학습 베이스라인

| 모델 | 학습 방식 | 평가 기준 | Top-1 정확도 |
|---|---|---|---:|
| **CLIP ViT-B/32** (`openai/clip-vit-base-patch32`) | 제로샷 (57개 생명주기 프롬프트) | 전체 데이터셋 (`1,591`장) | **56.95%** (`906/1,591`) |
| **MobileNetV3-Small-100** | 지도학습 파인튜닝 (42 에폭) | 검증 분할 (`n = 316` / `1,579`)* | 62.34% *(최소 손실 시 60.76%)* |
| **EfficientNet-B0** | 지도학습 파인튜닝 (52 에폭) | 검증 분할 (`n = 316` / `1,579`)* | 68.35% *(최소 손실 시 66.14%)* |
| **ResNet-50** | 지도학습 파인튜닝 (100 에폭) | 검증 분할 (`n = 316` / `1,579`)* | 72.47% *(최소 손실 시 70.57%)* |
| **EfficientViT-B0** | 지도학습 파인튜닝 (70 에폭) | 검증 분할 (`n = 316` / `1,579`)* | **74.05%** *(최소 손실 시 74.05%)* |

*\*참고: 지도학습 노트북의 `torchvision.datasets.ImageFolder`는 1,591장 중 `.gif` 12장을 제외하여 1,579장(80/20 분할: 학습 1,263장 / 검증 316장)으로 평가되었습니다. 동일한 비-GIF 1,579장 기준 CLIP 제로샷 정확도는 57.00%(`900/1,579`)입니다.*

<p align="center">
  <img src="assets/zeroshot_vs_supervised.png" width="82%" alt="제로샷 CLIP vs 지도학습 모델 비교"/>
</p>

### 클래스별 제로샷 성능 분석 (CLIP ViT-B/32)

별도 학습 없이도 외형 특징이 뚜렷한 해충(`Africanized Honey Bees` 95.9%, `Colorado Potato Beetles` 94.6%, `Tomato Hornworms` 94.5%, `Brown Marmorated Stink Bugs` 90.4%)에서는 **90–96% 정확도**를 달성한 반면, 형태가 유사한 나비목 유충(`Cabbage Loopers` 6.7%, `Corn Earworms` 12.7%, `Corn Borers` 30.4%)에서는 제로샷 분류의 한계가 뚜렷하게 나타났습니다.

<p align="center">
  <img src="assets/class_accuracy.png" width="88%" alt="15종 해충 클래스별 CLIP 제로샷 정확도"/>
</p>

<details>
<summary><b>15종 클래스별 제로샷 상세 결과 (n = 1,591)</b></summary>

| 해충 클래스 | 이미지 수 | 정확 개수 | 정확도 | 평균 신뢰도 |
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
| **전체** | **1,591** | **906** | **56.9%** | **0.325** |

</details>

---

## 프롬프트 설계 (`name.py`)

해충은 성장 단계에 따라 외형이 크게 달라지므로, 14종 곤충 클래스에 4개 생명주기 단계(`adult`, `larva`, `pupa`, `egg`)를 조합한 `"a photo of {stage} {label}"`과 세균병 `"a photo of Citrus Canker"`를 합쳐 **총 57개 프롬프트**를 생성합니다. 추론(`zeroshot.py`) 시 예측된 프롬프트에서 단계 접두어를 제거해 15개 클래스로 매핑합니다.

---

## 실행 방법

```bash
pip install -r requirements.txt

# 클래스별 하위 폴더로 구성된 해충 이미지 디렉터리 대상 제로샷 평가 실행
python zeroshot.py --data-dir /path/to/farm_insects --out-dir results
```

- **웹에서 간단히 체험하기 (단순화 버전):** [Kaggle Notebook (`kaggle-pest-zeroshot`)](https://www.kaggle.com/code/elasmobranch/kaggle-pest-zeroshot)

---

## 저장소 구조

```text
.
├── name.py                 # 생명주기 프롬프트 생성기 (15종 해충, 57개 프롬프트)
├── zeroshot.py             # CLIP ViT-B/32 제로샷 평가 및 JSON/CSV/요약 저장
├── requirements.txt        # Python 의존성
├── DL_models/              # 지도학습 파인튜닝 노트북 (EfficientViT-B0, ResNet-50, EfficientNet-B0, MobileNetV3-Small)
├── results/                # 기록된 제로샷 평가 결과 (JSON, CSV, 텍스트 요약)
└── assets/                 # README 임베딩용 평가 차트
```

각 하위 폴더(`DL_models/`, `results/`, `assets/`)에도 역할과 파일 구성을 정리한 `README.md`가 포함되어 있습니다.
