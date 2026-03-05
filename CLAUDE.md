# CLAUDE.md — AROMMA 프로젝트 지침서

## 프로젝트 개요

AROMMA(Aggregated Representations of Olfaction via Molecule and Mixture Alignment)는 ICASSP 2026 논문의 PyTorch 구현체로, 분자의 화학 구조(SMILES)로부터 냄새(odor)를 예측하는 multi-label classification 모델이다. 핵심 기여는 **단일 분자와 2분자 혼합물의 냄새를 하나의 통합 임베딩 공간에서 동시에 예측**하는 것이다.

## 환경 설정

```bash
conda env create -f environment.yml
conda activate aromma_env
```

- Python 3.9, PyTorch 2.3.0, CUDA 11.7
- 핵심 라이브러리: torch-geometric 2.4.0, transformers 4.30.1, peft 0.7.0, rdkit 2023.3.1, descriptastorus
- 사전학습 체크포인트 다운로드 필요 (아래 "사전학습 모델" 섹션 참고)

## 디렉토리 구조

```
aromma/
├── train.py                    # 메인 학습 스크립트 (3단계 모두 이 파일로 실행)
├── pseudo_labeling.ipynb       # Pseudo-label 생성 노트북 (2단계)
├── threshold.txt               # 152개 라벨별 pseudo-labeling 임계값 (노트북 출력물)
├── environment.yml             # Conda 환경 정의
├── src/
│   ├── model/
│   │   ├── __init__.py         # POM, SPMM, EndToEndModel export
│   │   ├── framework.py        # EndToEndModel (SelfAttn → CrossAttn → Classifier)
│   │   ├── spmm/
│   │   │   ├── model.py        # SPMM 임베더 (BERT + LoRA)
│   │   │   └── xbert.py        # 커스텀 BERT (Salesforce 기반, fusion layer 지원)
│   │   └── pom/
│   │       ├── model.py        # POM 교사 모델 (GNN → GLM)
│   │       └── utils/
│   │           ├── model.py    # GraphNets, EdgeFiLM, NodeAttn, GlobalPNA, GLM
│   │           ├── graph_utils.py  # SMILES → PyG Data 변환 (원자/결합 특성 추출)
│   │           └── data.py     # GraphDataset 정의
│   ├── early_stop.py           # EarlyStopping (patience 기반)
│   └── tools.py                # AUROC/AP 평가 함수, 시간 포맷
├── models/                     # 사전학습 체크포인트 (다운로드 필요)
│   ├── pom/
│   │   ├── gnn_embedder.pt     # POM GNN 가중치
│   │   └── nn_predictor.pt     # POM 선형 예측기 가중치
│   └── spmm/
│       ├── checkpoint_SPMM.ckpt    # SPMM 사전학습 가중치
│       ├── config_bert.json        # BERT 설정
│       └── vocab_bpe_300.txt       # BPE 토크나이저 사전
├── data/
│   ├── gslf_138.txt            # GS-LF 라벨 이름 138개
│   ├── bp_74.txt               # BP 라벨 이름 74개 (73줄이지만 header 없이 74개)
│   ├── labels_152.txt          # 통합 라벨 이름 152개
│   ├── 1_make_gslf/            # GS-LF 데이터셋 구축 과정 (노트북 4개)
│   ├── gslf/                   # GS-LF 단일 분자 데이터 (5-fold)
│   ├── bp/                     # BP 혼합물 원본 데이터 (5-fold)
│   ├── mixture/                # 통합 데이터: gslf + bp (5-fold, 152 라벨)
│   ├── mixture_p78/            # Pseudo-label 추가: 78개 누락 라벨만 (5-fold)
│   └── mixture_p152/           # Pseudo-label 추가: 152개 전체 라벨 (5-fold)
└── results/                    # 학습 결과 저장 (자동 생성)
```

## 사전학습 모델 다운로드

학습 전 반드시 아래 체크포인트를 다운로드하여 `models/` 디렉토리에 배치해야 한다.

**POM (교사 모델)**:
- `models/pom/gnn_embedder.pt` ← https://github.com/chemcognition-lab/pom-mix/blob/main/scripts/pom/gs-lf_models/pretrained_pom_glm/gnn_embedder.pt
- `models/pom/nn_predictor.pt` ← https://github.com/chemcognition-lab/pom-mix/blob/main/scripts/pom/gs-lf_models/pretrained_pom_glm/nn_predictor.pt

**SPMM (분자 임베더 backbone)**:
- `models/spmm/vocab_bpe_300.txt` ← https://github.com/jinhojsk515/SPMM/blob/main/vocab_bpe_300.txt
- `models/spmm/config_bert.json` ← https://github.com/jinhojsk515/SPMM/blob/main/config_bert.json
- `models/spmm/checkpoint_SPMM.ckpt` ← https://drive.google.com/file/d/1jNVII-ktlV17p6bCdzw0TiPsb6lGNgWY

## 데이터셋 상세

### 데이터 형식

모든 CSV 파일은 동일한 구조: 첫 번째 열 `smiles`(SMILES 문자열) + 이후 열들은 냄새 라벨(0/1 binary).

- **단일 분자**: `CC=O`, `CC(C)=O` 등 일반 SMILES
- **혼합물(2분자)**: 세미콜론 `;`으로 구분 → `BrC=Cc1ccccc1;C=CC(C)(O)CCC=C(C)C`
- 코드에서 `";" in smiles`로 단일 분자 vs 혼합물을 구분함

### 데이터셋 종류별 라벨 수

| 데이터셋 | 라벨 수 | 설명 |
|---------|--------|------|
| `gslf/` | 138개 | GoodScents + Leffingwell 단일 분자 |
| `bp/` | 74개 | Blend-Pair 혼합물 |
| `mixture/` | 152개 | gslf ∪ bp 통합 (혼합물의 누락 78개 라벨은 0) |
| `mixture_p78/` | 152개 | 혼합물의 누락 78개 라벨에 pseudo-label 추가 |
| `mixture_p152/` | 152개 | 혼합물의 152개 전체 라벨을 pseudo-label로 보강 |

### 데이터 규모 (fold1 기준, header 제외)

| 분할 | mixture 행 수 | 내용 |
|------|-------------|------|
| train | ~41,447 | 단일 분자 ~3,000 + 혼합물 ~38,000 |
| valid | ~10,688 | |
| test | ~11,648 | |

### 라벨 관계

- `labels_152.txt` = `gslf_138.txt` ∪ `bp_74.txt` (알파벳 순 정렬, 중복 라벨 통합)
- `gslf_138.txt`에만 있는 라벨 78개 → 혼합물 데이터에서 누락된 라벨
- 코드에서 `gslf_indices`, `bp_indices`로 152차원 중 해당 라벨 위치를 매핑함

### 데이터 구축 과정 (`data/1_make_gslf/`)

1. `1_goodcents_dataset_curation.ipynb` → GoodScents 크롤링/정제
2. `2_leffingwell_dataset_curation.ipynb` → Leffingwell 크롤링/정제
3. `3_merge_datasets.ipynb` → 두 데이터 합치기
4. `4_dataset_cleaner.ipynb` → 최종 정제 (→ `curated_GS_LF_merged_4983.csv`)
5. `2_make_data.ipynb` → fold 분할 및 mixture 데이터 생성

## 모델 아키텍처

### 전체 파이프라인

```
SMILES 입력
    ↓
[SPMM 임베더] — BERT 기반, LoRA로 파인튜닝 (768차원 출력)
    ↓
혼합물이면 2개 분자 임베딩, 단일이면 1개 + zero-padding
    ↓
[Self-Attention] — 분자 간 상호작용 모델링 (768 → 196차원)
    ↓
[Cross-Attention] — learnable query 1개로 집계 (196 → 384차원)
    ↓
[Linear Classifier] — 384 → 152 (냄새 라벨 예측)
```

### SPMM 임베더 (`src/model/spmm/model.py`)

- SPMM(Structure-Property Multi-Modal) 사전학습 BERT 모델을 backbone으로 사용
- `fusion_layer` 이후의 레이어는 `nn.Identity()`로 교체하여 제거
- **LoRA** 적용 (r=4, lora_alpha=8, target: query/key/value)
- SMILES → RDKit 정규화(canonical, non-isomeric) → BPE 토큰화 → BERT [CLS] 토큰 출력 (768차원)
- 사전학습 가중치는 동결, LoRA 파라미터만 학습

### EndToEndModel (`src/model/framework.py`)

- `";"` 기준으로 SMILES를 분리하여 각 분자를 개별 임베딩
- 단일 분자는 zero-padding + mask로 혼합물과 동일 구조 처리
- SelfAttention: `nn.MultiheadAttention` (4-head, dropout=0.4)
- CrossAttentionAggregator: learnable query 1개로 가변 길이 → 고정 길이 집계
- MLPClassifier: 단일 Linear layer

### POM 교사 모델 (`src/model/pom/model.py`)

- Knowledge Distillation 전용, 학습 중 완전 동결(frozen)
- GNN 기반: SMILES → molecular graph → 4-layer MetaLayer (EdgeFiLM + GAT + PNA) → 196차원 글로벌 임베딩
- GLM: 196 → 138 (GS-LF 라벨 예측)
- 원자 특성 85차원, 결합 특성 14차원 (`graph_utils.py`)

## 학습 재현 절차

### 1단계: 기본 AROMMA 학습

```bash
python train.py --phase aromma
```

- `data/mixture/` 사용 (단일 분자 + 혼합물 통합, 152 라벨)
- 5-fold cross validation, 각 fold 최대 1000 epoch, early stopping patience=20
- 배치 내에서 단일 분자(`is_molecule=True`)와 혼합물(`is_molecule=False`)을 분리
- **혼합물 손실**: `BCEWithLogitsLoss(logits_mix, labels_mix)`
- **단일 분자 손실**: `BCEWithLogitsLoss(logits_mol, labels_mol)` + KD 손실
  - KD 손실 = 양방향 KL Divergence (student vs POM teacher, GS-LF 138 라벨에 대해서만)
- **총 손실**: `0.5 * mix_loss + 0.5 * mol_loss`
- 하이퍼파라미터: batch_size=128, lr=4e-5, sattn_hidden=196, cattn_hidden=384, num_heads=4
- 결과 저장: `results/aromma/checkpoint_fold{i}_{loss}.pt`, `summary.txt`, `loss.png`, `auroc.png`

### 2단계: Pseudo-Label 생성

`pseudo_labeling.ipynb` 실행. 순서:

1. 1단계 best checkpoint 로드 (`aromma_best_fold.pt` — Hugging Face에서 다운로드하거나 1단계 결과 중 best 선택)
2. GS-LF 데이터에서 152개 라벨별 출현 비율(class distribution) 계산
3. BP 혼합물 전체에 대해 모델 예측 확률 생성
4. 각 라벨의 예측 확률 분포에서 `quantile(1 - 출현비율)` = 임계값 → `threshold.txt`에 저장
5. 혼합물의 누락 78개 라벨: 예측 확률 ≥ threshold이면 1, 아니면 0
6. `mixture_p78/`: 78개 누락 라벨만 pseudo-label 추가
7. `mixture_p152/`: 152개 전체 pseudo-label과 ground truth의 OR 연산

### 3단계: Pseudo-Label 데이터로 재학습

```bash
python train.py --phase aromma_p78    # 78개 라벨만 보강
# 또는
python train.py --phase aromma_p152   # 152개 전체 보강
```

동일한 학습 구조, 데이터만 `data/mixture_p78/` 또는 `data/mixture_p152/`로 변경.
테스트 데이터는 항상 `data/mixture/fold{i}/test.csv` (원본)을 사용.

## 평가 지표

- **AUROC** (Area Under ROC Curve): 클래스별 계산 후 평균 (유효 클래스만 — 양성/음성 모두 존재하는 클래스)
- **AP** (Average Precision): 클래스별 계산 후 평균
- 3가지 관점에서 분리 평가:
  - **Total**: 전체 데이터, 152개 라벨
  - **GS-LF**: 단일 분자만 (`";" not in smiles`), 138개 라벨
  - **BP**: 혼합물만 (`";" in smiles`), 74개 라벨

## 코드 수정/확장 시 주의사항

- SMILES 구분자 `";"`가 단일 분자/혼합물 판별의 핵심. 3분자 이상 혼합물은 지원하지 않음
- SPMM은 `models/spmm/` 경로가 하드코딩되어 있음 (model.py 내 load_model, tokenizer 경로)
- POM도 `models/pom/` 경로 하드코딩
- `xbert.py`는 Salesforce ALBEF에서 가져온 커스텀 BERT로, `fusion_layer`와 `mode="text"` 파라미터 지원
- `graph_utils.py`의 `from_smiles`는 `descriptastorus` 패키지로 글로벌 분자 특성(RDKit 2D descriptor histogram)을 계산
- Early stopping은 validation loss 기준 minimize 모드 (patience=20)
- 학습 결과는 `results/{phase}/` 에 저장됨
