# MiniMol Pre-training Guide / MiniMol 사전학습 가이드

[English](#english) | [한국어](#korean)

---

<a name="english"></a>
## English

### Overview

This guide explains how to pre-train MiniMol from scratch on your own molecular data. MiniMol is a parameter-efficient molecular foundation model that can be pre-trained on various molecular property prediction tasks.

### Prerequisites

**Required Dependencies:**
```bash
# Install MiniMol and dependencies
pip install graphium==2.4.7 pytorch-lightning hydra-core

# Or use conda environment
conda env create -f env.yml
conda activate minimol
```

**Hardware Recommendations:**
- **Minimum**: 8GB RAM, CPU-only (slow but functional)
- **Recommended**: 16GB+ RAM, NVIDIA GPU with 8GB+ VRAM
- **Optimal**: 32GB+ RAM, NVIDIA GPU with 16GB+ VRAM, multi-GPU support

### Data Format

Your pre-training data should be in **CSV** or **Parquet** format with the following structure:

#### Example CSV Format:
```csv
SMILES,label1,label2,label3
CCO,0.5,1.2,0.3
c1ccccc1,0.1,0.8,0.5
CC(C)O,-0.2,0.9,0.1
```

#### Requirements:
1. **SMILES column**: Contains valid SMILES strings representing molecules
2. **Label columns**: One or more columns with numerical labels
   - Can be continuous values (regression tasks)
   - Can be binary/categorical values (classification tasks)
   - Can have missing values (NaN) - the model handles them automatically
3. **File format**: CSV (`.csv`) or Parquet (`.parquet`)

#### Supported Data Scenarios:

**Single-task Learning:**
```csv
SMILES,solubility
CCO,0.5
c1ccccc1,0.1
```

**Multi-task Learning:**
```csv
SMILES,solubility,toxicity,binding_affinity,activity
CCO,0.5,1.2,0.3,1
c1ccccc1,0.1,0.8,0.5,0
```

**With Missing Values:**
```csv
SMILES,prop1,prop2,prop3
CCO,0.5,,0.3
c1ccccc1,0.1,0.8,
CC(C)O,,0.9,0.1
```

### Quick Start

#### 1. Prepare Your Data

Place your CSV/Parquet file in the `data/` directory:
```bash
mkdir -p data
cp your_data.csv data/
```

#### 2. Create Configuration File

Copy the template and modify it for your data:
```bash
cp configs/pretrain_template.yaml configs/my_pretrain.yaml
```

Edit `configs/my_pretrain.yaml`:

```yaml
datamodule:
  args:
    task_specific_args:
      my_task:
        df_path: data/your_data.csv
        smiles_col: "SMILES"          # Your SMILES column name
        label_cols: ["label1", "label2", "label3"]  # Your label columns
        task_level: graph
```

**Key Configuration Options:**

| Parameter | Description | Example Values |
|-----------|-------------|----------------|
| `df_path` | Path to your data file | `data/molecules.csv` |
| `smiles_col` | SMILES column name | `"SMILES"`, `"smiles"`, `"canonical_smiles"` |
| `label_cols` | List of label columns | `["logP", "TPSA"]` or `"property*"` (glob pattern) |
| `task_level` | Prediction level | `graph` (molecular), `node` (atomic) |
| `batch_size_training` | Batch size | `256` (adjust based on GPU memory) |
| `epochs` | Training epochs | `100` (adjust based on data size) |
| `lr` | Learning rate | `4e-4` (default), adjust if needed |

#### 3. Run Pre-training

**Basic usage:**
```bash
python pretrain.py --config configs/my_pretrain.yaml
```

**With GPU:**
```bash
python pretrain.py --config configs/my_pretrain.yaml --gpus 1
```

**With Weights & Biases logging:**
```bash
wandb login  # First time only
python pretrain.py --config configs/my_pretrain.yaml --wandb
```

**Resume from checkpoint:**
```bash
python pretrain.py --config configs/my_pretrain.yaml --resume models_checkpoints/minimol_pretrain/last.ckpt
```

### Advanced Configuration

#### Multi-task Learning

You can train on multiple datasets simultaneously:

```yaml
datamodule:
  args:
    task_specific_args:
      # Task 1: Solubility prediction
      solubility_task:
        df_path: data/solubility.csv
        smiles_col: "SMILES"
        label_cols: ["logS"]
        task_level: graph

      # Task 2: Toxicity prediction
      toxicity_task:
        df_path: data/toxicity.csv
        smiles_col: "SMILES"
        label_cols: ["LD50"]
        task_level: graph

      # Task 3: Binding affinity prediction
      binding_task:
        df_path: data/binding.csv
        smiles_col: "SMILES"
        label_cols: ["pIC50"]
        task_level: graph
```

Each task needs:
- Corresponding loss function in `predictor.loss_fun`
- Corresponding metrics in `metrics`
- Corresponding task head in `architecture.task_heads`

#### Loss Functions

Choose appropriate loss for your task:

| Task Type | Loss Function | Use Case |
|-----------|--------------|----------|
| Regression | `mae_ipu` | Mean absolute error (robust to outliers) |
| Regression | `mse_ipu` | Mean squared error (penalizes large errors) |
| Binary Classification | `bce_logits_ipu` | Binary cross-entropy |
| Multi-class | `hybrid_ce_ipu` | Hybrid cross-entropy for discretized regression |

Example configuration:
```yaml
predictor:
  loss_fun:
    my_regression_task: mae_ipu
    my_classification_task: bce_logits_ipu
```

#### Label Normalization

For regression tasks with diverse scales, normalize labels:

```yaml
datamodule:
  args:
    task_specific_args:
      my_task:
        label_normalization:
          normalize_val_test: true
          method: "normal"  # z-score normalization
          # OR
          # method: "minmax"  # min-max scaling to [0, 1]
```

#### Model Architecture Tuning

Adjust model capacity based on your data:

```yaml
architecture:
  gnn:
    depth: 16          # Number of GNN layers (8-24)
    hidden_dims: 336   # Hidden size (128-512)
    out_dim: 512       # Fingerprint dimension (256-1024)

  task_heads:
    my_task:
      depth: 2         # Task head depth (1-4)
      hidden_dims: 128 # Task head hidden size (64-256)
```

**Guidelines:**
- **Small datasets (<10K molecules)**: Use shallower models (depth=8-12)
- **Medium datasets (10K-100K)**: Default settings work well
- **Large datasets (>100K)**: Can increase capacity (depth=20-24, hidden_dims=512)

### Monitoring Training

#### TensorBoard (Default)

```bash
tensorboard --logdir logs/pretrain/
```

Open `http://localhost:6006` in your browser to see:
- Training/validation loss curves
- Metric evolution (MAE, R², AUROC, etc.)
- Learning rate schedule

#### Weights & Biases (Optional)

With `--wandb` flag, you get:
- Real-time training dashboard
- Hyperparameter tracking
- Model checkpointing to cloud
- Easy comparison across runs

### Output Files

After training, you'll find:

```
models_checkpoints/minimol_pretrain/
├── minimol_pretrain.ckpt          # Best model checkpoint
├── last.ckpt                      # Last epoch checkpoint
└── final_checkpoint/
    ├── state_dict.pth             # Model weights (for inference)
    └── config.yaml                # Full configuration
```

### Using Pre-trained Model

#### For Inference

```python
from minimol import Minimol

# Load your pre-trained model
model = Minimol(checkpoint_path="models_checkpoints/minimol_pretrain/final_checkpoint")

# Generate fingerprints
smiles = ["CCO", "c1ccccc1", "CC(C)O"]
embeddings = model(smiles)  # Shape: (3, 512)
```

#### For Fine-tuning

See `tdc_leaderboard_submission.py` for a complete example of fine-tuning on downstream tasks.

Basic approach:
1. Load pre-trained MiniMol as feature extractor
2. Generate embeddings for your new dataset
3. Train a simple MLP on top of frozen embeddings

```python
from minimol import Minimol

# Load pre-trained model
pretrained_model = Minimol(checkpoint_path="models_checkpoints/minimol_pretrain/final_checkpoint")

# Generate embeddings
train_embeddings = pretrained_model(train_smiles)
test_embeddings = pretrained_model(test_smiles)

# Train task-specific head (sklearn, PyTorch, etc.)
from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor()
model.fit(train_embeddings, train_labels)
predictions = model.predict(test_embeddings)
```

### Troubleshooting

#### Out of Memory (OOM) Errors

**Symptom**: CUDA out of memory or RAM exhausted

**Solutions:**
1. Reduce batch size:
   ```yaml
   batch_size_training: 128  # or 64, 32
   ```

2. Reduce model size:
   ```yaml
   gnn:
     depth: 8          # Fewer layers
     hidden_dims: 256  # Smaller hidden size
   ```

3. Use gradient accumulation (effective batch size = batch_size × accumulate):
   ```yaml
   trainer:
     trainer:
       accumulate_grad_batches: 4
   ```

4. Use mixed precision training (faster + less memory):
   ```yaml
   trainer:
     trainer:
       precision: 16  # or 'bf16' for newer GPUs
   ```

#### Slow Featurization

**Symptom**: Data loading takes very long

**Solutions:**
1. Use more CPU cores:
   ```yaml
   featurization_n_jobs: -1  # Use all cores
   ```

2. Cache processed graphs:
   ```yaml
   processed_graph_data_path: "pretrain_cache"
   dataloading_from: ram  # Keep in memory
   ```

3. For very large datasets, process in batches:
   ```yaml
   epoch_sampling_fraction: 0.5  # Use 50% per epoch
   ```

#### Poor Performance

**Symptom**: High validation loss or poor metrics

**Solutions:**
1. **Longer training**: Increase epochs
   ```yaml
   epochs: 200
   ```

2. **Learning rate tuning**:
   ```yaml
   optim_kwargs:
     lr: 1e-4  # Try different values: 1e-3, 1e-4, 1e-5
   ```

3. **Label normalization** (for regression):
   ```yaml
   label_normalization:
     normalize_val_test: true
     method: "normal"
   ```

4. **Check data quality**: Ensure SMILES are valid and labels are correct

5. **Multi-task learning**: Add related tasks to improve generalization

#### Invalid SMILES

**Symptom**: Errors during featurization

**Solutions:**
1. Validate SMILES before training:
   ```python
   from rdkit import Chem

   def is_valid_smiles(smi):
       mol = Chem.MolFromSmiles(smi)
       return mol is not None

   # Filter invalid SMILES
   df = df[df['SMILES'].apply(is_valid_smiles)]
   ```

2. Use canonical SMILES:
   ```python
   from rdkit import Chem

   df['SMILES'] = df['SMILES'].apply(
       lambda x: Chem.MolToSmiles(Chem.MolFromSmiles(x))
   )
   ```

### Best Practices

1. **Start Small**: Test with `sample_size: 1000` before full training
2. **Use Validation Set**: Monitor validation metrics to avoid overfitting
3. **Early Stopping**: Stop if validation loss plateaus for many epochs
4. **Ensemble**: Train multiple models with different seeds for robustness
5. **Data Augmentation**: Use SMILES randomization (RDKit)
6. **Transfer Learning**: Start from pre-trained MiniMol v1 if available

### Example Workflow

Complete example from data to deployment:

```bash
# 1. Prepare environment
conda env create -f env.yml
conda activate minimol

# 2. Prepare data
python scripts/prepare_data.py --input raw_data.sdf --output data/molecules.csv

# 3. Validate data
python scripts/validate_smiles.py data/molecules.csv

# 4. Create config
cp configs/pretrain_template.yaml configs/my_experiment.yaml
# Edit my_experiment.yaml

# 5. Test with small sample
python pretrain.py --config configs/my_experiment.yaml  # Use sample_size in config

# 6. Full training
python pretrain.py --config configs/my_experiment.yaml --wandb --gpus 1

# 7. Evaluate
python scripts/evaluate_checkpoint.py --checkpoint models_checkpoints/minimol_pretrain/final_checkpoint

# 8. Deploy for inference
python inference_server.py --checkpoint models_checkpoints/minimol_pretrain/final_checkpoint
```

### Citation

If you use MiniMol in your research, please cite:

```bibtex
@inproceedings{minimol2024,
  title={MiniMol: A Parameter-Efficient Foundation Model for Molecular Learning},
  booktitle={ICML 2024 Workshop on Accessible and Efficient Foundation Models for Biological Discovery},
  year={2024}
}
```

---

<a name="korean"></a>
## 한국어

### 개요

이 가이드는 자체 분자 데이터로 MiniMol을 처음부터 사전학습하는 방법을 설명합니다. MiniMol은 다양한 분자 특성 예측 작업에 대해 사전학습할 수 있는 파라미터 효율적인 분자 기초 모델입니다.

### 필수 요구사항

**필요한 의존성:**
```bash
# MiniMol 및 의존성 설치
pip install graphium==2.4.7 pytorch-lightning hydra-core

# 또는 conda 환경 사용
conda env create -f env.yml
conda activate minimol
```

**하드웨어 권장사항:**
- **최소**: 8GB RAM, CPU 전용 (느리지만 작동)
- **권장**: 16GB+ RAM, 8GB+ VRAM을 가진 NVIDIA GPU
- **최적**: 32GB+ RAM, 16GB+ VRAM을 가진 NVIDIA GPU, 다중 GPU 지원

### 데이터 형식

사전학습 데이터는 다음 구조의 **CSV** 또는 **Parquet** 형식이어야 합니다:

#### CSV 형식 예시:
```csv
SMILES,label1,label2,label3
CCO,0.5,1.2,0.3
c1ccccc1,0.1,0.8,0.5
CC(C)O,-0.2,0.9,0.1
```

#### 요구사항:
1. **SMILES 컬럼**: 분자를 나타내는 유효한 SMILES 문자열 포함
2. **레이블 컬럼**: 하나 이상의 숫자 레이블 컬럼
   - 연속값 (회귀 작업)
   - 이진/범주형 값 (분류 작업)
   - 결측값(NaN) 가능 - 모델이 자동으로 처리
3. **파일 형식**: CSV (`.csv`) 또는 Parquet (`.parquet`)

#### 지원되는 데이터 시나리오:

**단일 작업 학습:**
```csv
SMILES,solubility
CCO,0.5
c1ccccc1,0.1
```

**다중 작업 학습:**
```csv
SMILES,solubility,toxicity,binding_affinity,activity
CCO,0.5,1.2,0.3,1
c1ccccc1,0.1,0.8,0.5,0
```

**결측값 포함:**
```csv
SMILES,prop1,prop2,prop3
CCO,0.5,,0.3
c1ccccc1,0.1,0.8,
CC(C)O,,0.9,0.1
```

### 빠른 시작

#### 1. 데이터 준비

CSV/Parquet 파일을 `data/` 디렉토리에 배치:
```bash
mkdir -p data
cp your_data.csv data/
```

#### 2. 설정 파일 생성

템플릿을 복사하고 데이터에 맞게 수정:
```bash
cp configs/pretrain_template.yaml configs/my_pretrain.yaml
```

`configs/my_pretrain.yaml` 편집:

```yaml
datamodule:
  args:
    task_specific_args:
      my_task:
        df_path: data/your_data.csv
        smiles_col: "SMILES"          # SMILES 컬럼 이름
        label_cols: ["label1", "label2", "label3"]  # 레이블 컬럼들
        task_level: graph
```

**주요 설정 옵션:**

| 파라미터 | 설명 | 예시 값 |
|----------|------|---------|
| `df_path` | 데이터 파일 경로 | `data/molecules.csv` |
| `smiles_col` | SMILES 컬럼 이름 | `"SMILES"`, `"smiles"`, `"canonical_smiles"` |
| `label_cols` | 레이블 컬럼 목록 | `["logP", "TPSA"]` 또는 `"property*"` (glob 패턴) |
| `task_level` | 예측 수준 | `graph` (분자), `node` (원자) |
| `batch_size_training` | 배치 크기 | `256` (GPU 메모리에 따라 조정) |
| `epochs` | 학습 에포크 | `100` (데이터 크기에 따라 조정) |
| `lr` | 학습률 | `4e-4` (기본값), 필요시 조정 |

#### 3. 사전학습 실행

**기본 사용법:**
```bash
python pretrain.py --config configs/my_pretrain.yaml
```

**GPU 사용:**
```bash
python pretrain.py --config configs/my_pretrain.yaml --gpus 1
```

**Weights & Biases 로깅 사용:**
```bash
wandb login  # 처음 한 번만
python pretrain.py --config configs/my_pretrain.yaml --wandb
```

**체크포인트에서 재개:**
```bash
python pretrain.py --config configs/my_pretrain.yaml --resume models_checkpoints/minimol_pretrain/last.ckpt
```

### 고급 설정

#### 다중 작업 학습

여러 데이터셋으로 동시에 학습 가능:

```yaml
datamodule:
  args:
    task_specific_args:
      # 작업 1: 용해도 예측
      solubility_task:
        df_path: data/solubility.csv
        smiles_col: "SMILES"
        label_cols: ["logS"]
        task_level: graph

      # 작업 2: 독성 예측
      toxicity_task:
        df_path: data/toxicity.csv
        smiles_col: "SMILES"
        label_cols: ["LD50"]
        task_level: graph

      # 작업 3: 결합 친화도 예측
      binding_task:
        df_path: data/binding.csv
        smiles_col: "SMILES"
        label_cols: ["pIC50"]
        task_level: graph
```

각 작업에 필요한 것:
- `predictor.loss_fun`에 해당 손실 함수
- `metrics`에 해당 메트릭
- `architecture.task_heads`에 해당 작업 헤드

#### 손실 함수

작업에 적합한 손실 함수 선택:

| 작업 유형 | 손실 함수 | 사용 사례 |
|-----------|----------|----------|
| 회귀 | `mae_ipu` | 평균 절대 오차 (이상값에 강건) |
| 회귀 | `mse_ipu` | 평균 제곱 오차 (큰 오차에 페널티) |
| 이진 분류 | `bce_logits_ipu` | 이진 교차 엔트로피 |
| 다중 클래스 | `hybrid_ce_ipu` | 이산화된 회귀를 위한 하이브리드 교차 엔트로피 |

설정 예시:
```yaml
predictor:
  loss_fun:
    my_regression_task: mae_ipu
    my_classification_task: bce_logits_ipu
```

#### 레이블 정규화

다양한 스케일의 회귀 작업에 레이블 정규화:

```yaml
datamodule:
  args:
    task_specific_args:
      my_task:
        label_normalization:
          normalize_val_test: true
          method: "normal"  # z-score 정규화
          # 또는
          # method: "minmax"  # min-max 스케일링 [0, 1]
```

#### 모델 아키텍처 튜닝

데이터에 따라 모델 용량 조정:

```yaml
architecture:
  gnn:
    depth: 16          # GNN 레이어 수 (8-24)
    hidden_dims: 336   # 히든 크기 (128-512)
    out_dim: 512       # 핑거프린트 차원 (256-1024)

  task_heads:
    my_task:
      depth: 2         # 작업 헤드 깊이 (1-4)
      hidden_dims: 128 # 작업 헤드 히든 크기 (64-256)
```

**가이드라인:**
- **소규모 데이터셋 (<10K 분자)**: 얕은 모델 사용 (depth=8-12)
- **중규모 데이터셋 (10K-100K)**: 기본 설정이 잘 작동
- **대규모 데이터셋 (>100K)**: 용량 증가 가능 (depth=20-24, hidden_dims=512)

### 학습 모니터링

#### TensorBoard (기본)

```bash
tensorboard --logdir logs/pretrain/
```

브라우저에서 `http://localhost:6006` 열기:
- 학습/검증 손실 곡선
- 메트릭 변화 (MAE, R², AUROC 등)
- 학습률 스케줄

#### Weights & Biases (선택사항)

`--wandb` 플래그 사용 시:
- 실시간 학습 대시보드
- 하이퍼파라미터 추적
- 클라우드에 모델 체크포인트
- 실행 간 쉬운 비교

### 출력 파일

학습 후 생성되는 파일:

```
models_checkpoints/minimol_pretrain/
├── minimol_pretrain.ckpt          # 최상의 모델 체크포인트
├── last.ckpt                      # 마지막 에포크 체크포인트
└── final_checkpoint/
    ├── state_dict.pth             # 모델 가중치 (추론용)
    └── config.yaml                # 전체 설정
```

### 사전학습된 모델 사용

#### 추론용

```python
from minimol import Minimol

# 사전학습된 모델 로드
model = Minimol(checkpoint_path="models_checkpoints/minimol_pretrain/final_checkpoint")

# 핑거프린트 생성
smiles = ["CCO", "c1ccccc1", "CC(C)O"]
embeddings = model(smiles)  # Shape: (3, 512)
```

#### 파인튜닝용

다운스트림 작업 파인튜닝의 완전한 예시는 `tdc_leaderboard_submission.py` 참조.

기본 접근법:
1. 사전학습된 MiniMol을 특징 추출기로 로드
2. 새 데이터셋에 대한 임베딩 생성
3. 고정된 임베딩 위에 간단한 MLP 학습

```python
from minimol import Minimol

# 사전학습된 모델 로드
pretrained_model = Minimol(checkpoint_path="models_checkpoints/minimol_pretrain/final_checkpoint")

# 임베딩 생성
train_embeddings = pretrained_model(train_smiles)
test_embeddings = pretrained_model(test_smiles)

# 작업별 헤드 학습 (sklearn, PyTorch 등)
from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor()
model.fit(train_embeddings, train_labels)
predictions = model.predict(test_embeddings)
```

### 문제 해결

#### 메모리 부족 (OOM) 오류

**증상**: CUDA 메모리 부족 또는 RAM 고갈

**해결책:**
1. 배치 크기 감소:
   ```yaml
   batch_size_training: 128  # 또는 64, 32
   ```

2. 모델 크기 감소:
   ```yaml
   gnn:
     depth: 8          # 적은 레이어
     hidden_dims: 256  # 작은 히든 크기
   ```

3. 그래디언트 누적 사용 (유효 배치 크기 = batch_size × accumulate):
   ```yaml
   trainer:
     trainer:
       accumulate_grad_batches: 4
   ```

4. 혼합 정밀도 학습 사용 (빠르고 메모리 절약):
   ```yaml
   trainer:
     trainer:
       precision: 16  # 또는 최신 GPU용 'bf16'
   ```

#### 느린 특징화

**증상**: 데이터 로딩이 매우 오래 걸림

**해결책:**
1. 더 많은 CPU 코어 사용:
   ```yaml
   featurization_n_jobs: -1  # 모든 코어 사용
   ```

2. 처리된 그래프 캐싱:
   ```yaml
   processed_graph_data_path: "pretrain_cache"
   dataloading_from: ram  # 메모리에 유지
   ```

3. 매우 큰 데이터셋의 경우 배치로 처리:
   ```yaml
   epoch_sampling_fraction: 0.5  # 에포크당 50% 사용
   ```

#### 성능 저하

**증상**: 높은 검증 손실 또는 낮은 메트릭

**해결책:**
1. **더 긴 학습**: 에포크 증가
   ```yaml
   epochs: 200
   ```

2. **학습률 튜닝**:
   ```yaml
   optim_kwargs:
     lr: 1e-4  # 다양한 값 시도: 1e-3, 1e-4, 1e-5
   ```

3. **레이블 정규화** (회귀용):
   ```yaml
   label_normalization:
     normalize_val_test: true
     method: "normal"
   ```

4. **데이터 품질 확인**: SMILES가 유효하고 레이블이 정확한지 확인

5. **다중 작업 학습**: 관련 작업을 추가하여 일반화 개선

#### 유효하지 않은 SMILES

**증상**: 특징화 중 오류

**해결책:**
1. 학습 전 SMILES 검증:
   ```python
   from rdkit import Chem

   def is_valid_smiles(smi):
       mol = Chem.MolFromSmiles(smi)
       return mol is not None

   # 유효하지 않은 SMILES 필터링
   df = df[df['SMILES'].apply(is_valid_smiles)]
   ```

2. 표준 SMILES 사용:
   ```python
   from rdkit import Chem

   df['SMILES'] = df['SMILES'].apply(
       lambda x: Chem.MolToSmiles(Chem.MolFromSmiles(x))
   )
   ```

### 모범 사례

1. **작게 시작**: 전체 학습 전에 `sample_size: 1000`으로 테스트
2. **검증 세트 사용**: 과적합 방지를 위해 검증 메트릭 모니터링
3. **조기 종료**: 검증 손실이 여러 에포크 동안 정체되면 중지
4. **앙상블**: 견고성을 위해 다른 시드로 여러 모델 학습
5. **데이터 증강**: SMILES 무작위화 사용 (RDKit)
6. **전이 학습**: 가능하면 사전학습된 MiniMol v1에서 시작

### 예제 워크플로우

데이터에서 배포까지 완전한 예제:

```bash
# 1. 환경 준비
conda env create -f env.yml
conda activate minimol

# 2. 데이터 준비
python scripts/prepare_data.py --input raw_data.sdf --output data/molecules.csv

# 3. 데이터 검증
python scripts/validate_smiles.py data/molecules.csv

# 4. 설정 생성
cp configs/pretrain_template.yaml configs/my_experiment.yaml
# my_experiment.yaml 편집

# 5. 작은 샘플로 테스트
python pretrain.py --config configs/my_experiment.yaml  # 설정에서 sample_size 사용

# 6. 전체 학습
python pretrain.py --config configs/my_experiment.yaml --wandb --gpus 1

# 7. 평가
python scripts/evaluate_checkpoint.py --checkpoint models_checkpoints/minimol_pretrain/final_checkpoint

# 8. 추론을 위한 배포
python inference_server.py --checkpoint models_checkpoints/minimol_pretrain/final_checkpoint
```

### 인용

연구에서 MiniMol을 사용하는 경우 다음을 인용해주세요:

```bibtex
@inproceedings{minimol2024,
  title={MiniMol: A Parameter-Efficient Foundation Model for Molecular Learning},
  booktitle={ICML 2024 Workshop on Accessible and Efficient Foundation Models for Biological Discovery},
  year={2024}
}
```

---

## Additional Resources / 추가 자료

- **GitHub Repository**: https://github.com/graphcore-research/minimol
- **Graphium Documentation**: https://github.com/datamol-io/graphium
- **RDKit Documentation**: https://www.rdkit.org/docs/
- **PyTorch Lightning**: https://lightning.ai/docs/pytorch/

## Support / 지원

For issues and questions:
- GitHub Issues: https://github.com/graphcore-research/minimol/issues
- Graphium Issues: https://github.com/datamol-io/graphium/issues

문제 및 질문:
- GitHub 이슈: https://github.com/graphcore-research/minimol/issues
- Graphium 이슈: https://github.com/datamol-io/graphium/issues
