# Med-AGCNet V2

### Interaction-Aware Adaptive Global Context Network for Medical Image Classification

**Deep Learning · Computer Vision · Adaptive Feature Fusion · Experimental Research · Statistical Evaluation**

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-PneumoniaMNIST-2563EB)](https://medmnist.com/)
[![Release](https://img.shields.io/github/v/release/mahmmooudian/Med-AGCNet-V2)](https://github.com/mahmmooudian/Med-AGCNet-V2/releases)
[![License](https://img.shields.io/github/license/mahmmooudian/Med-AGCNet-V2)](LICENSE)
[![Research](https://img.shields.io/badge/Status-Research%20Implementation-7C3AED)](research/REPORT.md)

---

## 1. Executive Summary

Med-AGCNet V2 is a research-oriented convolutional neural network and experimental framework designed to investigate interaction-aware adaptive context fusion for medical image classification.

The proposed architecture integrates three complementary feature extraction mechanisms:

- Local spatial feature extraction
- Large receptive-field feature extraction
- Global contextual attention

Unlike conventional feature fusion mechanisms that assign importance using independent branch descriptors alone, Med-AGCNet V2 explicitly models pairwise relationships between feature representations before generating adaptive channel-wise fusion weights.

The central architectural component is the **Interaction-Aware Adaptive Fusion Gate (IA-AFG)**.

The repository provides more than a standalone neural network implementation. It includes a modular research framework covering dataset preparation, architecture registration, training, checkpoint management, experimental auditing, ablation studies, statistical evaluation, probability calibration and computational complexity analysis.

The primary experimental benchmark is PneumoniaMNIST at a resolution of 64 × 64 pixels.

The project emphasizes methodological transparency, reproducibility constraints and scientifically defensible interpretation of experimental results.

> Research-use-only implementation. This project has not undergone clinical validation and is not intended for medical diagnosis or clinical decision-making.

---

## 2. Research at a Glance

| Research Component | Scope |
|---|---:|
| Proposed architecture | Med-AGCNet V2 |
| Registered model architectures | 20 |
| Preliminary baseline configurations | 8 |
| Preliminary ablation configurations | 14 |
| Originally planned formal experiments | 100 |
| Completed formal experiments | 12 |
| Interrupted formal experiments | 1 |
| Unexecuted formal experiments | 87 |
| Completed formal training seeds | 1 |
| Official test evaluations | 12 |
| Computational complexity evaluations | 20 |
| Paired statistical hypothesis tests | 44 |
| Bootstrap replicates per test split | 10,000 |
| Research visualization figures | 9 |
| Primary training device | CPU |

The original formal study was designed as a five-seed experimental program across 20 architectures.

The experimental scope was reduced after validation results became available because of hardware and computational resource constraints.

All completed formal experiments used seed 42.

Consequently, the reported results represent a resource-limited, single-seed research evaluation rather than a completed multi-seed confirmatory study.

---

## 3. Key Experimental Results

### 3.1 Official Test Performance

The following results correspond to the full Med-AGCNet V2 architecture, designated A13, evaluated on the official PneumoniaMNIST test split.

| Metric | Recorded Result |
|---|---:|
| Test samples | 624 |
| Accuracy | 92.6282% |
| Balanced accuracy | 90.8547% |
| ROC-AUC | 97.4589% |
| Precision | 90.9524% |
| Recall | 97.9487% |
| Sensitivity | 97.9487% |
| Specificity | 83.7607% |
| Binary F1-score | 94.3210% |
| Weighted F1-score | 92.5123% |
| Trapezoidal PR-AUC | 98.1971% |
| Average precision | 98.2005% |
| Matthews correlation coefficient | 0.843281 |
| Validation-selected decision threshold | 0.830842 |

### 3.2 Model Efficiency

| Metric | Recorded Result |
|---|---:|
| Trainable parameters | 571,286 |
| Conv/Linear MACs | 20.101416 million |
| Estimated profiler-supported FLOPs | 40.760496 million |
| Model state size | 2.190361 MiB |
| Mean CPU latency, batch size 1 | 7.55 ms |
| Mean CPU latency, batch size 32 | 35.12 ms |
| Synthetic CPU throughput, batch size 32 | 911.04 images/s |

Computational measurements were obtained using synthetic FP32 inputs at 64 × 64 resolution and four CPU threads.

These measurements are environment-dependent and should not be interpreted as guaranteed deployment performance.

### 3.3 Research Interpretation

The results demonstrate the feasibility of an interaction-aware contextual feature fusion architecture with a relatively compact parameter budget.

However:

- The proposed architecture does not outperform every evaluated alternative.
- Several simpler ablation variants achieve comparable or higher observed test accuracy.
- No ROC-AUC superiority survives multiple-comparison correction.
- Probability calibration remains an important limitation.
- Multi-seed and external validation are required for stronger conclusions.

---

## 4. Table of Contents

- [Research Motivation](#5-research-motivation)
- [Research Objectives](#6-research-objectives)
- [System Architecture](#7-system-architecture)
- [Neural Network Architecture](#8-neural-network-architecture)
- [Adaptive Global Context Block](#9-adaptive-global-context-block)
- [Interaction-Aware Adaptive Fusion Gate](#10-interaction-aware-adaptive-fusion-gate)
- [Dataset and Data Integrity](#11-dataset-and-data-integrity)
- [Data Processing Pipeline](#12-data-processing-pipeline)
- [Experimental Protocol](#13-experimental-protocol)
- [Training and Evaluation](#14-training-and-evaluation)
- [Evaluation Metrics](#15-evaluation-metrics)
- [Official Test Results](#16-official-test-results)
- [Ablation Study](#17-ablation-study)
- [Baseline Architectures](#18-baseline-architectures)
- [Computational Complexity](#19-computational-complexity)
- [Statistical Analysis](#20-statistical-analysis)
- [Probability Calibration](#21-probability-calibration)
- [Generalization Analysis](#22-generalization-analysis)
- [Adaptive Fusion Analysis](#23-adaptive-fusion-analysis)
- [Research Figures](#24-research-figures)
- [Software Architecture](#25-software-architecture)
- [Repository Structure](#26-repository-structure)
- [Technology Stack](#27-technology-stack)
- [Installation](#28-installation)
- [Usage](#29-usage)
- [Programmatic API](#30-programmatic-api)
- [Testing and Quality Assurance](#31-testing-and-quality-assurance)
- [Reproducibility](#32-reproducibility)
- [Research Artifacts](#33-research-artifacts)
- [Research Limitations](#34-research-limitations)
- [Future Research Directions](#35-future-research-directions)
- [Ethical Considerations](#36-ethical-considerations)
- [Related Research](#37-related-research)
- [Citation](#38-citation)
- [Release History](#39-release-history)
- [Author](#40-author)
- [License](#41-license)

---

## 5. Research Motivation

Medical image classification involves representations at multiple spatial and semantic scales.

Local image characteristics may provide fine-grained structural and texture-related information, while larger receptive fields can integrate information across broader spatial regions.

Global contextual representations provide an additional mechanism for modulating feature importance based on the overall input.

Conventional convolutional neural networks often combine these representations through mechanisms such as:

- Element-wise addition
- Mean aggregation
- Feature concatenation
- Independent attention weighting
- Channel-wise recalibration
- Softmax-based branch selection

These approaches provide useful mechanisms for feature integration, but they do not necessarily represent explicit relationships between competing or complementary feature branches.

Med-AGCNet V2 investigates whether modeling those relationships can provide a useful inductive bias for adaptive feature fusion.

The proposed approach evaluates three categories of pairwise interactions:

1. Directional similarity
2. Element-wise feature differences
3. Multiplicative feature interactions

The resulting relationship descriptors are incorporated into channel-specific branch scoring.

The research question is not simply whether a more complex attention mechanism can improve classification performance.

Instead, the project investigates whether explicit interaction modeling provides measurable representational or predictive benefits under controlled architectural comparisons.

---

## 6. Research Objectives

The primary research objectives are:

1. Develop a multi-branch contextual convolutional architecture.
2. Introduce explicit pairwise interaction modeling into adaptive feature fusion.
3. Preserve a relatively compact model parameter budget.
4. Investigate the contribution of individual feature branches.
5. Compare interaction-aware fusion with simpler fusion mechanisms.
6. Control for additional model capacity using a parameter-matched architecture.
7. Evaluate the contribution of individual interaction descriptors.
8. Investigate dataset integrity and exact duplicate leakage.
9. Evaluate discrimination and fixed-threshold classification performance.
10. Quantify uncertainty through statistical confidence intervals.
11. Perform paired statistical comparisons with multiple-testing correction.
12. Analyze probability calibration and generalization limitations.
13. Evaluate computational complexity and synthetic CPU inference performance.
14. Make aggregate experimental evidence publicly accessible.

The project treats architectural novelty, predictive performance, computational efficiency and statistical evidence as separate evaluation dimensions.

---

## 7. System Architecture

### 7.1 Research Workflow

```mermaid
flowchart TD
    A["PneumoniaMNIST dataset"] --> B["Dataset integrity audit"]
    B --> C["Verified training and validation configuration"]
    C --> D["Model registry"]
    D --> E["Training pipeline"]
    E --> F["Validation-based checkpoint selection"]
    F --> G["Validation-based threshold selection"]
    G --> H["Frozen checkpoint and threshold"]
    H --> I["Official test evaluation"]
    H --> J["Deduplicated test evaluation"]
    I --> K["Statistical and calibration analysis"]
    J --> K
    K --> L["Research tables and figures"]
```

### 7.2 Architectural Layers

| Layer | Responsibility |
|---|---|
| Configuration layer | Experiment parameters and validation |
| Dataset layer | Dataset loading, transformations and batching |
| Model layer | Neural network architectures and fusion mechanisms |
| Training layer | Optimization, epoch execution and checkpoint management |
| Evaluation layer | Classification metrics and calibration |
| Experiment layer | Auditing, controlled comparisons and formal evaluation |
| Research layer | Aggregate results, statistical reports and visualizations |
| Testing layer | Automated behavioral and implementation checks |

This separation enables the architecture, data processing and experimental procedures to be investigated independently.

---

## 8. Neural Network Architecture

### 8.1 High-Level Architecture

Med-AGCNet V2 is a hierarchical convolutional network composed of:

- An input convolutional stem
- Four Adaptive Global Context Block stages
- Three spatial downsampling transitions
- Global average pooling
- Dropout regularization
- A linear classification head

```mermaid
flowchart TD
    A["Input: 1 x 64 x 64"] --> B["Convolutional stem"]
    B --> C["AGCB Stage 1"]
    C --> D["Downsampling transition 1"]
    D --> E["AGCB Stage 2"]
    E --> F["Downsampling transition 2"]
    F --> G["AGCB Stage 3"]
    G --> H["Downsampling transition 3"]
    H --> I["AGCB Stage 4"]
    I --> J["Global average pooling"]
    J --> K["Dropout"]
    K --> L["Linear classifier"]
    L --> M["Two class logits"]
```

### 8.2 Network Configuration

For the primary 64 × 64 configuration:

| Component | Output Channels | Spatial Resolution | Large Kernel |
|---|---:|---:|---:|
| Input | 1 | 64 × 64 | - |
| Convolutional stem | 32 | 32 × 32 | - |
| AGCB Stage 1 | 32 | 32 × 32 | 7 × 7 |
| AGCB Stage 2 | 64 | 16 × 16 | 7 × 7 |
| AGCB Stage 3 | 128 | 8 × 8 | 9 × 9 |
| AGCB Stage 4 | 256 | 4 × 4 | 9 × 9 |
| Global average pooling | 256 | 1 × 1 | - |
| Classification head | 2 | - | - |

The network uses one Adaptive Global Context Block per stage.

### 8.3 Convolutional Stem

The input stem performs initial feature extraction and spatial downsampling.

| Operation | Configuration |
|---|---|
| Input channels | 1 |
| Output channels | 32 |
| Kernel size | 7 × 7 |
| Stride | 2 |
| Padding | 3 |
| Normalization | Batch normalization |
| Activation | GELU |

### 8.4 Downsampling Transitions

Between consecutive stages, the network uses convolutional transitions with:

- Kernel size: 3 × 3
- Stride: 2
- Padding: 1
- Increased channel width
- Batch normalization
- GELU activation

These transitions reduce spatial resolution while increasing feature channel capacity.

### 8.5 Classification Head

The final feature tensor is transformed through global average pooling.

The pooled representation is flattened and passed through dropout and a linear classifier.

```text
Final features: (B, 256, 4, 4)

Global average pooling:
(B, 256, 4, 4) -> (B, 256, 1, 1)

Flatten:
(B, 256)

Dropout:
p = 0.2

Linear classifier:
256 -> 2

Output:
(B, 2)
```

The classification head returns raw logits. Probability conversion is performed separately during evaluation.

Implementation:

- [models/med_agcnet_v2.py](models/med_agcnet_v2.py)
- [models/layers.py](models/layers.py)

---

## 9. Adaptive Global Context Block

The Adaptive Global Context Block, abbreviated AGCB, is the fundamental feature processing unit of Med-AGCNet V2.

Each block integrates three parallel branches.

```mermaid
flowchart TD
    X["Input features"] --> L["Local depthwise convolution"]
    X --> R["Large receptive-field convolution"]
    X --> G["Global context attention"]
    L --> F["Interaction-aware fusion gate"]
    R --> F
    G --> F
    F --> S["Residual addition"]
    X --> S
    S --> O["Output features"]
```

### 9.1 Input Representation

Let the input feature tensor be represented as:

```text
X: (B, C, H, W)

B = batch size
C = number of channels
H = feature height
W = feature width
```

All three branches produce feature maps with the same tensor dimensions.

### 9.2 Local Spatial Branch

The local branch uses a 3 × 3 depthwise convolution followed by batch normalization and GELU activation.

```text
F_local = GELU(BN(DWConv_3x3(X)))
```

Depthwise convolution applies spatial filtering independently to each feature channel.

This branch is intended to capture localized structural and texture-related information while limiting parameter growth.

### 9.3 Large Receptive-Field Branch

The large receptive-field branch uses a stage-dependent depthwise convolution.

```text
F_large = GELU(BN(DWConv_kxk(X)))

k = 7 or 9
```

The first two stages use 7 × 7 kernels.

The final two stages use 9 × 9 kernels.

The larger kernels provide a wider direct spatial receptive field than the local branch.

This mechanism is distinct from full spatial self-attention.

### 9.4 Global Context Branch

The global context branch computes a learned spatial attention distribution and converts the resulting global representation into channel-wise modulation weights.

The processing sequence is:

1. Generate a spatial attention map using a 1 × 1 convolution.
2. Flatten the spatial dimensions.
3. Normalize attention scores using softmax.
4. Aggregate the input features using the spatial attention weights.
5. Transform the aggregated context through channel reduction and expansion.
6. Apply sigmoid activation.
7. Reweight the original input channels.

```text
A = Softmax(Conv_1x1(X))

Context = WeightedSpatialAggregation(X, A)

ChannelWeights = Sigmoid(ChannelTransform(Context))

F_global = X * ChannelWeights
```

The channel transform uses a reduction ratio of four, layer normalization and GELU activation.

### 9.5 Residual Integration

The block output is obtained by adding the adaptively fused representation to the original input.

```text
Y = X + F_fused
```

The residual connection preserves a direct information path through the block.

Implementation:

- [models/agcb.py](models/agcb.py)
- [models/global_context.py](models/global_context.py)

---

## 10. Interaction-Aware Adaptive Fusion Gate

The Interaction-Aware Adaptive Fusion Gate, abbreviated IA-AFG, represents the central architectural contribution of Med-AGCNet V2.

Its purpose is to generate adaptive, channel-specific fusion weights using both individual branch representations and explicit pairwise relationships.

### 10.1 Branch Descriptors

Global average pooling is applied independently to each feature map.

```text
z_local  = GAP(F_local)
z_large  = GAP(F_large)
z_global = GAP(F_global)
```

Each descriptor has shape:

```text
(B, C)
```

These descriptors summarize the channel activations of each branch.

### 10.2 Pairwise Interaction Modeling

The architecture evaluates three branch pairs.

| Pair | Relationship |
|---|---|
| Local and large | Local versus wider spatial representation |
| Local and global | Local versus global contextual representation |
| Large and global | Wider spatial versus global contextual representation |

For each pair, three complementary interaction descriptors are calculated.

#### Cosine Similarity

```text
cosine(z_i, z_j) =
    dot(z_i, z_j) /
    (norm(z_i) * norm(z_j) + epsilon)
```

The result is a scalar per input sample.

It measures directional similarity between the two descriptors.

The implementation uses a numerical stabilization constant of 1e-8.

#### Absolute Difference

```text
difference(z_i, z_j) = abs(z_i - z_j)
```

The absolute difference preserves channel-wise disagreement information.

Its output dimension is C.

#### Hadamard Product

```text
product(z_i, z_j) = z_i * z_j
```

The Hadamard product represents element-wise multiplicative interactions.

Its output dimension is C.

### 10.3 Relationship Descriptor

The three interaction components are concatenated.

```text
q_ij = Concatenate(
    cosine(z_i, z_j),
    abs(z_i - z_j),
    z_i * z_j
)
```

The resulting shape is:

```text
(B, 2C + 1)
```

This representation combines scalar similarity, channel-wise differences and multiplicative interactions.

### 10.4 Shared Relationship Encoder

Each pairwise relationship is transformed by a shared encoder.

```text
hidden = max(8, C // 4)

h_ij = GELU(Linear(q_ij))
```

The shared projection maps each relationship descriptor from dimension 2C + 1 to the hidden dimension.

Parameter sharing ensures that the same transformation is applied consistently to all three branch pairs.

### 10.5 Branch-Specific Relationship Aggregation

Each branch receives the mean of the encoded relationships involving that branch.

```text
r_local  = (h_local_large + h_local_global) / 2

r_large  = (h_local_large + h_large_global) / 2

r_global = (h_local_global + h_large_global) / 2
```

These aggregated descriptors represent the relationship context of each branch.

### 10.6 Shared Branch Scoring

The individual branch descriptor is concatenated with its aggregated relationship representation.

```text
v_i = Concatenate(z_i, r_i)
```

A shared scoring network generates a channel-specific score.

```text
Score_i = ScoringNetwork(v_i) + BranchBias_i
```

The scoring network performs:

```text
Linear(C + hidden, hidden)
GELU
Linear(hidden, C)
```

The final linear layer does not use a bias.

Instead, a separate learnable branch-specific bias is maintained.

### 10.7 Softmax Normalization

Scores are stacked across the three branches.

```text
Scores: (B, 3, C)

Weights = Softmax(Scores, branch_dimension)
```

For every sample and channel:

```text
w_local + w_large + w_global = 1
```

The resulting weights are:

- Input-dependent
- Channel-specific
- Non-negative
- Normalized across branches

### 10.8 Adaptive Feature Fusion

The branch weights are broadcast over the spatial dimensions.

```text
F_fused =
      w_local  * F_local
    + w_large  * F_large
    + w_global * F_global
```

The residual connection completes the AGCB operation.

```text
Y = X + F_fused
```

### 10.9 Architectural Properties

| Property | Mechanism |
|---|---|
| Multi-scale feature extraction | Local and large receptive-field branches |
| Global context aggregation | Learned spatial attention |
| Explicit branch relationships | Pairwise interaction descriptors |
| Parameter sharing | Shared encoder and scoring network |
| Adaptive branch weighting | Input-dependent channel-wise scores |
| Normalized fusion | Softmax across branches |
| Information preservation | Residual connection |
| Behavioral analysis | Optional branch-weight extraction |

The architectural design defines a testable hypothesis about interaction-aware fusion.

Its theoretical motivation should not be confused with experimentally demonstrated superiority.

Implementation:

- [models/ia_afg.py](models/ia_afg.py)
- [models/pairwise_interaction.py](models/pairwise_interaction.py)

---

## 11. Dataset and Data Integrity

### 11.1 Primary Dataset

| Property | Description |
|---|---|
| Dataset | PneumoniaMNIST |
| Dataset collection | MedMNIST+ |
| Image modality | Chest radiography |
| Classification task | Binary classification |
| Input resolution | 64 × 64 |
| Input channels | 1 |
| Class 0 | Normal |
| Class 1 | Pneumonia |

Dataset information is available at [MedMNIST](https://medmnist.com/).

### 11.2 Dataset Partitions

| Split | Original Samples | Retained Samples |
|---|---:|---:|
| Training | 4,708 | 4,682 |
| Validation | 524 | 524 |
| Official test | 624 | 624 |
| Secondary deduplicated test | 624 | 621 |

### 11.3 Dataset Integrity Investigation

The dataset integrity audit identified exact image duplication within the original training partition and exact image overlap between training and validation.

Before formal training:

- Ten training copies overlapping validation were removed.
- Sixteen additional within-training duplicate copies were removed.
- A total of 26 training samples were excluded.

Following these corrections, the formal training partition contained 4,682 samples.

The recorded post-correction audit reported:

| Integrity Check | Result |
|---|---|
| Exact internal training duplicates | 0 |
| Exact training-validation image overlap | 0 |
| Official test partition | Preserved |
| Secondary test deduplication | 3 samples removed |
| Patient-level independence | Not verified |

Exact image deduplication does not guarantee patient-level separation or eliminate every possible source of data leakage.

### 11.4 Official Test Distribution

| Class | Number of Samples |
|---|---:|
| Normal | 234 |
| Pneumonia | 390 |
| Total | 624 |

### 11.5 Deduplicated Test Distribution

| Class | Number of Samples |
|---|---:|
| Normal | 234 |
| Pneumonia | 387 |
| Total | 621 |

The official split remains the primary benchmark for reporting results.

The deduplicated test split is used as a secondary sensitivity analysis.

It is not treated as an independent external validation dataset.

### 11.6 Data Governance

Raw medical images are not distributed in this repository.

The repository distributes source code, aggregated experimental results and research figures.

Dataset access remains subject to the original dataset provider's terms.

Relevant implementation:

- [datasets/pneumonia.py](datasets/pneumonia.py)
- [experiments/dataset_integrity_audit.py](experiments/dataset_integrity_audit.py)
- [experiments/deduplication_plan.py](experiments/deduplication_plan.py)

---

## 12. Data Processing Pipeline

### 12.1 Training Transformations

The training transformation pipeline includes:

| Transformation | Configuration |
|---|---|
| Grayscale conversion | One output channel |
| Random affine rotation | Up to 5 degrees |
| Translation | Up to 5% |
| Scaling | 0.95 to 1.05 |
| Interpolation | Bilinear |
| Fill value | 0 |
| Tensor conversion | Enabled |

Training augmentation is intended to introduce modest spatial variation without changing the classification target.

### 12.2 Validation and Test Transformations

Validation and test transformations use deterministic preprocessing:

- Grayscale conversion
- Tensor conversion
- No random affine augmentation

### 12.3 Data Loading

The data loading subsystem supports:

- Training and validation dataset construction
- Configurable batch sizes
- Seeded data loader behavior
- Class distribution inspection
- Optional class-weight computation

### 12.4 Experimental Separation

The formal research protocol separates model fitting, checkpoint selection, decision-threshold selection and final test evaluation.

The final test partition is not used to optimize the V2 formal decision threshold.

The earlier Med-AGCNet V1 research had previously used the benchmark test partition. Therefore, the test set was held out from V2 formal training and threshold selection, but it was not completely untouched at the research-program level.

Implementation:

- [datasets/transforms.py](datasets/transforms.py)
- [datasets/dataloader.py](datasets/dataloader.py)

---

## 13. Experimental Protocol

### 13.1 Formal Training Configuration

| Configuration | Value |
|---|---|
| Dataset | PneumoniaMNIST |
| Input resolution | 64 × 64 |
| Input channels | 1 |
| Number of classes | 2 |
| Formal seed | 42 |
| Batch size | 32 |
| Maximum epochs | 50 |
| Optimizer | AdamW |
| Initial learning rate | 0.0001 |
| Minimum learning rate | 0.000001 |
| Weight decay | 0.0001 |
| Scheduler | Cosine annealing |
| Loss function | Cross-entropy |
| Weighted loss | Disabled |
| Early stopping | Enabled |
| Early stopping patience | 10 |
| Dropout | 0.2 |
| Checkpoint selection metric | Validation ROC-AUC |
| Threshold optimization metric | Validation balanced accuracy |
| Pretrained weights | None |
| Deterministic configuration | Enabled |
| Primary device | CPU |

The default public configuration uses a pilot run type. Historical formal runs require their associated audited dataset and experiment configuration.

### 13.2 Preliminary Experiments

The preliminary phase investigated:

- Eight baseline architectures
- Fourteen ablation configurations
- Fusion-weight behavior
- Uniform-weight interventions
- Computational characteristics

The preliminary experiments used the original dataset partition.

Their validation results are not directly interchangeable with the formal results obtained using the corrected training partition.

### 13.3 Formal Experiments

The original formal plan consisted of:

```text
20 model configurations x 5 random seeds

Total planned experiments = 100
```

The final realized scope was:

| Experiment Status | Count |
|---|---:|
| Completed | 12 |
| Interrupted | 1 |
| Unexecuted | 87 |
| Total originally planned | 100 |

All completed formal runs used seed 42.

The formal experimental scope was reduced after validation results had become available.

This limitation is explicitly retained in the research documentation.

### 13.4 Historical Study Scope

The file [research/study_scope.json](research/study_scope.json) records the historical state when formal training was closed.

Its `test_evaluated: false` field reflects that earlier closeout stage.

Subsequently, final test evaluation was completed for the twelve formally trained architectures.

The later statistical report and formal test result tables document the completed evaluation.

---

## 14. Training and Evaluation

### 14.1 Training Workflow

```mermaid
flowchart TD
    A["Validated configuration"] --> B["Initialize model and optimizer"]
    B --> C["Training epoch"]
    C --> D["Validation epoch"]
    D --> E["Evaluate validation ROC-AUC"]
    E --> F{"Checkpoint improved?"}
    F -->|Yes| G["Save checkpoint"]
    F -->|No| H["Update patience"]
    G --> I{"Stopping condition reached?"}
    H --> I
    I -->|No| C
    I -->|Yes| J["Restore selected checkpoint"]
    J --> K["Optimize threshold on validation"]
    K --> L["Save validation artifacts"]
```

### 14.2 Optimization

The training subsystem uses AdamW with cosine annealing of the learning rate.

Cross-entropy loss operates on the model's raw class logits.

The training configuration supports optional weighted loss, but the recorded formal configuration uses unweighted cross-entropy.

### 14.3 Checkpoint Management

Checkpoint management is separated from epoch execution.

The selected model corresponds to the monitored validation ROC-AUC criterion rather than automatically using the final training epoch.

### 14.4 Early Stopping

Early stopping monitors validation performance using a configurable patience value.

This procedure limits additional training when the monitored metric does not improve.

### 14.5 Threshold Optimization

Binary predictions are generated from the estimated positive-class probability.

```text
Predicted class = 1, if positive probability >= threshold

Predicted class = 0, otherwise
```

The threshold is selected using validation balanced accuracy.

For the full formal Med-AGCNet V2 model:

```text
Selected threshold = 0.8308423162
```

The same frozen threshold is applied to both official and deduplicated test evaluations.

### 14.6 Final Evaluation

The evaluation framework distinguishes:

- Validation performance
- Official test performance
- Deduplicated test performance
- Calibration analysis
- Computational complexity
- Exploratory statistical inference

Relevant modules:

- [training/engine.py](training/engine.py)
- [training/pipeline.py](training/pipeline.py)
- [training/checkpoint.py](training/checkpoint.py)
- [training/early_stopping.py](training/early_stopping.py)
- [training/optimization.py](training/optimization.py)
- [evaluation/metrics.py](evaluation/metrics.py)

---

## 15. Evaluation Metrics

The research framework evaluates classification performance using threshold-dependent and threshold-independent metrics.

### 15.1 Confusion Matrix Components

| Symbol | Definition |
|---|---|
| TP | True positives |
| TN | True negatives |
| FP | False positives |
| FN | False negatives |

### 15.2 Accuracy

```text
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```

### 15.3 Balanced Accuracy

```text
Sensitivity = TP / (TP + FN)

Specificity = TN / (TN + FP)

Balanced Accuracy = (Sensitivity + Specificity) / 2
```

Balanced accuracy gives equal importance to both class-specific recall rates.

### 15.4 Precision

```text
Precision = TP / (TP + FP)
```

### 15.5 Recall and Sensitivity

```text
Recall = Sensitivity = TP / (TP + FN)
```

For the primary binary classification task, class 1 is the positive class.

### 15.6 Specificity

```text
Specificity = TN / (TN + FP)
```

### 15.7 Binary F1-Score

```text
F1 = 2 * Precision * Recall / (Precision + Recall)
```

Equivalent formulation:

```text
F1 = 2TP / (2TP + FP + FN)
```

The binary F1-score evaluates the designated positive class.

Weighted F1 is reported separately.

### 15.8 ROC-AUC

ROC-AUC measures the ability to rank positive observations above negative observations across classification thresholds.

It evaluates discrimination rather than probability calibration.

### 15.9 Precision-Recall AUC

Trapezoidal precision-recall AUC summarizes the precision-recall curve.

Average precision is also reported as a separate metric because it uses a different aggregation procedure.

### 15.10 Matthews Correlation Coefficient

```text
MCC =
    (TP * TN - FP * FN)
    /
    sqrt(
        (TP + FP) *
        (TP + FN) *
        (TN + FP) *
        (TN + FN)
    )
```

MCC provides a correlation-based summary of binary classification outcomes.

### 15.11 Brier Score

```text
Brier Score = mean((predicted_probability - true_label)^2)
```

### 15.12 Expected Calibration Error

```text
ECE = sum(
    bin_sample_fraction *
    abs(bin_mean_probability - bin_observed_positive_rate)
)
```

The published analysis uses ten equal-width probability bins.

### 15.13 Negative Log-Likelihood

```text
NLL = -mean(
    y * log(p) +
    (1 - y) * log(1 - p)
)
```

Probabilities are clipped for numerical stability when calculating the published NLL values.

Implementation:

- [evaluation/metrics.py](evaluation/metrics.py)
- [evaluation/calibration.py](evaluation/calibration.py)

---

## 16. Official Test Results

### 16.1 Full Classification Results

| Metric | Official Test | Deduplicated Test |
|---|---:|---:|
| Samples | 624 | 621 |
| Accuracy | 92.6282% | 92.5926% |
| Balanced accuracy | 90.8547% | 90.8468% |
| Precision | 90.9524% | 90.8873% |
| Sensitivity | 97.9487% | 97.9328% |
| Specificity | 83.7607% | 83.7607% |
| Binary F1-score | 94.3210% | 94.2786% |
| Weighted F1-score | 92.5123% | 92.4771% |
| ROC-AUC | 97.4589% | 97.4447% |
| Trapezoidal PR-AUC | 98.1971% | 98.1731% |
| Average precision | 98.2005% | 98.1766% |
| MCC | 0.843281 | 0.842884 |

The secondary deduplicated analysis shows similar observed performance.

It does not constitute independent replication because it is derived from the same benchmark test partition.

### 16.2 Official Confusion Matrix

| Actual Class | Predicted Normal | Predicted Pneumonia |
|---|---:|---:|
| Normal | 196 | 38 |
| Pneumonia | 8 | 382 |

```text
True negatives  = 196
False positives = 38
False negatives = 8
True positives  = 382

Correct classifications   = 578
Incorrect classifications = 46

Total samples = 624
```

### 16.3 Deduplicated Confusion Matrix

| Actual Class | Predicted Normal | Predicted Pneumonia |
|---|---:|---:|
| Normal | 196 | 38 |
| Pneumonia | 8 | 379 |

The reported sensitivity is higher than specificity at the frozen decision threshold.

This trade-off is an observed benchmark result and is not evidence of clinical suitability.

Source:

[Formal Test Results](research/tables/formal_test_results.csv)

---

## 17. Ablation Study

Ablation experiments investigate the contribution of individual architectural components through controlled structural modifications.

### 17.1 Ablation Configurations

| ID | Architecture | Trainable Parameters | Formal Status |
|---|---|---:|---|
| A00 | Simple CNN | 1,174,434 | Completed |
| A01 | Local branch only | 395,394 | Completed |
| A02 | Without local branch | 565,526 | Completed |
| A03 | Without large receptive field | 534,038 | Completed |
| A04 | Without global context | 525,962 | Completed |
| A05 | Mean feature fusion | 477,006 | Completed |
| A06 | Sigmoid feature fusion | 609,126 | Completed |
| A07 | Softmax feature fusion | 609,126 | Completed |
| A08 | Without pairwise interaction | 522,086 | Completed |
| A09 | Parameter-matched independent fusion | 571,286 | Completed |
| A10 | Without cosine similarity | 571,286 | Completed |
| A11 | Without absolute difference | 571,286 | Interrupted |
| A12 | Without Hadamard product | 571,286 | Not completed |
| A13 | Full Med-AGCNet V2 | 571,286 | Completed |

### 17.2 Formal Ablation Results

All reported numerical values below are percentages.

| ID | Accuracy | Bal. Accuracy | ROC-AUC | F1 | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|---:|
| A00 | 90.8654 | 88.1624 | 97.5104 | 93.1242 | 98.9744 | 77.3504 |
| A01 | 92.9487 | 91.2821 | 97.4140 | 94.5545 | 97.9487 | 84.6154 |
| A02 | 88.4615 | 85.0427 | 97.3636 | 91.4489 | 98.7179 | 71.3675 |
| A03 | 92.9487 | 91.4530 | 97.6277 | 94.5274 | 97.4359 | 85.4701 |
| A04 | 91.5064 | 89.0171 | 97.9542 | 93.5758 | 98.9744 | 79.0598 |
| A05 | 92.3077 | 90.2564 | 97.7230 | 94.1176 | 98.4615 | 82.0513 |
| A06 | 89.5833 | 86.4530 | 96.9855 | 92.2342 | 98.9744 | 73.9316 |
| A07 | 89.4231 | 86.2393 | 96.9724 | 92.1241 | 98.9744 | 73.5043 |
| A08 | 92.7885 | 91.3248 | 97.4781 | 94.3960 | 97.1795 | 85.4701 |
| A09 | 92.9487 | 91.2821 | 97.4321 | 94.5545 | 97.9487 | 84.6154 |
| A10 | 92.7885 | 91.0684 | 97.4578 | 94.4376 | 97.9487 | 84.1880 |
| A11 | - | - | - | - | - | - |
| A12 | - | - | - | - | - | - |
| A13 | 92.6282 | 90.8547 | 97.4589 | 94.3210 | 97.9487 | 83.7607 |

Missing formal results are intentionally retained as missing values.

Preliminary validation results are not substituted for incomplete formal test results.

### 17.3 Branch-Level Ablation

Configurations A01 through A04 investigate the contribution of the local, large receptive-field and global context branches.

The results show that branch removal can affect different metrics in different directions.

There is no uniform evidence that every branch improves every evaluation metric.

### 17.4 Fusion-Level Ablation

Configurations A05, A06 and A07 compare the proposed approach with alternative fusion mechanisms.

The full model achieves higher observed accuracy than these three alternatives.

After multiple-comparison correction, the accuracy differences against A06 and A07 remain statistically significant, while the comparison against mean fusion does not.

### 17.5 Pairwise Interaction Ablation

A08 removes explicit pairwise interaction modeling.

The full architecture does not establish a statistically significant performance advantage over this configuration.

### 17.6 Parameter-Matched Control

A09 is an important scientific control.

Both A09 and A13 contain exactly 571,286 trainable parameters.

This comparison helps investigate whether differences arise from interaction modeling rather than simply from increased model capacity.

The formal comparison does not establish superiority of the proposed interaction-aware mechanism.

### 17.7 Descriptor-Level Ablation

Configurations A10, A11 and A12 investigate the contribution of:

- Cosine similarity
- Absolute difference
- Hadamard product

Only A10 completed formal training.

Therefore, the formal study does not provide complete evidence for the independent contribution of all three descriptors.

Implementation:

- [models/ablation_branches.py](models/ablation_branches.py)
- [models/ablation_fusion.py](models/ablation_fusion.py)
- [models/ablation_pairwise.py](models/ablation_pairwise.py)
- [models/ablation_parameter_matched.py](models/ablation_parameter_matched.py)
- [models/ablation_descriptors.py](models/ablation_descriptors.py)

---

## 18. Baseline Architectures

The research framework includes eight primary architecture configurations.

| Architecture | Architectural Principle |
|---|---|
| Simple CNN | Conventional convolutional feature extraction |
| ResNet-18 | Residual learning |
| EfficientNet-B0 | Efficient convolutional scaling |
| CBAM CNN | Channel and spatial attention |
| GCNet CNN | Global contextual modeling |
| SKNet-inspired CNN | Adaptive receptive-field selection |
| AFF-inspired CNN | Attentional feature fusion |
| Med-AGCNet V2 | Interaction-aware adaptive context fusion |

CBAM, GCNet, SKNet and AFF comparisons use adapted CNN implementations inspired by their respective architectural mechanisms.

They should not be interpreted as exact reproductions of every original published architecture.

All eight configurations were included in preliminary evaluations and computational complexity measurements.

The formal test comparison includes only completed formal experiments.

### Model Registry

A centralized model registry provides a common construction interface for baseline and ablation architectures.

Examples of registered names include:

```text
simple_cnn
resnet18
efficientnet_b0
cbam_cnn
gcnet_cnn
sknet_cnn
aff_cnn
med_agcnet_v2
ablation_a01
ablation_a02
ablation_a03
ablation_a04
ablation_a05
ablation_a06
ablation_a07
ablation_a08
ablation_a09
ablation_a10
ablation_a11
ablation_a12
```

Implementation:

[models/registry.py](models/registry.py)

---

## 19. Computational Complexity

### 19.1 Primary Architecture Comparison

| Architecture | Parameters | MACs | Model State |
|---|---:|---:|---:|
| Simple CNN | 1.174 M | 53.51 M | 4.49 MiB |
| ResNet-18 | 11.171 M | 141.62 M | 42.65 MiB |
| EfficientNet-B0 | 4.010 M | 31.38 M | 15.46 MiB |
| CBAM CNN | 1.186 M | 53.67 M | 4.53 MiB |
| GCNet CNN | 1.186 M | 53.58 M | 4.53 MiB |
| SKNet CNN | 0.488 M | 18.17 M | 1.87 MiB |
| AFF CNN | 0.530 M | 20.26 M | 2.04 MiB |
| Med-AGCNet V2 | 0.571 M | 20.10 M | 2.19 MiB |

### 19.2 Comparison with Simple CNN

Relative to the evaluated Simple CNN configuration, Med-AGCNet V2 records:

| Comparison | Observed Difference |
|---|---:|
| Trainable parameters | 51.36% fewer |
| Conv/Linear MACs | 62.44% fewer |
| Official test accuracy | +1.76 percentage points |
| Official test balanced accuracy | +2.69 percentage points |

The classification performance differences are descriptive and do not establish statistical superiority.

### 19.3 Synthetic CPU Inference

| Model | Batch Size 1 | Batch Size 32 |
|---|---:|---:|
| Simple CNN | 1.95 ms | 18.07 ms |
| Med-AGCNet V2 | 7.55 ms | 35.12 ms |

Despite its lower parameter count and MAC count, Med-AGCNet V2 records higher CPU inference latency than Simple CNN in the measured environment.

This illustrates that theoretical operation counts and empirical runtime performance represent different properties.

Branch execution, memory access patterns, kernel implementations and tensor operations can influence latency.

### 19.4 Measurement Boundaries

The computational analysis uses:

- Synthetic inputs
- FP32 precision
- 64 × 64 image resolution
- Four CPU threads
- Batch sizes of 1 and 32

Conv/Linear MAC estimates and profiler-supported FLOP estimates are reported separately.

Model state size does not represent complete runtime memory usage.

No deployment-specific performance guarantee is provided.

Source:

- [Architecture Complexity](research/tables/architecture_complexity.csv)
- [Synthetic CPU Latency](research/tables/synthetic_cpu_latency.csv)
- [Complexity Analysis Implementation](experiments/complexity_analysis.py)

---

## 20. Statistical Analysis

### 20.1 Statistical Objectives

The statistical analysis investigates:

- Uncertainty of observed classification metrics
- Paired differences between architectures
- Sensitivity to multiple-comparison correction
- Differences between official and deduplicated test results

All post-test inferential analyses are exploratory.

### 20.2 Confidence Interval Methods

The research uses:

- Wilson confidence intervals for accuracy, sensitivity and specificity
- Stratified percentile bootstrap intervals for balanced accuracy, ROC-AUC and F1
- Class-stratified image resampling
- Shared bootstrap draws across models for paired comparisons
- 10,000 bootstrap replicates per test split

### 20.3 Confidence Intervals for Med-AGCNet V2

| Metric | Estimate | 95% Confidence Interval |
|---|---:|---:|
| Accuracy | 92.6282% | 90.3068% - 94.4280% |
| Balanced accuracy | 90.8547% | 88.3761% - 93.2051% |
| ROC-AUC | 97.4589% | 96.1451% - 98.5437% |
| Binary F1-score | 94.3210% | 92.8747% - 95.7503% |
| Sensitivity | 97.9487% | 96.0051% - 98.9570% |
| Specificity | 83.7607% | 78.4966% - 87.9342% |

### 20.4 Paired Statistical Tests

Two paired statistical procedures are used.

| Method | Evaluation Target |
|---|---|
| Exact two-sided McNemar test | Discordant classification outcomes |
| Paired DeLong test | Differences in ROC-AUC |

Each completed comparator is evaluated against the full Med-AGCNet V2 configuration.

The analysis contains:

```text
11 comparator architectures
2 statistical tests per comparator
2 test partitions

Total paired hypothesis tests = 44
```

### 20.5 Multiple-Comparison Correction

Holm correction is applied across the combined family of 22 tests separately within each test partition.

Separate eleven-test family corrections are also available in the research tables.

This procedure reduces the risk of overinterpreting nominally significant comparisons.

### 20.6 Significant Accuracy Comparisons

The following official test accuracy differences remain significant after the combined Holm correction.

| Comparator | A13 Accuracy Difference | Adjusted p-value |
|---|---:|---:|
| A02 - Without local branch | +4.1667 pp | 0.000136 |
| A06 - Sigmoid fusion | +3.0449 pp | 0.026375 |
| A07 - Softmax fusion | +3.2051 pp | 0.017249 |

The same three accuracy comparisons remain significant on the deduplicated test partition.

### 20.7 ROC-AUC Comparisons

No evaluated ROC-AUC comparison remains statistically significant after Holm correction.

The observed differences in ROC-AUC should therefore not be presented as confirmed superiority.

### 20.8 Statistical Interpretation

The analysis does not establish:

- Statistical superiority over every alternative.
- Superiority over the parameter-matched control.
- Equivalence between architectures.
- Noninferiority between architectures.
- A population-level clinical benefit.
- Training-seed robustness.

The confidence intervals quantify image-level sampling uncertainty.

They do not quantify uncertainty across independent training runs or patients.

Source:

- [Statistical Report](research/REPORT.md)
- [Confidence Intervals](research/tables/confidence_intervals.csv)
- [Paired Statistical Tests](research/tables/paired_tests.csv)
- [Paired Bootstrap Differences](research/tables/paired_bootstrap_deltas.csv)

---

## 21. Probability Calibration

High discrimination performance does not necessarily imply well-calibrated probability estimates.

The research therefore evaluates probability calibration independently of classification accuracy and ROC-AUC.

### 21.1 Official Test Calibration

Lower values indicate better performance for the following calibration error metrics.

| Model | Brier Score | ECE | NLL |
|---|---:|---:|---:|
| A00 - Simple CNN | 0.061694 | 0.054815 | 0.253845 |
| A01 - Local only | 0.061380 | 0.061221 | 0.268327 |
| A02 - Without local | 0.068611 | 0.055544 | 0.249828 |
| A03 - Without large RF | 0.056987 | 0.046667 | 0.239032 |
| A04 - Without global | 0.056598 | 0.051273 | 0.206979 |
| A05 - Mean fusion | 0.057567 | 0.043743 | 0.233312 |
| A06 - Sigmoid fusion | 0.064586 | 0.044328 | 0.236072 |
| A07 - Softmax fusion | 0.065057 | 0.045244 | 0.239682 |
| A08 - Without pairwise | 0.087135 | 0.105649 | 0.396781 |
| A09 - Parameter-matched | 0.086961 | 0.103611 | 0.391938 |
| A10 - Without cosine | 0.086539 | 0.104371 | 0.394663 |
| A13 - Med-AGCNet V2 | 0.086554 | 0.104384 | 0.394743 |

### 21.2 Calibration Findings

For the full model:

```text
Mean predicted positive probability = 0.729384

Observed positive prevalence = 0.625000
```

The full architecture demonstrates weaker calibration than several simpler alternatives.

This remains an important limitation despite its high benchmark ROC-AUC.

No calibration model was fitted to the test data during the published statistical analysis.

The repository includes calibration analysis and comparative calibration functionality for further research.

Implementation:

- [evaluation/calibration.py](evaluation/calibration.py)
- [evaluation/calibration_audit.py](evaluation/calibration_audit.py)
- [evaluation/comparative_calibration.py](evaluation/comparative_calibration.py)

Source:

- [Calibration Metrics](research/tables/calibration_metrics.csv)
- [Calibration Bins](research/tables/calibration_bins.csv)

---

## 22. Generalization Analysis

The full model demonstrates a measurable difference between validation and official test performance.

| Metric | Validation | Official Test | Difference |
|---|---:|---:|---:|
| Accuracy | 97.3282% | 92.6282% | -4.7000 pp |
| Balanced accuracy | 97.9587% | 90.8547% | -7.1040 pp |
| ROC-AUC | 99.7334% | 97.4589% | -2.2745 pp |
| Specificity | 99.2593% | 83.7607% | -15.4986 pp |

The validation-test performance gap is particularly pronounced for specificity.

This observation highlights the importance of evaluating class-specific generalization rather than relying exclusively on validation accuracy.

The available evidence does not establish a single cause for the observed gap.

Potential explanations require additional independent investigation.

Source:

[Validation-Test Comparison](research/tables/performance_complexity_validation_test.csv)

---

## 23. Adaptive Fusion Analysis

### 23.1 Fusion Weight Extraction

The proposed model supports optional extraction of adaptive fusion weights from all four stages.

The returned weights expose the relative contributions assigned to the three branches for each input sample and feature channel.

### 23.2 Preliminary Fusion Behavior

Pilot validation experiments investigated:

- Input-dependent branch weighting
- Stage-dependent fusion behavior
- Branch-weight distributions
- Uniform-weight interventions
- Gradient-based implementation behavior

The preliminary analysis observed a stage-four emphasis on the large receptive-field branch.

### 23.3 Uniform-Weight Intervention

A pilot intervention replaced the learned adaptive weights with uniform branch weights.

For the full architecture, the observed validation accuracy decreased by approximately 0.3817 percentage points.

This result provides preliminary evidence that learned weights affect model behavior.

It does not prove that the proposed mechanism improves formal test performance or outperforms simpler fusion alternatives.

### 23.4 Interpretability Boundary

Fusion weights describe internal feature weighting.

They do not directly identify medically relevant anatomical regions or establish causal explanations for predictions.

The repository does not provide a complete clinically validated explanation system.

The `explainability/` package is currently a placeholder.

Source:

- [Pilot Fusion Weights](research/tables/pilot_fusion_weights.csv)
- [Pilot Fusion Intervention](research/tables/pilot_fusion_intervention.csv)
- [Fusion Analysis Implementation](experiments/fusion_analysis.py)

---

## 24. Research Figures

The public research release provides nine figures in PNG and SVG formats.

Most performance figures correspond to formal experiments. The fusion-weight figure corresponds to pilot validation analysis.

### 24.1 ROC Curve

![ROC Curve](research/figures/01_roc.png)

Comparison of discrimination performance across selected formally evaluated architectures.

[Vector SVG](research/figures/01_roc.svg)

### 24.2 Precision-Recall Curve

![Precision Recall Curve](research/figures/02_precision_recall.png)

Precision-recall performance on the official test partition.

The curve legend reports average precision.

[Vector SVG](research/figures/02_precision_recall.svg)

### 24.3 Probability Calibration

![Calibration Analysis](research/figures/03_calibration.png)

Reliability analysis of raw model probabilities using ten equal-width bins.

[Vector SVG](research/figures/03_calibration.svg)

### 24.4 Statistical Confidence Intervals

![AUC Confidence Intervals](research/figures/04_auc_confidence_intervals.png)

Observed ROC-AUC values and image-level 95% bootstrap confidence intervals.

[Vector SVG](research/figures/04_auc_confidence_intervals.svg)

### 24.5 Paired Statistical Comparisons

![Paired AUC Differences](research/figures/05_paired_auc_differences.png)

Paired ROC-AUC differences between the proposed architecture and evaluated alternatives.

The displayed bootstrap intervals are exploratory and do not replace multiplicity-adjusted hypothesis tests.

[Vector SVG](research/figures/05_paired_auc_differences.svg)

### 24.6 Parameter-Accuracy Trade-off

![Parameter Accuracy Tradeoff](research/figures/06_parameter_accuracy_tradeoff.png)

Relationship between trainable parameter counts and official test accuracy.

[Vector SVG](research/figures/06_parameter_accuracy_tradeoff.svg)

### 24.7 Validation-Test Generalization Gap

![Validation Test Gap](research/figures/07_validation_test_gap.png)

Comparison of validation and official test accuracy across formally evaluated architectures.

[Vector SVG](research/figures/07_validation_test_gap.svg)

### 24.8 Adaptive Fusion Behavior

![Pilot Fusion Weights](research/figures/08_pilot_fusion_weights.png)

Stage-specific learned fusion behavior obtained during pilot validation.

These results are not formal test results.

[Vector SVG](research/figures/08_pilot_fusion_weights.svg)

### 24.9 Confusion Matrix

![Confusion Matrix](research/figures/09_confusion_matrix.png)

Official test confusion matrix for the full Med-AGCNet V2 architecture.

Rows represent actual classes and columns represent predicted classes.

[Vector SVG](research/figures/09_confusion_matrix.svg)

---

## 25. Software Architecture

The software framework separates reusable architectural components from experimental execution and research analysis.

### 25.1 Configuration Management

The configuration subsystem defines training parameters and supports structured experiment configuration.

Responsibilities include:

- Model selection
- Dataset configuration
- Optimization parameters
- Reproducibility settings
- Device selection
- Experiment naming
- Output configuration

### 25.2 Model Construction

The centralized model registry provides a common entry point for constructing different architectures.

This reduces dependency between the training pipeline and individual model implementations.

### 25.3 Training Engine

The training subsystem separates:

- Individual epoch execution
- Optimizer and scheduler construction
- Checkpoint management
- Early stopping
- Training orchestration

### 25.4 Evaluation Subsystem

The evaluation subsystem separates predictive metric calculation from probability calibration and statistical research artifacts.

### 25.5 Experiment Management

The experiments package includes dedicated modules for:

- Baseline auditing
- Ablation auditing
- Dataset integrity investigation
- Deduplication planning
- Corrected-data training
- Formal experiment execution
- Checkpoint verification
- Final test evaluation
- Complexity measurement
- Fusion analysis

### 25.6 Reproducibility Utilities

The utility layer provides reproducibility and experiment logging functionality.

The framework uses explicitly configured random seeds and experiment parameters.

Deterministic configuration does not guarantee bitwise-identical behavior across different library versions, hardware platforms and execution environments.

### 25.7 Engineering Principles

| Principle | Implementation Approach |
|---|---|
| Separation of concerns | Dedicated packages for each responsibility |
| Modularity | Independent architecture and mechanism classes |
| Extensibility | Centralized model registry |
| Configuration-driven execution | Structured training configuration |
| Experimental control | Dedicated ablation and formal experiment modules |
| Data integrity | Explicit audit and deduplication procedures |
| Traceability | Checkpoint and experiment verification mechanisms |
| Scientific transparency | Published aggregate results and limitations |
| Testability | Dedicated automated test suite |

---

## 26. Repository Structure

```text
Med-AGCNet-V2/
|
|-- configs/
|   |-- default.json
|   `-- training_config.py
|
|-- datasets/
|   |-- dataloader.py
|   |-- pneumonia.py
|   `-- transforms.py
|
|-- models/
|   |-- med_agcnet_v2.py
|   |-- agcb.py
|   |-- ia_afg.py
|   |-- pairwise_interaction.py
|   |-- global_context.py
|   |-- layers.py
|   |-- registry.py
|   |-- simple_cnn.py
|   |-- resnet18.py
|   |-- efficientnet_b0.py
|   |-- cbam_cnn.py
|   |-- gcnet_cnn.py
|   |-- sknet_cnn.py
|   |-- aff_cnn.py
|   |-- ablation_branches.py
|   |-- ablation_fusion.py
|   |-- ablation_pairwise.py
|   |-- ablation_parameter_matched.py
|   `-- ablation_descriptors.py
|
|-- training/
|   |-- engine.py
|   |-- pipeline.py
|   |-- optimization.py
|   |-- checkpoint.py
|   `-- early_stopping.py
|
|-- evaluation/
|   |-- metrics.py
|   |-- calibration.py
|   |-- calibration_audit.py
|   `-- comparative_calibration.py
|
|-- experiments/
|   |-- baseline_audit.py
|   |-- ablation_audit.py
|   |-- dataset_integrity_audit.py
|   |-- deduplication_plan.py
|   |-- clean_training.py
|   |-- formal_runner.py
|   |-- checkpoint_verification.py
|   |-- final_test_evaluation.py
|   |-- complexity_analysis.py
|   `-- fusion_analysis.py
|
|-- explainability/
|
|-- utils/
|   |-- experiment_logger.py
|   `-- reproducibility.py
|
|-- tests/
|
|-- research/
|   |-- README.md
|   |-- REPORT.md
|   |-- study_scope.json
|   |-- tables/
|   `-- figures/
|
|-- main.py
|-- requirements.txt
|-- LICENSE
`-- README.md
```

The tree shows the principal implementation files and research directories. Package initialization files are omitted for readability.

---

## 27. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| PyTorch | Neural network implementation and training |
| Torchvision | Image transformations and baseline architectures |
| MedMNIST | Medical image benchmark loading |
| NumPy | Numerical processing |
| Pandas | Tabular research data |
| SciPy | Scientific computing |
| Scikit-learn | Classification and calibration metrics |
| Matplotlib | Research visualization |
| Pytest | Automated testing |
| JSON | Experiment configuration |
| CSV | Aggregate experimental results |
| Git | Source control |

---

## 28. Installation

### 28.1 Clone the Repository

```bash
git clone https://github.com/mahmmooudian/Med-AGCNet-V2.git
cd Med-AGCNet-V2
```

### 28.2 Create a Virtual Environment

The recorded research environment used Python 3.10.11.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### 28.3 Install the Recorded CPU Dependencies

The original experimental environment used CPU-specific PyTorch packages.

```bash
python -m pip install torch==2.14.1+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
```

Install the remaining recorded dependencies:

```bash
python -m pip install -r requirements.txt
```

Verify the installed dependency relationships:

```bash
python -m pip check
```

The dependency file preserves the recorded experimental environment.

Availability of every exact package version on different Python versions, operating systems and hardware platforms has not been independently established.

If installation fails, verify the compatibility and availability of the pinned distributions before selecting replacement versions.

Changes to the dependency environment should be documented when reporting reproduced results.

---

## 29. Usage

### 29.1 Inspect Command-Line Options

```bash
python main.py --help
```

### 29.2 Inspect the Proposed Architecture

```bash
python main.py --mode info --model med_agcnet_v2
```

### 29.3 Inspect a Baseline Architecture

```bash
python main.py --mode info --model simple_cnn
```

### 29.4 Inspect the Parameter-Matched Control

```bash
python main.py --mode info --model ablation_a09
```

### 29.5 Validate the Dataset

```bash
python main.py --mode validate --config configs/default.json --download
```

The download option requires access to the dataset provider.

The general dataset validation command is distinct from the formal research dataset integrity and deduplication procedures.

### 29.6 Run a Pilot Training Experiment

```bash
python main.py --mode train --config configs/default.json --model med_agcnet_v2 --run-type pilot --device cpu --download
```

### 29.7 Run a Short Development Experiment

```bash
python main.py --mode train --model med_agcnet_v2 --epochs 2 --batch-size 32 --device cpu --download
```

A short development experiment can be used to investigate the training pipeline.

It should not be interpreted as a reproduction of historical formal research performance.

### 29.8 Formal Experiment Execution

A faithful formal experiment requires:

- The original experiment protocol
- Verified dataset manifests
- Dataset fingerprints
- The corresponding corrected training partition
- Applicable local experiment artifacts
- Consistent dependency and hardware documentation

A general training command alone does not recreate the historical formal experiment.

---

## 30. Programmatic API

### 30.1 Construct the Model

```python
import torch

from models.med_agcnet_v2 import MedAGCNetV2


model = MedAGCNetV2(
    num_classes=2,
    in_channels=1,
    dropout=0.2,
)

model.eval()

images = torch.randn(4, 1, 64, 64)

with torch.inference_mode():
    logits = model(images)
    probabilities = torch.softmax(logits, dim=1)

print("Logits:", logits.shape)
print("Probabilities:", probabilities.shape)
print("Trainable parameters:", model.count_parameters())
```

Expected tensor dimensions:

```text
Logits: (4, 2)
Probabilities: (4, 2)
Trainable parameters: 571286
```

The example initializes a new model with untrained parameters.

Its probabilities are not meaningful medical predictions.

### 30.2 Extract Adaptive Fusion Weights

```python
import torch

from models.med_agcnet_v2 import MedAGCNetV2


model = MedAGCNetV2()

model.eval()

images = torch.randn(2, 1, 64, 64)

with torch.inference_mode():
    logits, fusion_weights = model(
        images,
        return_weights=True,
    )

for stage, weights in enumerate(fusion_weights, start=1):
    print(stage, weights.shape)
```

Expected weight dimensions:

```text
Stage 1: (2, 3, 32)
Stage 2: (2, 3, 64)
Stage 3: (2, 3, 128)
Stage 4: (2, 3, 256)
```

The branch dimension follows this ordering:

```text
0 = Local branch
1 = Large receptive-field branch
2 = Global context branch
```

### 30.3 Use the Model Registry

```python
from models.registry import build_model


model = build_model(
    model_name="med_agcnet_v2",
    num_classes=2,
    in_channels=1,
    dropout=0.2,
)
```

The model registry enables architecture replacement without changing the core training pipeline.

---

## 31. Testing and Quality Assurance

The repository includes a dedicated automated test suite.

The tests cover architectural components, model construction, training utilities, evaluation functionality and experimental procedures.

### 31.1 Run Architecture Tests

```bash
python -m pytest tests/test_med_agcnet_v2.py -v
```

### 31.2 Run the Complete Test Suite

```bash
python -m pytest -q
```

Some experiment-related and integration tests may require locally available datasets or historical research artifacts.

### 31.3 Syntax Verification

A source-level syntax check can be performed without running model training.

```bash
python -m compileall configs datasets models training evaluation experiments utils tests main.py
```

### 31.4 Validation Boundaries

Passing implementation tests does not establish:

- Clinical effectiveness
- Research reproducibility across environments
- Statistical superiority
- Freedom from every possible dataset bias
- Robustness to external domain shifts

The presence of test files should not be interpreted as a verified passing test run for every repository revision.

An automated GitHub Actions continuous integration workflow is not part of the current public repository.

---

## 32. Reproducibility

### 32.1 Available Reproducibility Components

The repository provides:

- Neural network implementation
- Model registry
- Training pipeline
- Experiment configuration
- Evaluation functions
- Dataset integrity procedures
- Aggregate formal and preliminary results
- Computational complexity measurements
- Statistical analysis documentation
- Research figures
- Automated test files

### 32.2 Recorded Research Settings

| Property | Recorded Setting |
|---|---|
| Python environment | Python 3.10.11 |
| Primary training device | CPU |
| Completed formal training seed | 42 |
| CPU threads in default configuration | 4 |
| Input resolution | 64 × 64 |
| Dependency record | requirements.txt |
| Original formal plan | 100 runs |
| Completed formal runs | 12 |

### 32.3 Public Release Restrictions

The public repository does not distribute:

- Raw medical images
- Individual test predictions
- Model checkpoints
- The private source analysis archive
- Machine-specific historical experiment plans
- Private manuscript artifacts

The research report documents an earlier analysis that recomputed 408 scalar values from 7,488 saved prediction rows.

That verification was performed using the private research archive.

It is not independently repeatable from the aggregate public CSV files alone.

### 32.4 Reproducibility Levels

| Reproducibility Target | Public Availability |
|---|---|
| Inspect model architecture | Available |
| Construct a new model | Available |
| Investigate the training pipeline | Available |
| Inspect reported aggregate results | Available |
| Recalculate confusion-matrix-derived metrics | Available |
| Retrain a new experiment | Requires dependencies and dataset |
| Replay original trained checkpoints | Checkpoints required |
| Reproduce all paired statistical analyses | Individual predictions required |
| Reproduce complete five-seed plan | Not available |
| Independent clinical replication | Not established |

A fresh repository clone provides access to the research framework but does not independently reproduce every historical experiment.

---

## 33. Research Artifacts

### 33.1 Research Documentation

| Artifact | Description |
|---|---|
| [Research README](research/README.md) | Research directory documentation |
| [Statistical Report](research/REPORT.md) | Statistical methodology, findings and limitations |
| [Study Scope](research/study_scope.json) | Historical formal training closeout |

### 33.2 Formal Experimental Results

| Artifact | Description |
|---|---|
| [Formal Test Results](research/tables/formal_test_results.csv) | Official and deduplicated test results |
| [Formal Validation Results](research/tables/formal_validation_results.csv) | Formal validation performance |
| [Dataset Split Comparisons](research/tables/dataset_split_comparisons.csv) | Official and deduplicated comparisons |
| [Validation-Test Performance](research/tables/performance_complexity_validation_test.csv) | Generalization and model comparisons |

### 33.3 Statistical Evidence

| Artifact | Description |
|---|---|
| [Confidence Intervals](research/tables/confidence_intervals.csv) | Metric-level uncertainty estimates |
| [Paired Statistical Tests](research/tables/paired_tests.csv) | McNemar and DeLong comparisons |
| [Paired Bootstrap Differences](research/tables/paired_bootstrap_deltas.csv) | Bootstrap performance differences |
| [Recomputed Metrics](research/tables/recomputed_metrics.csv) | Recorded independent metric recomputation |
| [Validation Checks](research/tables/validation_checks.csv) | Research archive validation summaries |

### 33.4 Calibration Evidence

| Artifact | Description |
|---|---|
| [Calibration Metrics](research/tables/calibration_metrics.csv) | Aggregate calibration measurements |
| [Calibration Bins](research/tables/calibration_bins.csv) | Reliability analysis data |

### 33.5 Computational Evidence

| Artifact | Description |
|---|---|
| [Architecture Complexity](research/tables/architecture_complexity.csv) | Parameters, MACs, FLOPs and model state |
| [Synthetic CPU Latency](research/tables/synthetic_cpu_latency.csv) | CPU inference measurements |

### 33.6 Preliminary Experimental Evidence

| Artifact | Description |
|---|---|
| [Pilot Baseline Validation](research/tables/pilot_baseline_validation.csv) | Preliminary baseline results |
| [Pilot Ablation Validation](research/tables/pilot_ablation_validation.csv) | Preliminary ablation results |
| [Pilot Fusion Weights](research/tables/pilot_fusion_weights.csv) | Learned branch-weight summaries |
| [Pilot Fusion Intervention](research/tables/pilot_fusion_intervention.csv) | Uniform-weight intervention analysis |

Pilot and formal research artifacts must be interpreted according to their respective experimental protocols.

---

## 34. Research Limitations

The project retains its methodological limitations explicitly rather than presenting incomplete experimental evidence as confirmed results.

### 34.1 Single-Seed Evaluation

All completed formal experiments use seed 42.

Training-seed variability has not been quantified.

### 34.2 Incomplete Formal Study

Only twelve of the originally planned one hundred formal experiments were completed.

The original study scope was reduced after validation results had become available.

### 34.3 Incomplete Descriptor Ablation

Formal experiments for the absolute difference and Hadamard descriptor removals were not completed.

### 34.4 Exploratory Statistical Analysis

The post-test statistical comparisons were performed after test results became available.

They represent exploratory rather than prospectively confirmed inference.

### 34.5 Dataset Coverage

The principal experiments focus on one medical image classification benchmark.

The findings have not been independently validated across multiple medical imaging datasets.

### 34.6 Patient-Level Independence

Exact image deduplication does not establish independent patient-level data partitions.

Patient-level separation could not be verified.

### 34.7 Benchmark Reuse

The benchmark test set had previously been used in the Med-AGCNet V1 research.

It was held out from V2 formal training and threshold selection, but not entirely unseen at the research-program level.

### 34.8 External Validation

Independent external, multi-institutional and prospective clinical validation are unavailable.

### 34.9 Probability Calibration

Several simpler architectures demonstrate better calibration measurements than the full model.

### 34.10 Computational Efficiency

Lower parameter and MAC counts do not guarantee lower empirical latency.

The full model is slower than Simple CNN in the recorded synthetic CPU measurements.

### 34.11 Architectural Superiority

The results do not establish a statistically significant advantage over the parameter-matched independent fusion control.

The proposed interaction mechanism therefore remains a research hypothesis requiring further controlled evaluation.

### 34.12 Public Artifact Availability

Historical checkpoints and individual predictions are not distributed, limiting full independent reproduction.

### 34.13 Explainability

Adaptive fusion-weight extraction is available.

A clinically validated interpretation or explanation system is not provided.

---

## 35. Future Research Directions

The following are proposed research extensions, not implemented capabilities or guaranteed development commitments.

| Research Direction | Objective |
|---|---|
| Complete multi-seed evaluation | Quantify training variability |
| Complete descriptor ablation | Isolate individual interaction contributions |
| External dataset evaluation | Investigate generalization |
| Patient-level partition auditing | Strengthen independence assumptions |
| Probability recalibration | Improve probability reliability |
| Lightweight fusion variants | Reduce computational overhead |
| Deployment-oriented profiling | Measure realistic runtime characteristics |
| Clinical explanation research | Investigate validated interpretation methods |
| Automated CI workflows | Improve ongoing engineering verification |
| Public reproducibility artifacts | Improve independent experimental replication |

Additional training was not planned at the historical research closeout because of computational constraints.

The items above describe potential directions for future investigation.

---

## 36. Ethical Considerations

Med-AGCNet V2 is an experimental medical image classification research project.

It is not a medical device and has not been clinically validated.

The project must not be used as a substitute for:

- Professional medical diagnosis
- Radiological interpretation
- Clinical assessment
- Medical treatment decisions
- Patient-specific decision support

Benchmark performance does not establish real-world clinical effectiveness.

Responsible future evaluation would require independent clinical validation, dataset governance, appropriate ethical review and assessment of population-level performance differences.

---

## 37. Related Research

The architecture and experimental framework are informed by research in convolutional neural networks, attention mechanisms, contextual representation and medical image benchmarking.

| Research | Authors | Year |
|---|---|---:|
| Deep Residual Learning for Image Recognition | He et al. | 2016 |
| CBAM: Convolutional Block Attention Module | Woo et al. | 2018 |
| GCNet: Non-local Networks Meet Squeeze-Excitation Networks and Beyond | Cao et al. | 2019 |
| Selective Kernel Networks | Li et al. | 2019 |
| EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks | Tan and Le | 2019 |
| Attentional Feature Fusion | Dai et al. | 2021 |
| MedMNIST v2 | Yang et al. | 2023 |

The medical image benchmark used in this project is available through [MedMNIST](https://medmnist.com/).

The related research listed above represents architectural and methodological background.

It does not imply affiliation, endorsement or direct collaboration with the referenced authors.

---

## 38. Citation

If you use this repository or its publicly distributed implementation in research, please reference the repository.

Suggested software citation:

```bibtex
@misc{mahmoudian_medagcnet_v2,
  author       = {Mahmoudian, Amir Mohammad},
  title        = {Med-AGCNet V2: Interaction-Aware Adaptive Context Fusion
                  for Medical Image Classification},
  howpublished = {GitHub repository},
  version      = {2.0.0},
  url          = {https://github.com/mahmmooudian/Med-AGCNet-V2}
}
```

This is a suggested software citation and does not represent a claimed peer-reviewed publication or assigned DOI.

---

## 39. Release History

### v2.0.0 - Research Release

The research release includes:

- Med-AGCNet V2 architecture
- Interaction-Aware Adaptive Fusion Gate
- Adaptive Global Context Blocks
- Centralized model registry
- Baseline architecture implementations
- Controlled ablation configurations
- Modular training and evaluation framework
- Dataset integrity and deduplication procedures
- Formal experimental results
- Statistical and probability calibration analysis
- Computational complexity evaluation
- Research visualization figures

[View Research Release](https://github.com/mahmmooudian/Med-AGCNet-V2/releases/tag/v2.0.0)

---

## 40. Author

### Amir Mohammad Mahmoudian

**AI Developer | Machine Learning Researcher | Computer Science**

Research and engineering interests:

- Artificial Intelligence
- Deep Learning
- Computer Vision
- Medical Image Analysis
- Neural Network Architecture Design
- Applied Machine Learning
- Explainable Artificial Intelligence
- Reproducible Experimental Research

### Professional Links

[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/mahmmooudian)

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://linkedin.com/in/amirmohmmadmahmoudian/)

[![Portfolio](https://img.shields.io/badge/Portfolio-2563EB?style=for-the-badge)](https://mahmmooudian.github.io/)

### Related Project

[Med-AGCNet V1](https://github.com/mahmmooudian/Med-AGCNet)

The previous research implementation provides additional context for the evolution of the Med-AGCNet architecture.

---

## 41. License

The source code is distributed under the MIT License.

See [LICENSE](LICENSE) for the complete license text.

External datasets and third-party dependencies remain subject to their own respective licenses and terms.

---

**Med-AGCNet V2**

*Interaction-Aware Feature Fusion · Modular Deep Learning Engineering · Reproducible Research · Scientific Transparency*
