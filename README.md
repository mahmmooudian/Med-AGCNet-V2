
<div align="center">

# Med-AGCNet V2

### Interaction-Aware Adaptive Context Fusion
### for Medical Image Classification

![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Research](https://img.shields.io/badge/Research-Medical%20AI-00599C?style=for-the-badge)
![CPU](https://img.shields.io/badge/Training-CPU%20Only-64748B?style=for-the-badge)
![Version](https://img.shields.io/badge/Version-2.0.0-2563EB?style=for-the-badge)
![Testing](https://img.shields.io/badge/Testing-Pytest-success?style=for-the-badge)

**A parameter-efficient convolutional research architecture
for interaction-aware multi-branch feature fusion.**

</div>

---

## Overview

Med-AGCNet V2 is a research-oriented deep learning architecture
designed to investigate the effectiveness of interaction-aware
adaptive feature fusion in medical image classification.

The architecture integrates three complementary representations:

- Local spatial features
- Large receptive field features
- Global contextual information

These representations are combined through an
Interaction-Aware Adaptive Fusion Gate (IA-AFG), which explicitly
incorporates pairwise relationships between branch descriptors.

The project includes controlled architectural comparisons,
ablation studies, dataset integrity verification, computational
complexity analysis, calibration analysis, and exploratory
statistical evaluation.

> This project is intended for research and educational purposes.
> It is not a clinically validated diagnostic system.

---

## Research Highlights

| Research Component | Scope |
|---|---:|
| Registered architectures | 20 |
| Preliminary baseline architectures | 8 |
| Preliminary ablation configurations | 14 |
| Completed formal experiments | 12 |
| Final test evaluations | 12 |
| Software testing | Pytest test suite |
| Computational complexity evaluations | 20 |
| Paired statistical tests | 44 |
| Bootstrap resamples per test split | 10,000 |
| Publication figures | 9 |

The original formal study planned 100 experiments across
20 architectures and five random seeds. Due to computational
resource constraints, the formal study was closed after
12 completed experiments using seed 42.

Preliminary and formal experiments are reported separately.

---

## Key Results

### Med-AGCNet V2 — Official Test Set

| Metric | Result |
|---|---:|
| Accuracy | 92.6282% |
| Balanced Accuracy | 90.8547% |
| ROC-AUC | 97.4589% |
| F1-Score | 94.3210% |
| Sensitivity | 97.9487% |
| Specificity | 83.7607% |
| Trainable Parameters | 571,286 |
| Conv/Linear MACs | 20.10 M |
| Profiler-Reported FLOPs | 40.76 M |
| Model State Size | 2.19 MiB |

Evaluation was performed on the official PneumoniaMNIST
64 × 64 test split using a validation-selected checkpoint
and a frozen validation-derived decision threshold.

---

## Architecture

```mermaid
flowchart TD
    A["Input Image: 1 × 64 × 64"] --> B["Convolutional Stem"]
    B --> C["Stage 1: AGCB - 32 Channels"]
    C --> D["Downsampling"]
    D --> E["Stage 2: AGCB - 64 Channels"]
    E --> F["Downsampling"]
    F --> G["Stage 3: AGCB - 128 Channels"]
    G --> H["Downsampling"]
    H --> I["Stage 4: AGCB - 256 Channels"]
    I --> J["Global Average Pooling"]
    J --> K["Dropout"]
    K --> L["Linear Classifier"]
    L --> M["Normal / Pneumonia"]
```

### Adaptive Global Context Block (AGCB)

Each AGCB integrates three parallel feature-processing branches.

```mermaid
flowchart TD
    X["Input Feature Map"] --> L["Local Branch"]
    X --> R["Large Receptive Field Branch"]
    X --> G["Global Context Branch"]

    L --> F["IA-AFG"]
    R --> F
    G --> F

    F --> S["Residual Addition"]
    X --> S
    S --> Y["Output Feature Map"]
```

| Branch | Main Operation |
|---|---|
| Local | 3 × 3 depthwise convolution |
| Large receptive field | 7 × 7 or 9 × 9 depthwise convolution |
| Global context | Spatial attention and channel modulation |
| Fusion | Interaction-aware adaptive weighting |
| Residual | Feature preservation |

### Network Configuration

| Stage | Channels | Spatial Resolution |
|---|---:|---:|
| Input | 1 | 64 × 64 |
| Stem | 32 | 32 × 32 |
| Stage 1 | 32 | 32 × 32 |
| Stage 2 | 64 | 16 × 16 |
| Stage 3 | 128 | 8 × 8 |
| Stage 4 | 256 | 4 × 4 |
| Global Average Pooling | 256 | 1 × 1 |
| Classification Head | 2 | — |

---

## Interaction-Aware Adaptive Fusion Gate

IA-AFG derives compact descriptors from the outputs of
individual branches using global average pooling.

For branch representations F_i and F_j, the interaction
descriptor consists of:

- Cosine similarity
- Element-wise absolute difference
- Element-wise Hadamard product

The interaction descriptor has a dimensionality of 2C + 1,
where C denotes the number of feature channels.

The pairwise descriptors are processed using shared learnable
relation encoders and scoring operations.

The resulting branch scores are normalized using Softmax
across the branch dimension.

The final feature map is constructed as a weighted combination
of branch representations.

$$
z_i = \operatorname{GAP}(F_i)
$$

$$
r_{ij} =
[\operatorname{cos}(z_i,z_j),
|z_i-z_j|,
z_i \odot z_j]
$$

$$
\alpha_i =
\frac{\exp(s_i)}
{\sum_{k=1}^{K}\exp(s_k)}
$$

$$
F_{\mathrm{fused}} =
\sum_{i=1}^{K}\alpha_i F_i
$$

$$
Y = X + F_{\mathrm{fused}}
$$

The scientific contribution investigated in this project is
the explicit use of pairwise branch relationships during
adaptive fusion.

The available evidence does not establish universal
superiority over simpler fusion mechanisms.

---

## Dataset

The primary benchmark is PneumoniaMNIST from MedMNIST+,
using the 64 × 64 grayscale image resolution.

### Dataset Integrity

| Split | Original Samples | Retained Samples |
|---|---:|---:|
| Training | 4,708 | 4,682 |
| Validation | 524 | 524 |
| Official Test | 624 | 624 |
| Deduplicated Test | 624 | 621 |

The dataset integrity investigation identified exact image
duplicates within the training split and exact image overlap
between training and validation.

A total of 26 training samples were removed before formal
training.

After correction:

- Exact training-validation image overlap: 0
- Exact internal training duplicates: 0
- Official test split preserved
- Deduplicated test used for secondary sensitivity analysis

Patient-level separation could not be independently verified.

Raw medical images are not distributed in this repository.

---

## Experimental Protocol

| Configuration | Value |
|---|---|
| Dataset | PneumoniaMNIST |
| Image resolution | 64 × 64 |
| Input channels | 1 |
| Classes | 2 |
| Formal seed | 42 |
| Batch size | 32 |
| Maximum epochs | 50 |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Scheduler | Cosine Annealing |
| Loss function | Cross-Entropy |
| Early stopping patience | 10 |
| Dropout | 0.2 |
| Checkpoint selection | Validation ROC-AUC |
| Threshold selection | Validation Balanced Accuracy |
| Pretrained weights | None |
| Training device | CPU |

Test results were not used for checkpoint selection or
decision-threshold optimization in the V2 formal study.

---

## Ablation Study

| ID | Architecture | Parameters | Test ACC | Test AUC |
|---|---|---:|---:|---:|
| A00 | Simple CNN | 1,174,434 | 90.8654% | 97.5104% |
| A01 | Local Only | 395,394 | 92.9487% | 97.4140% |
| A02 | Without Local | 565,526 | 88.4615% | 97.3636% |
| A03 | Without Large RF | 534,038 | 92.9487% | 97.6277% |
| A04 | Without Global | 525,962 | 91.5064% | 97.9542% |
| A05 | Mean Fusion | 477,006 | 92.3077% | 97.7230% |
| A06 | Sigmoid Fusion | 609,126 | 89.5833% | 96.9855% |
| A07 | Softmax Fusion | 609,126 | 89.4231% | 96.9724% |
| A08 | Without Pairwise | 522,086 | 92.7885% | 97.4781% |
| A09 | Parameter-Matched | 571,286 | 92.9487% | 97.4321% |
| A10 | Without Cosine | 571,286 | 92.7885% | 97.4578% |
| A11 | Without Absolute Difference | 571,286 | — | — |
| A12 | Without Hadamard | 571,286 | — | — |
| A13 | **Med-AGCNet V2** | **571,286** | **92.6282%** | **97.4589%** |

A11 was interrupted during formal training.
A12 was not formally trained.

Both configurations were evaluated during the preliminary
ablation phase, but their preliminary results are not
substituted for missing formal test results.

---

## Baseline Architectures

The research framework includes:

- Simple CNN
- ResNet-18
- EfficientNet-B0
- CBAM-based CNN
- GCNet-based CNN
- SKNet-inspired CNN
- AFF-inspired CNN
- Med-AGCNet V2

CBAM, GCNet, SKNet, and AFF comparisons use adapted
CNN implementations incorporating their respective mechanisms.

All eight architectures were included in preliminary
evaluations and computational complexity analysis.

Only completed formal experiments are included in the
official test comparison.

---

## Computational Complexity

| Architecture | Parameters | MACs | State Size |
|---|---:|---:|---:|
| Simple CNN | 1.174 M | 53.51 M | 4.49 MiB |
| ResNet-18 | 11.171 M | 141.62 M | 42.65 MiB |
| EfficientNet-B0 | 4.010 M | 31.38 M | 15.46 MiB |
| CBAM CNN | 1.186 M | 53.67 M | 4.53 MiB |
| GCNet CNN | 1.186 M | 53.58 M | 4.53 MiB |
| SKNet CNN | 0.488 M | 18.17 M | 1.87 MiB |
| AFF CNN | 0.530 M | 20.26 M | 2.04 MiB |
| **Med-AGCNet V2** | **0.571 M** | **20.10 M** | **2.19 MiB** |

Compared with Simple CNN, Med-AGCNet V2 achieves:

- 51.36% fewer trainable parameters
- 62.44% fewer Conv/Linear MACs
- 1.76 percentage points higher observed test accuracy
- 2.69 percentage points higher observed balanced accuracy

These descriptive improvements do not establish statistical
superiority.

Lower parameter counts and MACs do not necessarily translate
into lower runtime latency.

---

## Statistical Analysis

The exploratory statistical evaluation includes:

- Wilson confidence intervals
- Stratified bootstrap confidence intervals
- Paired bootstrap comparisons
- Exact McNemar tests
- Paired DeLong ROC-AUC comparisons
- Holm multiple-comparison correction

### Confidence Intervals

| Metric | Estimate | 95% Confidence Interval |
|---|---:|---:|
| Accuracy | 92.63% | 90.31–94.43% |
| Balanced Accuracy | 90.85% | 88.38–93.21% |
| ROC-AUC | 97.46% | 96.15–98.54% |
| F1-Score | 94.32% | 92.87–95.75% |
| Sensitivity | 97.95% | 96.01–98.96% |
| Specificity | 83.76% | 78.50–87.93% |

After Holm correction, V2 achieved statistically significant
accuracy improvements over A02, A06, and A07.

No pairwise ROC-AUC comparison remained statistically
significant after multiple-comparison correction.

These analyses quantify image-level test-sample uncertainty,
not variability across independent training seeds.

---

## Calibration Analysis

The research also investigates probability calibration through:

- Brier Score
- Expected Calibration Error (ECE)
- Negative Log-Likelihood
- Reliability diagrams

Med-AGCNet V2 demonstrated strong discrimination but weaker
probability calibration than several simpler configurations.

Calibration remains an important direction for future research.

---

## Research Limitations

- Formal experiments were completed using one training seed.
- The original multi-seed protocol was stopped due to
  computational resource constraints.
- Independent external dataset validation was not completed.
- Patient-level data separation remains unverified.
- Quantitative clinical explainability validation was not
  completed.
- PneumoniaMNIST test data had previously been used in V1 research.
- IA-AFG superiority over simpler fusion mechanisms
  was not conclusively established.
- The architecture has not been clinically validated.

---

## Project Structure

```text
Med-AGCNet-V2/
│
├── configs/
│   ├── default.json
│   └── training_config.py
│
├── datasets/
│   ├── pneumonia.py
│   ├── dataloader.py
│   └── transforms.py
│
├── models/
│   ├── med_agcnet_v2.py
│   ├── agcb.py
│   ├── ia_afg.py
│   ├── global_context.py
│   ├── pairwise_interaction.py
│   ├── registry.py
│   └── ...
│
├── training/
│   ├── pipeline.py
│   ├── engine.py
│   ├── checkpoint.py
│   ├── optimization.py
│   └── early_stopping.py
│
├── evaluation/
│   ├── metrics.py
│   ├── calibration.py
│   └── ...
│
├── experiments/
│   ├── ablation_audit.py
│   ├── baseline_audit.py
│   ├── checkpoint_verification.py
│   ├── clean_training.py
│   ├── complexity_analysis.py
│   ├── dataset_integrity_audit.py
│   ├── deduplication_plan.py
│   ├── final_test_evaluation.py
│   ├── formal_runner.py
│   └── fusion_analysis.py
│
├── explainability/
├── tests/
├── utils/
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

Generated outputs, checkpoints, raw datasets, and virtual
environments are excluded from version control.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/mahmmooudian/Med-AGCNet-V2.git
cd Med-AGCNet-V2
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

The recorded research environment used Python 3.10.11
and CPU-specific PyTorch packages.

Install the compatible CPU builds from the PyTorch wheel index:

```bash
python -m pip install torch==2.14.1+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
```

Then install the remaining recorded dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip check
```

The dependency file preserves the original experimental
environment. Availability of all exact package versions
on other platforms has not been independently verified.

---

## Usage

Inspect the available command-line options:

```bash
python main.py --help
```

Inspect the proposed model:

```bash
python main.py --mode info --model med_agcnet_v2
```

Run the architecture unit tests:

```bash
python -m pytest tests/test_med_agcnet_v2.py -v
```

Run the complete test suite:

```bash
python -m pytest -q
```

Some experiment and integration tests may require local
datasets or previously generated research artifacts.

### Reproducibility

The project contains the original training and evaluation
framework used in the research.

Formal experiments require the verified dataset manifest,
original protocol, dataset fingerprints, and applicable
local artifacts.

Archived experiment plans may contain machine-specific paths.

Consequently, a fresh clone alone is not sufficient to
reproduce every historical experiment or checkpoint.

---

## Related Research

The architecture and evaluation framework are informed by:

- ResNet — He et al., 2016
- CBAM — Woo et al., 2018
- GCNet — Cao et al., 2019
- Selective Kernel Networks — Li et al., 2019
- EfficientNet — Tan and Le, 2019
- Attentional Feature Fusion — Dai et al., 2021
- MedMNIST v2 — Yang et al., 2023
- MedMNIST+

Dataset documentation:

https://medmnist.com/

---

## Author

**Amir Mohammad Mahmoudian**

AI Developer | Machine Learning Researcher

Research interests:

- Deep Learning
- Medical Image Analysis
- Computer Vision
- Neural Network Architecture Design
- Explainable Artificial Intelligence

[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github)](https://github.com/mahmmooudian)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin)](https://linkedin.com/in/amirmohmmadmahmoudian/)
[![Portfolio](https://img.shields.io/badge/Portfolio-2563EB?style=for-the-badge)](https://mahmmooudian.github.io/)

---

<div align="center">

### Med-AGCNet V2

**Research · Reproducibility · Transparency**

Developed for the investigation of adaptive contextual
feature fusion in medical image classification.

</div>

---

## Research Results and Publication Figures

The following figures present the recorded experimental
results and exploratory statistical analyses.

### ROC Curve

![ROC Curve](research/figures/01_roc.png)

### Precision-Recall Curve

![Precision Recall](research/figures/02_precision_recall.png)

### Computational Efficiency

![Parameter Accuracy Tradeoff](research/figures/06_parameter_accuracy_tradeoff.png)

### Statistical Confidence Intervals

![AUC Confidence Intervals](research/figures/04_auc_confidence_intervals.png)

### Paired Statistical Comparisons

![Paired Comparisons](research/figures/05_paired_auc_differences.png)

### Calibration Analysis

![Calibration](research/figures/03_calibration.png)

### Generalization Analysis

![Validation Test Gap](research/figures/07_validation_test_gap.png)

### Adaptive Fusion Behavior - Pilot Study

![Fusion Weights](research/figures/08_pilot_fusion_weights.png)

### Confusion Matrix

![Confusion Matrix](research/figures/09_confusion_matrix.png)

---

## Research Documentation

| Resource | Link |
|---|---|
| Statistical Report | [View Report](research/REPORT.md) |
| Research Directory | [View Documentation](research/README.md) |
| Formal Test Results | [CSV](research/tables/formal_test_results.csv) |
| Formal Validation Results | [CSV](research/tables/formal_validation_results.csv) |
| Architecture Complexity | [CSV](research/tables/architecture_complexity.csv) |
| Confidence Intervals | [CSV](research/tables/confidence_intervals.csv) |
| Paired Statistical Tests | [CSV](research/tables/paired_tests.csv) |
| Calibration Metrics | [CSV](research/tables/calibration_metrics.csv) |
| Research Scope | [JSON](research/study_scope.json) |

The formal experimental scope was reduced after validation
results became available due to computational constraints.
The statistical analyses are exploratory and image-level.

Raw medical images, individual predictions and model
checkpoints are not distributed.

---

## License

This repository is distributed under the
[MIT License](LICENSE).

This license does not override third-party dataset,
software or publication rights.