<a href="https://scanvidence.in/"><img src="https://raw.githubusercontent.com/Scanvidence/Scanvidence/main/logo/logo.jpg" width="140" align="left" /></a>

# Scanvidence

**From brain scan to evidence.** Explainable, uncertainty-aware 3D brain tumor MRI analysis built for fast, offline-capable research and pre-operative triage workflows.

[![Website](https://img.shields.io/badge/Website-scanvidence.in-0B111C)](https://scanvidence.in/)
[![Hugging Face](https://img.shields.io/badge/Weights-SegResNetB0-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/Falcon7211/Scanvidence-SegResNetB0)
[![License](https://img.shields.io/github/license/Scanvidence/Scanvidence)](LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/Scanvidence/Scanvidence/ci.yml?logo=github)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10--3.14-3776AB)](pyproject.toml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

**[Live Showcase](https://scanvidence.in/)** · **[Research Record](https://scanvidence.in/research/)** · **[Benchmarks](https://scanvidence.in/benchmarks.html)** · **[Architecture](ARCHITECTURE.md)** · **[Contributing](CONTRIBUTING.md)** · **[Changelog](CHANGELOG.md)**

> **Research use only — not a clinical diagnosis.** Scanvidence uses approved public benchmark datasets only (`BraTS/BraTS-GLI`, `TCGA-GBM/LGG`, `Figshare`). No real patient data is stored or distributed, and prototype outputs do not assign clinical priority or replace radiologist review.

---

## Why Scanvidence

Getting a brain MRI takes under 20 minutes, yet specialized neuro-oncology review and structured tumor quantification can take weeks. In India, roughly **1.1–1.3 radiologists serve every 100,000 citizens**, with more than **75% concentrated in Tier-1 metros** — leaving district and Tier-2/3 centers without rapid volumetric contouring or transparent decision support.

**Scanvidence** focuses exclusively on **brain tumor (glioma) multi-parametric MRI** (T1, contrast-enhanced T1, T2, and T2-FLAIR) with one composable, reproducible pipeline:

- **Edge-first 3D segmentation:** Compact `SegResNetB0` (1.60M trainable parameters) mapping necrotic core, peritumoral edema, and enhancing tumor without requiring datacenter GPUs.
- **Patient-level evaluation integrity:** Strict patient-level splitting guarantees (`tests/test_data/test_splitting.py`) designed to prevent slice- or scan-level leakage across partitions.
- **Transparent evidence over black boxes:** Radiomic shape/texture analysis, spatial attribution (Grad-CAM / Integrated Gradients), feature attribution (SHAP / LIME), and uncertainty calibration interfaces.
- **Honest exploratory quantum ablation:** Evaluates QUBO-based radiomic feature selection and quantum kernel methods against classical baselines under identical budgets — null or mixed results are published as complete findings.

---

## Platform Overview

```mermaid
flowchart LR
    A["Multi-Parametric MRI<br/>T1 · T1c · T2 · FLAIR"] --> B["Patient-Level Splitting<br/>Zero Cross-Split Leakage"]
    B --> C["Preprocessing<br/>Skull Strip · Normalize · Register"]
    C --> D["3D Segmentation<br/>SegResNetB0 (1.60M)"]
    C --> E["2D Classification<br/>ResNet · DenseNet · ViT"]
    D --> F["IBSI Radiomics<br/>Shape · Intensity · Texture"]
    F --> G["Feature Selection<br/>Classical vs. QUBO (H3)"]
    D --> H["XAI & Calibration<br/>Grad-CAM · SHAP · Uncertainty"]
    E --> H
    G -.-> H
    H --> I["BrainTumorTask API<br/>FastAPI · Research Workbench"]

    classDef stretch stroke-dasharray: 5 5, fill:#f4f4f4, stroke:#666, stroke-width:2px;
    class G stretch;
```

| Module | Path | Purpose |
|---|---|---|
| **Task API** | [`scanvidence/tasks/`](scanvidence/tasks/) | `BrainTumorTask` orchestrator wiring preprocess → model → calibrate → explain → evaluate. |
| **Data & Splitting** | [`scanvidence/data/`](scanvidence/data/) | NIfTI/DICOM loaders, `BraTSDataset` adapter, and safety-critical [`splitting.py`](scanvidence/data/splitting.py). |
| **Preprocessing** | [`scanvidence/preprocessing/`](scanvidence/preprocessing/) | Skull stripping, intensity normalization, registration, and composable `Pipeline`. |
| **Models** | [`scanvidence/models/`](scanvidence/models/) | `SegResNetB0`, `TumorSegmentor`, `TumorClassifier`, and shared CNN backbones. |
| **Training** | [`scanvidence/training/`](scanvidence/training/) | Patch dataset, compound Dice+CE loss, ET/TC/WT metrics, trainer, and CLI. |
| **Radiomics** | [`scanvidence/radiomics/`](scanvidence/radiomics/) | Optional PyRadiomics feature extraction (first-order, shape, GLCM, GLRLM, GLSZM, GLDM). |
| **XAI & Calibration** | [`scanvidence/xai/`](scanvidence/xai/), [`scanvidence/calibration/`](scanvidence/calibration/) | Grad-CAM, SHAP, LIME, temperature scaling, and MC-Dropout interfaces. |
| **Quantum (H3)** | [`scanvidence/quantum/`](scanvidence/quantum/) | Optional QUBO feature-selection ablation vs. LASSO, RFE, MI, GA, and SA. |
| **Evaluation** | [`scanvidence/evaluation/`](scanvidence/evaluation/) | Bootstrap CIs, DeLong, McNemar, Wilcoxon signed-rank, and Holm correction. |
| **API & Workbench** | [`scanvidence/api/`](scanvidence/api/), [`web/`](web/) | FastAPI REST API (`POST /api/v1/detect/brain_tumor`) and static showcase powering [scanvidence.in](https://scanvidence.in/). |

---

## Recorded Experiments & Open Artifacts

Metrics below mirror [scanvidence.in/research/](https://scanvidence.in/research/) and highlight open provenance checks transparently:

| Artifact | Result | Notes |
|---|---|---|
| **SegResNetB0 (`BraTS-GLI`)** | `1.60M` params · `10/10` ONNX parity | Open weights on [Hugging Face](https://huggingface.co/Falcon7211/Scanvidence-SegResNetB0). |
| **Segmentation Dice** | Model card: `0.8953` best patch · `0.8792` mean full-volume (125 cases) | Local [`eval-b0-frozen-val`](runs/eval-b0-frozen-val/summary.json) reports lower regional Dice without a split hash, and [`full-b0-seed17`](runs/full-b0-seed17) peaked at `0.7926` mean patch Dice — a reconciled split-hash audit is tracked next. |
| **QUBO Feature Selection** | Exact solver: `9 / 20` · `ibm_fez` log: `13 / 20` | Exploratory run comparing relevance/redundancy pruning ([`scripts/feature_selection_qubo.py`](scripts/feature_selection_qubo.py)). |
| **9-Qubit QSVM (MGMT)** | 5-fold CV AUC: `0.5420` (95% CI `0.4896–0.5925`) · Val AUC: `0.4725` | Classical RBF: `0.4746` CV / `0.4211` val; Linear: `0.4611` CV / `0.4710` val ([`scripts/quantum_kernel_classifier.py`](scripts/quantum_kernel_classifier.py)). Kept strictly as an open research question. |

### Pre-Specified Hypotheses

| ID | Focus | Decision Rule |
|---|---|---|
| **H1a** | Classification non-inferiority (calibrated vs. uncalibrated) | One-sided α = 0.025; paired 97.5% bootstrap bound on ΔAUC, margin −0.02 |
| **H1b** | Segmentation non-inferiority (explanation-ready vs. nnU-Net) | Paired 97.5% bootstrap bound on ΔDice, margin 0.02 |
| **H2a** | Spatial explanation validity (Grad-CAM / IG) | Heatmap–mask IoU, pointing-game accuracy, false-focus rate vs. shuffled baseline |
| **H2b** | Feature-attribution validity (SHAP) | Top-k ablation faithfulness and bootstrap rank stability |
| **H3** | Quantum (QUBO) vs. classical feature selection (≤ 50 features) | Mean pairwise Jaccard stability + downstream metric; null results reported honestly |

---

## Quickstart

Requires **Python ≥ 3.10** (CI tests 3.10–3.14). Optional extras: `radiomics`, `quantum`, `segmentation`, `demo`, `api`, `tracking`, `docs`.

> **Note:** `pyradiomics` ships no wheels for Python ≥ 3.10, so it is isolated in the `radiomics` extra and requires a source build (numpy + C/C++ compiler).

```bash
pip install -e ".[dev]"
pre-commit install
pytest -m "not slow and not gpu"
```

### Run a brain tumor task

```python
from scanvidence.tasks import BrainTumorTask

task = BrainTumorTask.from_config("configs/brain_tumor.yaml")
result = task.run(scan_path="patient_001.nii.gz")

result.prediction
result.confidence
result.uncertainty
result.explanations
```

### Patient-level data splitting

```python
from scanvidence.data.splitting import patient_level_split

train, val, test = patient_level_split(records, ratios=(0.7, 0.15, 0.15), seed=42)
# Enforces zero cross-partition patient overlap.
```

### CLI & Docker

```bash
python -m scanvidence detect --task brain_tumor \
  --config configs/brain_tumor.yaml --scan patient_001.nii.gz
```

```bash
docker build -t scanvidence .
docker run --gpus all \
  -v "$(pwd)/outputs:/app/outputs" \
  -v "$(pwd)/data:/data" \
  scanvidence detect --task brain_tumor \
  --config configs/brain_tumor.yaml --scan /data/patient_001.nii.gz
```

---

## Team

Built by the **Scanvidence** team at Integral University, Lucknow (supervised by **Dr. Roshan Jahan**):

| Member | Role | GitHub |
|---|---|---|
| **Anas Khalid** | **Project Lead** | [@Gitanaskhan26](https://github.com/Gitanaskhan26) |
| **Reem Hamraz** | Core Contributor | [@ReemHamraz](https://github.com/ReemHamraz) |
| **Ali Hasan** | Core Contributor | *Add GitHub handle* |
| **Ahmad Rahman** | Core Contributor | *Add GitHub handle* |
| **Abdul Malik** | Core Contributor | *Add GitHub handle* |
| **Maaz Siddqui** | Core Contributor | *Add GitHub handle* |

---

## Contributing & Links

See [DEVELOPMENT.md](DEVELOPMENT.md) (primary engineering reference) and [CONTRIBUTING.md](CONTRIBUTING.md) before opening a PR. Keep [`tests/test_data/test_splitting.py`](tests/test_data/test_splitting.py) green — it may never be skipped, weakened, or marked `xfail`.

- **Website:** [scanvidence.in](https://scanvidence.in/)
- **Open Weights:** [huggingface.co/Falcon7211/Scanvidence-SegResNetB0](https://huggingface.co/Falcon7211/Scanvidence-SegResNetB0)
- **Architecture:** [ARCHITECTURE.md](ARCHITECTURE.md)
- **Bibliography:** [docs/references.bib](docs/references.bib)
- **Config:** [configs/brain_tumor.yaml](configs/brain_tumor.yaml)
- **Issues & PRs:** [GitHub Issues](https://github.com/Scanvidence/Scanvidence/issues)
