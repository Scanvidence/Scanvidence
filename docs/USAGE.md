# Scanvidence Usage Guide

> **Research use only — not a clinical diagnosis.** Scanvidence is a research platform for explainable, uncertainty-aware 3D **brain tumor (glioma) multi-parametric MRI** analysis (T1n, T1c, T2w, T2-FLAIR) built around pre-specified hypotheses (**H1a–H3**), locked patient-level partitions, and honest reporting of null or mixed results. It uses approved public benchmark datasets only (`BraTS/BraTS-GLI`, `TCGA-GBM/LGG`, `Figshare/Cheng`, optional `BraTS-PEDs`). Prototype outputs must never be used for clinical diagnosis, triage, treatment planning, or regulatory SaMD claims.
>
> **Scope notice:** Scanvidence is strictly **brain-tumor-only**. The Alzheimer's track (`AlzheimersTask`, `AlzheimersClassifier`, `OASISDataset`, `ADNIDataset`, `configs/alzheimers.yaml`) was removed in PR #3.

---

## Contents

1. [Repository State & Reader Routing](#1-repository-state--reader-routing)
2. [Scientific Context, Literature & Statistical Power](#2-scientific-context-literature--statistical-power)
3. [Architecture, Module Imports & Implementation Status](#3-architecture-module-imports--implementation-status)
4. [Installation, Extras & Hardware Profiles](#4-installation-extras--hardware-profiles)
5. [Data Governance, Frozen Manifests & Provenance Audit](#5-data-governance-frozen-manifests--provenance-audit)
6. [Real-World Workflow Playbooks](#6-real-world-workflow-playbooks)
   - [6.1 Scenario A — Train `B0` / `B0+` on `split_v2.json`](#61-scenario-a--train-b0--b0-on-split_v2json)
   - [6.2 Scenario B — Full-Volume 3D Sliding-Window Inference](#62-scenario-b--full-volume-3d-sliding-window-inference)
   - [6.3 Scenario C — Calibration, Honest Uncertainty, Conformal Risk Control & OOD Gating](#63-scenario-c--calibration-honest-uncertainty-conformal-risk-control--ood-gating)
   - [6.4 Scenario D — Evaluation Metrics, Statistical Tests & Non-Inferiority Power](#64-scenario-d--evaluation-metrics-statistical-tests--non-inferiority-power)
   - [6.5 Scenario E — 3D Grad-CAM Spatial Explainability](#65-scenario-e--3d-grad-cam-spatial-explainability)
   - [6.6 Scenario F — Quantum vs. Classical Feature Selection (H3), QSVM & Dequantization](#66-scenario-f--quantum-vs-classical-feature-selection-h3-qsvm--dequantization)
   - [6.7 Scenario G — Robustness Stress Testing, Baseline Reconciliation & `SymModCBNet`](#67-scenario-g--robustness-stress-testing-baseline-reconciliation--symmodcbnet)
   - [6.8 Scenario H — `BrainTumorTask`, CLI, FastAPI & Local Research Workstation](#68-scenario-h--braintumortask-cli-fastapi--local-research-workstation)
   - [6.9 Scenario I — Edge Export (ONNX / Core ML)](#69-scenario-i--edge-export-onnx--core-ml)
7. [Known Bugs, Runtime Gotchas & Quarantined Scripts/Docs](#7-known-bugs-runtime-gotchas--quarantined-scriptsdocs)
8. [Contributor Workflow & CI Verification](#8-contributor-workflow--ci-verification)
9. [References & Regulatory Identifiers](#9-references--regulatory-identifiers)

---

## 1. Repository State & Reader Routing

### Baseline & merged PR map

This guide targets **`origin/main` commit `2509123`** (PRs **#3–#18** all merged):

| Branch / PR | Merge Commit | Status | What It Adds |
|---|---|---|---|
| `origin/main` (PRs #3–#14) | `a465450` | **Merged** | Brain-tumor-only repo, `canonical_patient_id` splitting, `split_v2.json`, Phase 0 training/QUBO/XAI fixes, local server security & `--demo-mode` honesty, CI hardening, evaluation/provenance suite, calibration/UQ/CRC/OOD suite, 3D sliding-window inference & `RegionSegmentationLoss` |
| PR #15 (`feat/phase1-robustness-and-reconcile`) | `ab85cc0` | **Merged** | `scanvidence/robustness/` (13-corruption S1–S5 MRI stress suite) and `scripts/reconcile_baselines.py` |
| PR #16 (`feat/phase1-b0plus-splitv2-cli`) | `2bacbb1` | **Merged** | `--split-manifest`, `--cache-dir`, `--loss region_bce_dice` CLI flags, `SegmentationTrainer` region-loss validation, `configs/b0_plus.yaml` |
| PR #17 (`feat/phase2-symmod-cbnet-and-h3-audit`) | `dabda9c` | **Merged** | `SymModCBNet` (`2,232,326` params, `ModSpecStem`, `BiSymMFABlock`, `aux_sdf`) and import-only `scripts/dequantize_qsvm_audit.py` |
| PR #18 (`fix/pre-b0plus-runtime-traps`) | `2509123` | **Merged** | Fixes `cli.py overfit` loss/epoch/lr/`cache_dir`, `SegmentationTrainer` resume `best_dice`, `Normalizer("zscore")` background masking, `MCDropout(mode="sigmoid")`, `BrainTumorTask` 3-class loading/entropy/exception logging, and honest `server.py` `/api/health` |

> **Governance note:** `DEVELOPMENT.md` is the canonical contributor reference. Where older repository files (`ARCHITECTURE.md`, `CHANGELOG.md`, `scanvidence/README.md`, `scanvidence/models/backbone/README.md`, `configs/brain_tumor.yaml`) disagree with the source code on `origin/main`, **this guide follows the verified source code and flags the drift in [Section 7](#7-known-bugs-runtime-gotchas--quarantined-scriptsdocs)**.

### Start here by role

| Persona | Primary Needs | Recommended Sections |
|---|---|---|
| **Research Scientist / PI** | Hypothesis testing, zero-leakage protocols, reporting standards, power limits, honest negative results | [§2](#2-scientific-context-literature--statistical-power), [§5](#5-data-governance-frozen-manifests--provenance-audit), [§6.3](#63-scenario-c--calibration-honest-uncertainty-conformal-risk-control--ood-gating), [§6.4](#64-scenario-d--evaluation-metrics-statistical-tests--non-inferiority-power), [§6.6](#66-scenario-f--quantum-vs-classical-feature-selection-h3-qsvm--dequantization) |
| **ML / Python Developer** | Exact imports, runnable training/inference loops, stub boundaries, bug workarounds, CI rules | [§3](#3-architecture-module-imports--implementation-status), [§4](#4-installation-extras--hardware-profiles), [§6.1–6.2](#61-scenario-a--train-b0--b0-on-split_v2json), [§6.5](#65-scenario-e--3d-grad-cam-spatial-explainability), [§7](#7-known-bugs-runtime-gotchas--quarantined-scriptsdocs), [§8](#8-contributor-workflow--ci-verification) |
| **Neuro-Oncology Research Collaborator** | BraTS label semantics, post-treatment caveats, honest uncertainty & OOD abstention, RANO 2.0 / AI-RANO alignment | [§2](#2-scientific-context-literature--statistical-power), [§5](#5-data-governance-frozen-manifests--provenance-audit), [§6.3](#63-scenario-c--calibration-honest-uncertainty-conformal-risk-control--ood-gating), [§6.8](#68-scenario-h--braintumortask-cli-fastapi--local-research-workstation) |
| **Quantum / H3 Researcher** | QUBO formulation, `QSVMClassifier`, IBM Quantum evidence, exact $O(n)$ classical dequantization | [§6.6](#66-scenario-f--quantum-vs-classical-feature-selection-h3-qsvm--dequantization), [§7](#7-known-bugs-runtime-gotchas--quarantined-scriptsdocs) |
| **Reviewer / Reproducibility Auditor** | Quarantined legacy scores, manifest SHA-256 checks, fabricated script warnings, regulatory timelines | [§5](#5-data-governance-frozen-manifests--provenance-audit), [§6.7](#67-scenario-g--robustness-stress-testing-baseline-reconciliation--symmodcbnet), [§7](#7-known-bugs-runtime-gotchas--quarantined-scriptsdocs), [§9](#9-references--regulatory-identifiers) |

---

## 2. Scientific Context, Literature & Statistical Power

Scanvidence is designed to answer pre-specified hypotheses honestly rather than maximize leaderboard scores. Key design choices trace directly to peer-reviewed literature and reporting guidelines:

- **Benchmarks & segmentation baselines:** `BraTS` (`menze_2015`, `baid_2021`), `TCGA-GBM/LGG` (`bakas_2017`), `Figshare/Cheng` (`cheng_2016`), and population-generalizability context from `BraTS-Africa` (`10.1148/ryai.240528`). Compact `SegResNetB0` and region-based `B0+` (`ET`, `TC`, `WT` sigmoid BCE + Dice) follow the shift toward direct nested-region optimization used by modern 3D medical segmentation pipelines such as `nnU-Net` (`isensee_2021`), `Swin UNETR` (`hatamizadeh_2022`), and `Auto3DSeg SegResNetDS` (`arXiv:2510.25058`). Representation-learning context for low-data neuro-oncology tasks includes `BrainIAC` (`10.1038/s41593-026-02202-6`).
- **Reporting & neuro-oncology standards:** Metric selection aligns with **Metrics Reloaded** (`10.1038/s41592-023-02151-z`), response assessment context with **RANO 2.0** (`10.1200/JCO.23.01059`) and **AI-RANO Parts 1–2** (`10.1016/S1470-2045(24)00316-4`, `10.1016/S1470-2045(24)00315-2`), and study reporting with **TRIPOD+AI** (`10.1136/bmj-2023-078378`), **STARD-AI** (`10.1038/s41591-025-03953-8`), **PROBAST+AI** (`10.1136/bmj-2024-082505`), **FUTURE-AI** (`10.1136/bmj-2024-081554`), and **CLAIM 2024** (`10.1148/ryai.240300`).
- **Calibration, conformal risk & OOD:** Post-hoc temperature scaling (`guo_2017`), MC-Dropout epistemic decomposition (`gal_ghahramani_2016`, `kendall_gal_2017`), finite-sample **Conformal Risk Control** (Angelopoulos et al., ICLR 2024), covariate-shift motivation from **Weighted Conformal Prediction** (Tibshirani et al., NeurIPS 2019; not yet implemented in Scanvidence), and **Energy-based OOD** scoring (Liu et al., NeurIPS 2020).
- **XAI & statistics:** 3D Grad-CAM (`selvaraju_2017`), pointing-game localization (`zhang_2016`), SHAP (`lundberg_lee_2017`), LIME (`ribeiro_2016`), bootstrap CIs (`efron_1979`), DeLong test (`delong_1988`) with the fast implementation of Sun & Xu (2014, `10.1109/LSP.2014.2337313`), and McNemar's test (`dietterich_1998`).
- **Quantum ML caveats (H3):** QUBO formulations follow `lucas_2014`, `glover_2019`, and `date_potok_2018`. Quantum kernel evaluation must account for **exponential concentration in quantum kernel methods** (Thanasilp et al., *Nature Communications* 2024, `10.1038/s41467-024-49287-w`) and classical dequantization. Fixed-schedule QAOA benchmarking context includes **Linear-Ramp QAOA** (`10.1038/s41534-025-01082-1`).
- **Governance & regulatory horizon (context for non-clinical research scoping):** ICMR guidelines (`icmr_2017`, `icmr_2023`), India's `DPDP Act 2023` (`dpdp_2023`) and **DPDP Rules, 2025 (`G.S.R. 846(E)`)** (core compliance / Phase 3 enforcement: **May 13, 2027**), **CDSCO Final Guidance Document on Medical Device Software (`CDSCO/MD/GD/MDSW/01/2026`, issued July 21, 2026)**, and the **EU AI Act Digital Omnibus (`Regulation (EU) 2026/1744`)** (Annex III standalone high-risk: **December 2, 2027**; Annex I product-embedded high-risk: **August 2, 2028**). Scanvidence is **not** certified or submitted under any of these medical-device frameworks.

### Pre-specified hypotheses

| ID | Focus | Decision Rule |
|---|---|---|
| **H1a** | Classification non-inferiority (calibrated vs. uncalibrated) | One-sided $\alpha = 0.025$; paired 97.5% bootstrap lower bound on $\Delta\text{AUC} > -0.02$ |
| **H1b** | Segmentation non-inferiority (explanation-ready vs. nnU-Net) | Paired 97.5% bootstrap lower bound on $\Delta\text{Dice} > -0.02$ |
| **H2a** | Spatial explanation validity (Grad-CAM / IG) | Heatmap–mask IoU, pointing-game accuracy, false-focus rate vs. shuffled baseline |
| **H2b** | Feature-attribution validity (SHAP) | Top-$k$ ablation faithfulness and bootstrap rank stability |
| **H3** | Quantum (QUBO) vs. classical feature selection ($\le 50$ features) | Mean pairwise Jaccard stability + downstream metric; null/mixed results reported honestly |

### Verified statistical power realities on `split_v2.json`

Before launching any non-inferiority (NI) claim, check whether the locked test split actually has power to support $\delta = 0.02$, one-sided $\alpha = 0.025$, $80\%$ power (verified numerically in [Section 6.4](#64-scenario-d--evaluation-metrics-statistical-tests--non-inferiority-power)):

1. **Segmentation NI (H1b, $n = 170$ unique base test patients):**
   - Maximum allowable paired-difference SD is $\text{sd}_{\text{diff,max}} = \frac{0.02\sqrt{170}}{z_{0.975} + z_{0.80}} = 0.093079$.
   - Assuming equal per-model SDs from the legacy `eval-b0-frozen-val` summary (`WT=0.135`, `TC=0.2214`, `ET=0.2538`), the minimum required paired correlation $\rho_{\min} = 1 - \frac{\text{sd}_{\text{diff,max}}^2}{2\,\text{SD}^2}$ is:
     - **WT:** $\rho_{\min} = 0.7623$
     - **TC:** $\rho_{\min} = 0.9116$
     - **ET:** $\rho_{\min} = 0.9328$
   - *Implication:* H1b on ET/TC is only powered if the two models agree very tightly across patients; otherwise report estimation CIs rather than binary NI pass/fail.
2. **MGMT AUROC NI (H1a, approximate labeled test subset $N \approx 85$, $\text{AUC}=0.55$, $\rho=0.50$, $\delta=0.02$):**
   - Using Hanley–McNeil balanced variance (`n1=42, n0=43` or `42.5/42.5`), analytical power is only **5.04%** (minimum detectable effect **MDE = 0.1755** for `42/43`, **0.1754** for `42.5/42.5`).
   - Reaching 80% power at fixed asymptotic `sd_diff` would require **$n \approx 6{,}538\text{–}6{,}544$** labeled patients (`42.5/42.5` vs. `42/43` rounding) — far larger than BraTS MGMT.
   - *Implication:* Treat MGMT classification experiments on BraTS as **exploratory / feasibility benchmarks**, never confirmatory NI tests.

---

## 3. Architecture, Module Imports & Implementation Status

```mermaid
flowchart LR
    A["BraTS NIfTI / DICOM<br/>T1n · T1c · T2w · T2-FLAIR"] --> B["splitting.py<br/>canonical_patient_id<br/>split_v2.json (0 overlap)"]
    B --> C["BraTSPatchDataset<br/>96³ · nonzero z-score<br/>optional .npy cache"]
    C --> D["SegResNetB0<br/>B0 (4-ch softmax, 1,599,420)<br/>B0+ (3-ch sigmoid, 1,599,403)"]
    D --> E["SlidingWindow<br/>Gaussian blend · flip TTA<br/>ET min-voxel filter"]
    E --> F["Calibration & UQ<br/>TemperatureScaling · CRC<br/>OODGate · MCDropout*"]
    E --> G["GradCAM 3D<br/>(SHAP/LIME stubs)"]
    E --> H["SegmentationMetrics<br/>Dice · HD95 · NSD · cm³"]
    F --> I["StatisticalTests & Provenance<br/>DeLong · McNemar · Wilcoxon<br/>Holm · NI Bootstrap · SHA-256"]
    H --> I
    G --> I
    J["Cached Radiomics (v3.0.1)<br/>PyRadiomicsExtractor = stub"] --> K["QUBOSelector / Classical<br/>QSVMClassifier (H3)"]
    K --> I
    classDef stub stroke-dasharray: 5 5;
    class J stub;
```

### Canonical imports & implementation matrix

Symbols marked **`†`** are **not re-exported** in their subpackage `__init__.py` and must be imported from the submodule directly.

| Stage | Import Statement | Status on `origin/main` | Notes |
|---|---|---|---|
| **Splitting** | `from scanvidence.data import patient_level_split, assert_no_leakage, canonical_patient_id` | **Real** | Safety-critical; strips `-000`/`-001` longitudinal suffixes |
| **Loaders** | `from scanvidence.data.NIfTILoader import NIfTILoader` **`†`** | **Real** | Applies `nib.as_closest_canonical()` (RAS) |
| **Loaders** | `from scanvidence.data.DICOMLoader import DICOMLoader` **`†`** | **Real** | Uses `SimpleITK.ImageSeriesReader` |
| **Datasets** | `from scanvidence.data.datasets import BraTSDataset` **`†`** | **Real (gotchas)** | Only `BraTSDataset` exists (no `TCGA`/`Figshare`/`BraTS-PEDs` adapters yet). Suffixes: `t1n`/`t1`, `t1c`/`t1ce`, `t2w`/`t2`, `t2f`/`flair`/`t2-flair`, `seg`/`mask`. Pass `track="MET"` for metastases (not `"METS"`, Bug #15). `load_case()` skips `as_closest_canonical()` |
| **Label QA** | `from scanvidence.preprocessing import BRATS_LABELS, validate_brats_labels, collapse_to_binary, get_tumor_regions` | **Real** | BraTS 2023 `{0,1,2,3}`; `allow_resection_cavity=True` admits `4` |
| **Post-tx Labels** | `from scanvidence.preprocessing.LabelUnifier import BRATS_2024_POST_TX_LABELS, VALID_LABELS, POST_TX_VALID_LABELS` **`†`** | **Real** | Never blindly remap label 4 → 3 on post-tx cohorts |
| **Preprocessing** | `from scanvidence.preprocessing import Pipeline, BiasFieldCorrection, Normalizer, SkullStripper, Registration` | **Partial / Stub** | `BiasFieldCorrection` (SimpleITK N4ITK) is **real**; `Normalizer("zscore")` preserves background/non-positive voxels since PR #18 (`2509123`); `Normalizer("nyul")` raises `NotImplementedError`; `SkullStripper` and `Registration` are **stubs** |
| **Models (3D real)** | `from scanvidence.models import SegResNetB0, B1Segmentor` | **Real** | `SegResNetB0()` = `1,599,420`; `(num_classes=3, dropout=0.1)` = `1,599,403`; `B1Segmentor()` = `2,136,628`. Spatial dims must be divisible by `2 ** len(widths) = 16` |
| **Models (stubs)** | `from scanvidence.models import TumorClassifier, TumorSegmentor` | **Stub** | `build()` is `pass` in both wrappers (`TumorClassifier` validates `num_classes=3` glioma/meningioma/metastasis; `TumorSegmentor` awaits nnU-Net integration) |
| **Training** | `from scanvidence.training import BraTSPatchDataset, SegmentationLoss, RegionSegmentationLoss, SegmentationTrainer, regional_dice, mean_regional_dice` | **Real** | PR #16 + #18 merged: supports `--split-manifest`, `--cache-dir`, `--loss region_bce_dice` (including `overfit`), sigmoid `_validate()`, `"scheduler"` checkpoints, and preserved `best_val_dice` on resume |
| **Region Order** | `from scanvidence.training.Metrics import REGION_ORDER` **`†`** | **Real** | `('ET', 'TC', 'WT')` |
| **Checkpoints** | `from scanvidence.utils.checkpoints import save_checkpoint, load_checkpoint` **`†`** | **Real** | `load_checkpoint` uses `weights_only=False` |
| **Inference** | `from scanvidence.inference import SlidingWindow, sliding_window_predict, gaussian_importance_map_3d, postprocess_et_threshold` | **Real** | Supports `mode="softmax"` (B0) and `mode="sigmoid"` (B0+) |
| **Calibration / UQ** | `from scanvidence.calibration import TemperatureScaling, MCDropout, ConformalRiskControl, OODGate, binary_uncertainty_summary, free_energy_score, has_active_dropout, enable_dropout_only` | **Real (gotchas)** | `MCDropout(..., mode="sigmoid")` added in PR #18 (`2509123`) for `B0+`; `OODGate` still ignores `metadata` (Bug #11) |
| **Evaluation** | `from scanvidence.evaluation import SegmentationMetrics, ClassificationMetrics, StatisticalTests, expected_calibration_error, brier_skill_score, bootstrap_ci, delong_roc_test, mcnemar_test, wilcoxon_paired_test, holm_bonferroni, paired_bootstrap_ni, non_inferiority_power, hd95, normalized_surface_dice, volume_metrics, file_sha256, build_provenance_record, reconcile_run_summaries` | **Real** | Complete metrics, stats, power, and SHA-256 provenance suite |
| **Radiomics** | `from scanvidence.radiomics import PyRadiomicsExtractor` | **Stub** | `extract()` returns `{}`; offline extraction lived in `scripts/extract_radiomics.py` |
| **XAI** | `from scanvidence.xai import GradCAM, SHAPExplainer, LIMEExplainer` | **Partial** | `GradCAM` is real (see Bug #14); `SHAPExplainer` and `LIMEExplainer` are stubs returning `{"heatmap": None, "metrics": {}}` |
| **Quantum (H3)** | `from scanvidence.quantum import QUBOSelector, QSVMClassifier, LassoSelector, RFESelector, MutualInfoSelector, MRMRSelector` | **Real (gotchas)** | `QUBOSelector` silently falls back to SA for `"qiskit"`/`"pennylane"`/`"dwave"` (Bug #12) |
| **Task / API** | `from scanvidence.tasks import BrainTumorTask` and `from scanvidence.api import create_app` | **Real (gotchas)** | PR #18 added `num_classes`/`dropout`/`widths` forwarding, `.nii.gz` stripping, `binary_uncertainty_summary`, explicit `biomarker_source`, and warning logs; remaining wiring gaps in Bug #6 & API caveats in Bug #13 |
| **Robustness** | `from scanvidence.robustness import CorruptionSuite, CORRUPTION_NAMES, apply_corruption` | **Real** (PR #15) | 13 corruptions, severities `1..5` |
| **Prototype Arch** | `from scanvidence.models import SymModCBNet` | **Real** (PR #17) | `2,232,326` params; 3 downsamples (`stride=8`); does **not** inherit `BaseModel` |

---

## 4. Installation, Extras & Hardware Profiles

Requires **Python 3.10–3.14** (tested in CI across the matrix). Core dependencies are kept light; heavy or fragile packages live in optional extras defined in `pyproject.toml`:

```bash
# Core + developer/test tooling (FastAPI, httpx, pytest, ruff, mypy, pre-commit)
pip install -e ".[dev]"
pre-commit install

# Optional extras — install only what your workflow needs
pip install -e ".[api]"            # fastapi, uvicorn
pip install -e ".[quantum]"        # qiskit>=1.0, dwave-ocean-sdk>=6.0, pennylane>=0.35
pip install -e ".[segmentation]"   # nnunetv2>=2.2
pip install -e ".[tracking]"       # wandb>=0.16, mlflow>=2.11
pip install -e ".[demo]"           # streamlit>=1.32
pip install -e ".[docs]"           # sphinx, furo, myst-parser
pip install -e ".[radiomics]"      # pyradiomics>=3.0 (no wheels for Python >= 3.10!)
```

### Environment & hardware notes

- **`pyradiomics` extra:** Ships no wheels for Python ≥ 3.10. Build from source in a dedicated **conda-forge Python 3.10** environment with a C/C++ compiler (`numpy 1.26.4` matches the existing `cache/radiomics_gt_meta.json`: `radiomics v3.0.1`, `simpleitk 2.5.6`, `numpy 1.26.4`).
- **Dataset root:** Export `BRATS_DATA_ROOT` (never commit raw scans or derivatives; `.gitignore` excludes `data/raw/`, `data/processed/`, `*.nii*`, `*.dcm`, `*.mha`).
- **Multi-worktree editable installs:** If you already ran `pip install -e .` in another checkout or worktree, `python` may silently import that older checkout. Verify with `python -c "import scanvidence; print(scanvidence.__file__)"` or prefix commands with `PYTHONPATH="$PWD"`.
- **macOS Conda OpenMP conflict:** If importing both `torch` and `scipy`/`sklearn` aborts with `OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib already initialized`, prefix the command with `KMP_DUPLICATE_LIB_OK=TRUE` (or isolate environments). Do not treat that workaround as safe for production numerical code.
- **Hardware profiles:**
  - **Lab GPU (`NVIDIA T1000 8GB`, compute capability `7.5`, Turing, no tensor cores):** Verified in `runs/full-b0-seed17/run.json`. At `batch_size=1` and `96³` patches, AMP saves VRAM headroom rather than providing tensor-core acceleration; `SegmentationTrainer` explicitly sets `allow_tf32 = False`. Pass `--no-amp` for strict FP32 determinism or `--max-mem-fraction 0.8` to cap VRAM.
  - **Apple Silicon (MPS) / CPU workstations:** Use small synthetic volumes (`16³` or `32³`) for unit tests and API verification. CI runners have no GPU.
- **Docker:** `Dockerfile` uses `pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime`, runs as non-root `appuser` (UID `1000`), and installs `.[segmentation,tracking]`. **Known bug:** its `CMD ["python", "-m", "scanvidence"]` omits the required `detect` subcommand, so always pass `detect --task brain_tumor --config ... --scan ...` explicitly (see [Section 7](#7-known-bugs-runtime-gotchas--quarantined-scriptsdocs)).

---

## 5. Data Governance, Frozen Manifests & Provenance Audit

### Frozen split manifests (`data/manifests/`)

All three tracked manifest files have verified matching `.sha256` sidecars (`split_v1.sha256`, `split_v2.sha256`, `mgmt_labels_v1.csv.sha256`). See `data/manifests/PROVENANCE_NOTES.md` for longitudinal provenance notes.

| Manifest | SHA-256 | Scans (`train/val/cal/test`) | Unique Base Patients (`train/val/cal/test`) | Cross-Partition Overlap | Status |
|---|---|---|---|---|---|
| `data/manifests/split_v2.json` | `faafe7b960d1ace8b76680f2b883c1d826b36287248aee31f278217b0cebe339` | `1,251` (`879/123/62/187`) | `1,133` (`793/113/57/170`) | **`0`** (`grouping="canonical_patient_id"`, `seed=17`) | **Approved for all future runs** |
| `data/manifests/split_v1.json` | `0226290d86131f1348b50c1164fc5e3fdadfae15a7084c5213d4e12506cf7a1c` | `1,251` (`875/125/63/188`) | `1,133` (`813/122/62/185`) | **`49 / 118` (41.5%)** leaked pairs | **Quarantined — historical record only** |

Exact cross-partition longitudinal leaks in quarantined `split_v1.json`:
- `train ↔ test`: **18**
- `train ↔ val`: **15**
- `train ↔ calibration`: **10**
- `calibration ↔ test`: **3**
- `val ↔ test`: **2**
- `val ↔ calibration`: **1**

### Repository artifact inventory & `cache/` audit

Distinguish **tracked governance inputs**, **tracked generated `cache/` artifacts**, and **gitignored local paths** (`.gitignore` does **not** exclude `cache/`):

- **Tracked inputs (`data/manifests/`, 7 files):** `PROVENANCE_NOTES.md`, `split_v1.json` + `split_v1.sha256` (quarantined), `split_v2.json` + `split_v2.sha256` (approved), `mgmt_labels_v1.csv` + `mgmt_labels_v1.csv.sha256`.
- **Tracked generated artifacts (`cache/`, 36 files in git):**
  - *Tabular & feature/kernel outputs:* `cache/radiomics_gt_dev.csv`, `cache/radiomics_gt_meta.json`, `cache/radiomics_schema_v1.json`, `cache/selection_stage2.json`, `cache/quantum_kernel_results.json`, `cache/classification_stage3.json`, `cache/classify_stage3.json`.
  - *Serialized dev models & biomarker schema:* `cache/models/qsvm_mgmt_model.joblib` (legacy Qiskit 1.x pickle; fails unpickling under Qiskit 2.x), `cache/models/rf_mgmt_model.joblib`, `cache/models/qubo_biomarkers.json`.
  - *Rendered dev reports / PNGs:* `cache/explainability_challenge_val/` (20 PNGs + `summary_report.json`), `cache/gradcam_3d_slice.png`, `cache/test_full_inference/` (PNG + JSON), `cache/test_inference/` (PNG + JSON).
- **Gitignored local-only paths:** `data/raw/`, `data/processed/`, `*.nii*`, `*.dcm`, `*.mha`, `*.trace.json` (plus `__pycache__/`, `.mypy_cache/`, `.ruff_cache/`, `.pytest_cache/`).

> **Provenance & distribution-clearance warning:** Tracked `cache/` artifacts derive from quarantined `split_v1` / pre-PR-#18 dev workflows rather than `split_v2.json`. **Redistribution clearance has not been formally confirmed** for BraTS-derived PNGs, radiomics tables, or serialized `.joblib` models inside `cache/`; verify BraTS / RSNA-MICCAI benchmark terms and regenerate artifacts strictly on `split_v2.json` before external sharing or publication.

### MGMT labels & tracked radiomics cache audit

- `data/manifests/mgmt_labels_v1.csv` (tracked input): SHA-256 `ebd32ae8d111f14ec40acbf48d0e87824815c3e7999ec9fdae5385be0e2db58e`.
- Tracked generated table `cache/radiomics_gt_dev.csv` (metadata in `cache/radiomics_gt_meta.json`: `radiomics v3.0.1`, `simpleitk 2.5.6`, `numpy 1.26.4`, settings `binWidth=25`, `minimumROISize=10`, `mask_source="ground_truth"`):
  - **1,063 rows**, **269 columns** (264 raw radiomics features; `cache/radiomics_schema_v1.json` retains **253** and drops 11).
  - **577 MGMT-labeled dev rows** with prevalence shift across `split_v1`: `train=475` (`50.7%` positive), `val=76` (`63.2%`), `calibration=26` (`46.2%`).
  - **25 multi-timepoint MGMT base patients**, **8** leaked across dev partitions, and **11 / 25 (44%) discordant `0/1` labels across timepoints**:
    `BraTS-GLI-00017`, `BraTS-GLI-00072`, `BraTS-GLI-00097`, `BraTS-GLI-00477`, `BraTS-GLI-00607`, `BraTS-GLI-00608`, `BraTS-GLI-00630`, `BraTS-GLI-00646`, `BraTS-GLI-00680`, `BraTS-GLI-00736`, `BraTS-GLI-00774`.
  - *Required action before any confirmatory MGMT study:* re-audit the RSNA-MICCAI 2021 mapping for those 11 pairs and regenerate radiomics strictly on `split_v2.json`.

### Quarantined legacy segmentation runs

All historical Dice scores remain `PROVENANCE_PENDING` until re-evaluated on `split_v2.json` with both `split_sha256` and `ckpt_sha256`:

- **`runs/eval-b0-frozen-val/summary.json`:** WT `0.8753 ± 0.135`, TC `0.8388 ± 0.2214`, ET `0.7958 ± 0.2538` (`n_cases=125`). **Correction vs. `README.md`:** the file *does* contain `split_hash = 0226290d86131f1348b50c1164fc5e3fdadfae15a7084c5213d4e12506cf7a1c`, which is **quarantined `split_v1.json`** (not missing!). It *is* missing `ckpt_sha256`.
- **`runs/full-b0-seed17/run.json`:** Best patch Dice `0.7926` (epoch 143), trained on a **pre-`canonical_patient_id` 80/20 scan-ID-grouped split (`1001/250`)** on `NVIDIA T1000 8GB` (mean step `1.0187 s`).
- **Model card / `ARCHITECTURE.md`:** WT `0.9223`, TC `0.8808`, ET `0.8345` (mean `0.8792`) and `checkpoints/run.json` (`0.8953` best patch Dice, `split_hash: ""`) lack verifiable `split_v2.json` provenance.

### Enforcing patient-level splitting & BraTS label safety in code

```python
import numpy as np
from scanvidence.data import assert_no_leakage, canonical_patient_id, patient_level_split
from scanvidence.preprocessing import get_tumor_regions, validate_brats_labels
from scanvidence.preprocessing.LabelUnifier import (
    BRATS_2024_POST_TX_LABELS,
    POST_TX_VALID_LABELS,
    VALID_LABELS,
)

# Longitudinal pairs (-000, -001) collapse to the same canonical base patient ID.
assert canonical_patient_id("BraTS-GLI-00477-000") == "BraTS-GLI-00477"
assert canonical_patient_id("BraTS-GLI-00477-001") == "BraTS-GLI-00477"

records = [{"patient_id": f"BraTS-GLI-{i:05d}-000"} for i in range(20)] + [
    {"patient_id": f"BraTS-GLI-{i:05d}-001"} for i in range(5)
]
train, val, test = patient_level_split(records, ratios=(0.7, 0.15, 0.15), seed=17)
assert_no_leakage(train, val, test)
print(f"Split: {len(train)}/{len(val)}/{len(test)} scans across 20 unique patients")

# BraTS 2023 {0=BG, 1=NCR/NET, 2=ED, 3=ET} vs BraTS 2024 post-tx {..., 4=RC}
mask = np.zeros((16, 16, 16), dtype=np.uint8)
mask[4:8, 4:8, 4:8] = 2
mask[5:7, 5:7, 5:7] = 1
mask[6, 6, 6] = 3
assert validate_brats_labels(mask)
mask_post_tx = mask.copy()
mask_post_tx[0, 0, 0] = BRATS_2024_POST_TX_LABELS["resection_cavity"]
assert not validate_brats_labels(mask_post_tx)  # fails closed on label 4
assert validate_brats_labels(mask_post_tx, allow_resection_cavity=True)
assert VALID_LABELS == frozenset({0, 1, 2, 3})
assert POST_TX_VALID_LABELS == frozenset({0, 1, 2, 3, 4})
print({k: int(v.sum()) for k, v in get_tumor_regions(mask).items()})
```

---

## 6. Real-World Workflow Playbooks

All Python snippets in this section were executed on synthetic inputs against the merged `origin/main` codebase (`2509123`, PRs #3–#18), except the ONNX/Core ML parity snippet in [§6.9](#69-scenario-i--edge-export-onnx--core-ml) which is explicitly marked untested because those optional packages are absent from this environment.

### 6.1 Scenario A — Train `B0` / `B0+` on `split_v2.json`

Two model configurations share `SegResNetB0`:

- **`B0` (4-class softmax):** `SegResNetB0()` → **`1,599,420`** trainable parameters, `SegmentationLoss` (Dice + CE).
- **`B0+` (3-channel nested-region sigmoid `[ET, TC, WT]`):** `SegResNetB0(num_classes=3, dropout=0.1)` → **`1,599,403`** trainable parameters, `RegionSegmentationLoss` (sigmoid Dice + BCE), avoiding softmax competition between nested tissues.

#### Programmatic `B0+` training & checkpoint serialization smoke test (synthetic NIfTI cases)

Runs 1 real epoch with separate train/validation cases, logs `"loss": "region_bce_dice"` inside the saved checkpoint config, prints the actual computed validation Dice, and checks `weights_only=False` (full trainer dict) vs. `weights_only=True` (pure `state_dict`):

```python
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import DataLoader

from scanvidence.data.datasets import BraTSDataset
from scanvidence.models import SegResNetB0
from scanvidence.training import BraTSPatchDataset, SegmentationTrainer
from scanvidence.training.Metrics import REGION_ORDER

assert REGION_ORDER == ("ET", "TC", "WT")
b0 = SegResNetB0()
b0_plus = SegResNetB0(num_classes=3, dropout=0.1)
print(f"B0 params={b0.parameter_count:,} | B0+ params={b0_plus.parameter_count:,}")

with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    rng = np.random.default_rng(1)
    for case_id in ("BraTS-GLI-00001-000", "BraTS-GLI-00002-000"):
        case_dir = root / case_id
        case_dir.mkdir()
        vol = rng.uniform(1.0, 100.0, size=(32, 32, 32)).astype(np.float32)
        seg = np.zeros((32, 32, 32), dtype=np.uint8)
        seg[12:20, 12:20, 12:20] = 2
        seg[14:18, 14:18, 14:18] = 1
        seg[15:17, 15:17, 15:17] = 3
        for mod in ("t1n", "t1c", "t2w", "t2f"):
            nib.save(nib.Nifti1Image(vol, np.eye(4)), case_dir / f"{case_id}-{mod}.nii.gz")
        nib.save(nib.Nifti1Image(seg, np.eye(4)), case_dir / f"{case_id}-seg.nii.gz")

    records = sorted(BraTSDataset(str(root), track="GLI").discover(), key=lambda r: r["patient_id"])
    # Keep patch_size strictly smaller than volume shape when foreground_prob < 1.0 (Bug #5).
    train_ds = BraTSPatchDataset(
        records[:1],
        patch_size=16,
        foreground_prob=1.0,
        seed=17,
        augment=True,
        cache_dir=root / "npy_cache",
    )
    val_ds = BraTSPatchDataset(
        records[1:],
        patch_size=16,
        foreground_prob=1.0,
        seed=17,
        augment=False,
        cache_dir=root / "npy_cache",
    )
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    trainer = SegmentationTrainer(
        b0_plus,
        config={
            "lr": 1e-4,
            "amp": False,
            "grad_accum_steps": 1,
            "loss": "region_bce_dice",
        },
    )
    run_dir = root / "run"
    history = trainer.fit(train_loader, val_loader, epochs=1, out_dir=run_dir, log_every=0)
    ckpt_path = run_dir / "best.pt"
    print(f"Actual 1-epoch smoke val Dice={history.best_val_dice:.4f} (epoch {history.best_epoch})")

    # Full trainer checkpoints contain RNG state -> weights_only=True raises UnpicklingError.
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt["config"]["loss"] == "region_bce_dice"
    assert "state_dict" in ckpt and "scheduler" in ckpt
    # Pure state_dict checkpoints DO load cleanly with weights_only=True:
    sd_path = root / "weights_only.pt"
    torch.save(b0_plus.state_dict(), sd_path)
    sd = torch.load(sd_path, map_location="cpu", weights_only=True)
    assert "head.weight" in sd
```

#### CLI recipe for `B0+` on `split_v2.json` (HPC / GPU training)

`configs/b0_plus.yaml` documents the canonical `B0+` training command, because **`cli.py` has no `--config` flag**.

**Step 1 — Verify manifest digest and exact cohort membership *before* training starts:**

`_load_frozen_manifest()` silently filters `if cid in by_id` (Bug #3), so a run can otherwise complete with missing cases or even zero validation cases and still write `best.pt`. Run this gate *before* launching the GPU job:

```python
import hashlib
import json
import os
import sys
from pathlib import Path

from scanvidence.data import assert_no_leakage
from scanvidence.data.datasets import BraTSDataset
from scanvidence.training.cli import _usable_records

manifest_path = Path("data/manifests/split_v2.json")
expected_sha = manifest_path.with_suffix(".sha256").read_text().strip()
actual_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
assert actual_sha == expected_sha, f"Manifest SHA mismatch: {actual_sha} != {expected_sha}"

manifest = json.loads(manifest_path.read_text())
data_root = os.environ["BRATS_DATA_ROOT"]
usable, excluded = _usable_records(BraTSDataset(data_root, track="GLI").discover())
usable_ids = {str(r["patient_id"]) for r in usable}
print(f"Usable cases: {len(usable)} | excluded (incomplete): {excluded}")

partitions = ("train", "val", "calibration", "test")
assert_no_leakage(*[[{"patient_id": cid} for cid in manifest[p]] for p in partitions])
missing = {p: sorted(set(manifest[p]) - usable_ids) for p in partitions}
if any(missing.values()):
    print("Missing or unreadable manifest IDs:", {p: len(v) for p, v in missing.items()})
    sys.exit(1)
print("Pre-flight cohort check PASSED:", {p: len(manifest[p]) for p in partitions})
```

**Step 2 — Launch `B0+` training:**

```bash
python -m scanvidence.training train \
  --data-root "$BRATS_DATA_ROOT" \
  --split-manifest data/manifests/split_v2.json \
  --loss region_bce_dice --num-classes 3 \
  --dropout 0.1 --cosine-lr --patch 96 --accum 8 \
  --foreground-prob 0.67 --epochs 150 \
  --cache-dir data/processed/npy_cache \
  --out-dir runs/b0-plus-seed17
```

**Additional HPC pre-flight notes (as of `2509123` / PR #18 merged):**
1. Point `--cache-dir` at fast node-local scratch (SSD/NVMe) and keep separate cache directories per BraTS release / `--remap-legacy-four` setting (Bug #5).
2. PR #18 (`2509123`) fixed `overfit` loss/epoch/lr/`cache_dir` overrides (Bug #1) and preserved `best_val_dice` / `best_epoch` on resume (Bug #4). Note that `train --resume` accepts an optional path (defaults to `<out-dir>/best.pt`) while `pilot --resume <path>` requires an explicit path.
3. On older `dabda9c` snapshots (pre-PR #18), back up `best.pt` before `--resume` and do not run `overfit --loss region_bce_dice`.
4. Record both `split_sha256` and `ckpt_sha256` in your evaluation summary; keep the locked `test` split untouched until final evaluation.

### 6.2 Scenario B — Full-Volume 3D Sliding-Window Inference

Always use `sliding_window_predict` / `SlidingWindow` instead of `SegmentationTrainer.predict()` for `B0+`: `SegmentationTrainer.predict()` always applies `argmax(dim=1)` (Bug #2), which interprets `[ET, TC, WT]` logits as mutually exclusive classes.

```python
import torch

from scanvidence.inference import SlidingWindow, postprocess_et_threshold, sliding_window_predict
from scanvidence.models import SegResNetB0

vol = torch.randn(4, 32, 32, 32)  # normalized (C, D, H, W)

# B0 (4-class softmax)
b0 = SegResNetB0()
res_b0 = sliding_window_predict(
    b0, vol, patch_size=(32, 32, 32), overlap=0.5, num_classes=4, mode="softmax"
)
print("B0:", res_b0["probs"].shape, res_b0["label_map"].shape)

# B0+ (3-channel sigmoid [ET, TC, WT], 8-way flip TTA, optional ET noise suppression)
b0_plus = SegResNetB0(num_classes=3, dropout=0.1)
predictor = SlidingWindow(
    b0_plus,
    patch_size=(32, 32, 32),
    overlap=0.5,
    tta_flips=True,
    min_et_voxels=200,
    num_classes=3,
    mode="sigmoid",
)
res_b0p = predictor.predict(vol)
clean_mask = postprocess_et_threshold(res_b0p["label_map"], min_et_voxels=200)
print("B0+:", res_b0p["probs"].shape, clean_mask.shape, "TTA:", res_b0p["tta_flips"])
```

### 6.3 Scenario C — Calibration, Honest Uncertainty, Conformal Risk Control & OOD Gating

For binary predictions near `0.5`, naive margin error `1 - max(p)` dramatically understates uncertainty: at `p = 0.57`, margin error reports `0.43`, whereas normalized binary Shannon entropy reports **`H2(0.57) = 0.985815`**, triggering `ABSTAIN_LOW_CONFIDENCE`.

```python
import warnings

import numpy as np
import torch

from scanvidence.calibration import (
    ConformalRiskControl,
    MCDropout,
    OODGate,
    TemperatureScaling,
    binary_uncertainty_summary,
)
from scanvidence.models import SegResNetB0

# 1. Honest binary Shannon-entropy uncertainty summary
summary = binary_uncertainty_summary(0.57, high_entropy_threshold=0.80)
print(summary)
# {'prob_positive': 0.57, 'max_prob': 0.57, 'margin_error': 0.43,
#  'normalized_entropy': 0.985815, 'high_uncertainty': True, 'flag': 'ABSTAIN_LOW_CONFIDENCE'}

# 2. Temperature scaling on calibration logits ONLY (never touch locked test!)
rng = np.random.default_rng(7)
cal_logits = rng.normal(0.0, 2.5, size=100)
cal_labels = (rng.random(100) < 1.0 / (1.0 + np.exp(-cal_logits / 1.5))).astype(int)
ts = TemperatureScaling()
ts.fit(cal_logits, cal_labels)
cal_probs = ts.calibrated_probabilities(cal_logits)
print(f"Fitted T={ts.temperature:.4f}, mean calibrated p={cal_probs.mean():.4f}")

# 3. MC-Dropout: B0 (dropout=0.0 warns) vs. B0+ (mode="sigmoid", nonzero dropout)
b0 = SegResNetB0()  # dropout=0.0 -> zero epistemic variance + UserWarning
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    mc0 = MCDropout(b0, n_samples=3).predict_with_uncertainty(torch.randn(1, 4, 32, 32, 32))
print(f"B0 active_dropout={mc0['active_dropout_layers']}, warnings={len(caught)}")

# Since PR #18 (2509123), mode="sigmoid" evaluates all 3 nested channels independently.
b0_plus = SegResNetB0(num_classes=3, dropout=0.1)
mc_b0p = MCDropout(b0_plus, n_samples=3, mode="sigmoid").predict_with_uncertainty(
    torch.randn(1, 4, 16, 16, 16)
)
assert mc_b0p["mode"] == "sigmoid" and mc_b0p["active_dropout_layers"] > 0
assert mc_b0p["mean_probs"].shape == (1, 3, 16, 16, 16)
assert not np.allclose(mc_b0p["mean_probs"].sum(axis=1), 1.0)
assert (mc_b0p["predictive_entropy"] >= 0.0).all()
assert (mc_b0p["predictive_entropy"] <= 1.0 + 1e-6).all()
print(
    f"B0+ active_dropout={mc_b0p['active_dropout_layers']}, "
    f"mean_epistemic_var={float(mc_b0p['epistemic_variance'].mean()):.6f}"
)

# 4. Split-conformal volume interval & FNR risk control (Angelopoulos et al., ICLR 2024)
# Finite-sample (1 - alpha) interval coverage needs ceil((n + 1)*(1 - alpha)) <= n:
#   n >= 9 for alpha=0.10 (and n >= 19 for alpha=0.05).
# Infeasible regression check (n=5, alpha=0.10): ceil(6 * 0.9) = 6 > 5, so
# fit_volume_intervals() silently clips level to 1.0 and returns max(residuals) (5/6 = 83.3%).
crc_small = ConformalRiskControl(alpha=0.10)
q_small = crc_small.fit_volume_intervals(
    [10.0, 12.0, 15.0, 8.0, 20.0], [11.0, 10.5, 16.0, 7.5, 22.0]
)
assert np.isclose(q_small, 2.0)  # equals max residual; under-covers 90% target!

# Feasible volume-interval calibration (n=10 >= 9 synthetic residuals):
pred_vol_cal = [10.0, 12.0, 15.0, 8.0, 20.0, 14.0, 18.0, 9.0, 25.0, 16.0]
true_vol_cal = [11.0, 10.5, 16.0, 7.5, 22.0, 13.2, 19.4, 8.3, 23.5, 17.8]
crc = ConformalRiskControl(alpha=0.10)
q_hat = crc.fit_volume_intervals(pred_vol_cal, true_vol_cal)
print(
    f"q_hat (n=10, alpha=0.10)={q_hat:.2f} cm3, interval(14.0)={crc.predict_volume_interval(14.0)}"
)

# Separate calibration sample for FNR risk control:
# Feasibility floor: (sum(fnrs) + 1)/(n + 1) <= alpha requires n >= ceil(1/alpha) - 1
# (n >= 9 for alpha=0.10; n >= 19 for alpha=0.05; split_v2 calibration has 57 unique patients).
cal_probs_list = [np.array([0.2, 0.7, 0.9, 0.85]) for _ in range(10)]
cal_masks_list = [np.array([0, 1, 1, 1]) for _ in range(10)]
lam = crc.fit_fnr_threshold(cal_probs_list, cal_masks_list)
print(f"CRC FNR threshold (separate n=10, alpha=0.10)={lam:.2f}")

# 5. Pre-flight physics & OOD gate (note: metadata arg is accepted but ignored; Bug #11)
gate = OODGate(expected_channels=4, max_anisotropy_ratio=4.0, energy_threshold=0.0)
print(gate.assess_volume(np.random.randn(4, 16, 16, 16).astype(np.float32), spacing_mm=(1, 1, 1)))
print(gate.assess_volume(np.random.randn(4, 16, 16, 16).astype(np.float32), spacing_mm=(1, 1, 5)))
print(gate.assess_volume(np.full((4, 8, 8, 8), np.nan, dtype=np.float32)))
```

> **Historical note (`dabda9c` and earlier):** Before PR #18 (`2509123`), `MCDropout.predict_with_uncertainty()` applied `F.softmax(logits, dim=1)` for all `C > 1` (forcing 3-channel `B0+` probabilities to sum to `1.0`). On pinned pre-`2509123` snapshots, call `enable_dropout_only(model)` manually and apply `torch.sigmoid` per pass.

### 6.4 Scenario D — Evaluation Metrics, Statistical Tests & Non-Inferiority Power

```python
import math

import numpy as np
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from scanvidence.calibration import TemperatureScaling
from scanvidence.data import canonical_patient_id
from scanvidence.evaluation import (
    ClassificationMetrics,
    SegmentationMetrics,
    build_provenance_record,
    delong_roc_test,
    holm_bonferroni,
    mcnemar_test,
    non_inferiority_power,
    paired_bootstrap_ni,
    wilcoxon_paired_test,
)

# 1. Volumetric & surface-distance segmentation metrics (Dice, HD95 mm, NSD, cm3)
mask = np.zeros((16, 16, 16), dtype=np.uint8)
mask[4:8, 4:8, 4:8] = 2
mask[5:7, 5:7, 5:7] = 1
mask[6, 6, 6] = 3
seg_scores = SegmentationMetrics().compute(mask, mask, spacing_mm=(1.0, 1.0, 1.0))
print("Dice mean:", seg_scores["dice_mean"], "HD95 WT:", seg_scores["hd95_WT_mm"])

# 2. Classification + calibration metrics (ECE, Brier Skill Score, AUROC, AUPRC)
rng = np.random.default_rng(7)
y_true = rng.integers(0, 2, size=100)
p_a = np.clip(0.2 + 0.6 * y_true + rng.normal(0, 0.25, size=100), 0.01, 0.99)
p_b = np.clip(rng.uniform(0.05, 0.95, size=100), 0.01, 0.99)
cls = ClassificationMetrics().compute((p_a >= 0.5).astype(int), y_true, probabilities=p_a)
print({k: round(v, 4) for k, v in cls.items()})

# 3. Paired tests + Holm-Bonferroni correction
dl = delong_roc_test(y_true, p_a, p_b)
mc = mcnemar_test(y_true, (p_a >= 0.5).astype(int), (p_b >= 0.5).astype(int))
wx = wilcoxon_paired_test(
    [0.85, 0.88, 0.91, 0.79, 0.82, 0.90], [0.83, 0.85, 0.88, 0.78, 0.80, 0.87]
)
print("Holm:", holm_bonferroni([dl["p_value"], mc["p_value"], wx["p_value"]]))

# 4a. H1a (synthetic): paired patient-clustered bootstrap ΔAUROC (calibrated vs. uncalibrated)
# Global monotonic temperature scaling preserves rank order (ΔAUROC = 0.0 identically),
# while lowering ECE/NLL on overconfident logits. Single-class draws return NaN and are
# dropped by paired_bootstrap_ni (if np.isfinite(val): diffs.append(val)).
case_ids = [f"BraTS-GLI-{i // 2:05d}-{i % 2:03d}" for i in range(len(y_true))]
cluster_ids = [canonical_patient_id(cid) for cid in case_ids]
logits_uncal = logit(p_a) * 2.0
p_uncal = expit(logits_uncal)
ts = TemperatureScaling()
ts.fit(logits_uncal, y_true)  # synthetic demo only; in real evals fit strictly on cal split
p_cal = ts.calibrated_probabilities(logits_uncal)
skipped_draws = 0


def delta_auroc_h1a(idx: np.ndarray) -> float:
    global skipped_draws
    if np.unique(y_true[idx]).size < 2:
        skipped_draws += 1
        return float("nan")
    return float(roc_auc_score(y_true[idx], p_cal[idx]) - roc_auc_score(y_true[idx], p_uncal[idx]))


ni_h1a = paired_bootstrap_ni(
    delta_auroc_h1a,
    len(y_true),
    margin=0.02,
    alpha=0.025,
    n_boot=500,
    seed=17,
    cluster_ids=cluster_ids,
)
print(f"H1a ΔAUROC (synthetic, cal vs uncal, skipped={skipped_draws}):", ni_h1a)

# 4b. H1b (synthetic): paired patient-clustered bootstrap ΔDice (new vs. ref model)
dice_ref = np.clip(rng.normal(0.84, 0.08, size=len(y_true)), 0.0, 1.0)
dice_new = np.clip(dice_ref + rng.normal(0.005, 0.03, size=len(y_true)), 0.0, 1.0)
ni_h1b = paired_bootstrap_ni(
    lambda idx: float(np.mean(dice_new[idx] - dice_ref[idx])),
    len(y_true),
    margin=0.02,
    alpha=0.025,
    n_boot=500,
    seed=17,
    cluster_ids=cluster_ids,
)
print("H1b ΔDice (synthetic, patient-clustered):", ni_h1b)

# 5. Recompute exact H1b minimum correlation & provenance record
z_a, z_b = norm.ppf(0.975), norm.ppf(0.80)
sd_diff_max = 0.02 * math.sqrt(170) / (z_a + z_b)
assert round(non_inferiority_power(170, sd_diff_max, 0.02, alpha=0.025), 4) == 0.8
for region, sd in [("WT", 0.135), ("TC", 0.2214), ("ET", 0.2538)]:
    rho_min = 1.0 - (sd_diff_max**2) / (2.0 * sd**2)
    print(f"H1b {region}: rho_min={rho_min:.4f}")

prov = build_provenance_record(
    run_id="demo-synthetic",
    split_sha256="faafe7b960d1ace8b76680f2b883c1d826b36287248aee31f278217b0cebe339",
    ckpt_sha256="",  # empty hash intentionally triggers PROVENANCE_PENDING
    eval_mode="sliding_window",
    n_cases=123,
    metrics={"dice_WT": 0.88},
)
print("Provenance status:", prov["status"])
```

### 6.5 Scenario E — 3D Grad-CAM Spatial Explainability

Always wrap `GradCAM` in `try/finally: cam.remove_hooks()`, pass `target_class` in `{0, 1, 2}` for `B0+` (the default `target_class=3` raises `IndexError` on 3-class models — Bug #14), and prefer a non-final layer such as `"encoder.2.block.conv2"` for localized spatial maps (final decoder convolutions produce diffuse full-resolution activations).

```python
import torch

from scanvidence.models import SegResNetB0
from scanvidence.xai import GradCAM

b0_plus = SegResNetB0(num_classes=3, dropout=0.1)
cam = GradCAM(b0_plus, target_layer="encoder.2.block.conv2")
try:
    heatmap = cam.generate_heatmap(
        torch.randn(1, 4, 32, 32, 32), target_class=0
    )  # 0=ET, 1=TC, 2=WT
    print(f"GradCAM shape={heatmap.shape}, range=[{heatmap.min():.3f}, {heatmap.max():.3f}]")
finally:
    cam.remove_hooks()
```

### 6.6 Scenario F — Quantum vs. Classical Feature Selection (H3), QSVM & Dequantization

#### Recorded `cache/` results (exploratory, `split_v1` dev cohort — NOT `split_v2`)

From **tracked generated** artifacts `cache/selection_stage2.json`, `cache/quantum_kernel_results.json`, and `cache/models/qubo_biomarkers.json` (`prefilter_k=20`, `alpha=1.0`, `beta=0.15`, `lambda=0.35`, `n_train=475`; see [§5](#5-data-governance-frozen-manifests--provenance-audit) for provenance and redistribution-clearance caveats):

| Method / Artifact | Selected `k` | Objective / Metric | Jaccard vs. `qubo_classical` |
|---|---|---|---|
| `qubo_exact` | `9` | `objective = -3.09813` (`11110100010000010101`) | `1.000` |
| `qubo_classical` | `9` | `objective = -3.09813` (`11110100010000010101`) | `1.000` |
| `qaoa_sim` (pre-PR-#8, `p=1`) | `11` | `qubo_objective = +0.7403` (`energy_expectation = -0.81395`) | `0.053` |
| `qpu_ibm_fez` (`job_id: daa8k09qtnsc73d2c7f0`, `10,000` shots) | `13` | No objective recorded in JSON | `0.375` |
| `mi_topk` / `mrmr` / `f_anova` / `rf` | `9` | Classical baselines | `0.385` |
| `l1` / `random` | `9` | Classical baselines | `0.286` |
| `qsvm_mgmt_model` (`ZZFeatureMap`, 9q, `reps=1`, `linear`) | `9` | `cv_auc = 0.5420` (95% CI `0.4896–0.5925`), `val_auc = 0.4725` | — |
| `rf_mgmt_model` (in `qubo_biomarkers.json`) | `9` | `rf_cv_auc = 0.562` **> `qsvm_cv_auc = 0.542`** | — |
| Classical RBF SVM (`quantum_kernel_results.json`) | `9` | `cv_auc = 0.4746` (`0.4229–0.5285`), `val_auc = 0.4211` | — |
| Classical Linear SVM (`quantum_kernel_results.json`) | `9` | `cv_auc = 0.4611` (`0.4096–0.5134`), `val_auc = 0.4710` | — |

> **Honest H3 finding:** Notice `rf_cv_auc (0.562) > qsvm_cv_auc (0.542)` inside `cache/models/qubo_biomarkers.json`, and `qsvm_mgmt_model` fell to `val_auc = 0.4725` (below chance) on the `val` split. Moreover, **PR #17 (`dabda9c`) proves `ZZFeatureMap(reps=1, entanglement="linear")` is classically simulable in $O(n)$ per pair** — meaning it offers no exponential quantum speedup.

#### Runnable selector & QSVM example (`origin/main`)

```python
import numpy as np

from scanvidence.quantum import (
    LassoSelector,
    MRMRSelector,
    MutualInfoSelector,
    QSVMClassifier,
    QUBOSelector,
    RFESelector,
)

rng = np.random.default_rng(7)
X = rng.normal(size=(40, 9))
y = (X[:, 0] + X[:, 1] > 0).astype(int)

print("QUBO (SA):", QUBOSelector(budget=4, num_reads=50, random_seed=42).select(X, y))
print("LASSO:", LassoSelector(budget=4, C=0.5, random_state=42).select(X, y))
print("RFE:", RFESelector(budget=4, random_state=42).select(X, y))
print("MI:", MutualInfoSelector(budget=4, random_state=42).select(X, y))
print("mRMR:", MRMRSelector(budget=4, random_state=42).select(X, y))

# Requires optional .[quantum] extra (qiskit>=1.0)
qsvm = QSVMClassifier(n_qubits=3, feature_map_type="ZZFeatureMap", reps=1, entanglement="linear")
qsvm.fit(X[:16, :3], y[:16])
print("QSVM probs shape:", qsvm.predict_proba(X[16:20, :3]).shape)
```

> **Security & deprecation warnings:**
> - **`scripts/feature_selection_qubo.py`:** Never pass `--ibm-token <literal>` on a command line — shell history and process listings expose CLI arguments. Omit `--ibm-token` to load a saved local `QiskitRuntimeService(channel="ibm_quantum")` profile (or pass secrets via environment variables).
> - **Qiskit 1.3+:** `QSVMClassifier` currently instantiates `ZZFeatureMap` / `PauliFeatureMap` (emitting `PendingDeprecationWarning` recommending the function APIs).

### 6.7 Scenario G — Robustness Stress Testing, Baseline Reconciliation & `SymModCBNet`

*(Merged into `origin/main` via PR #15 `ab85cc0` and PR #17 `dabda9c`.)*

#### PR #15: 13-corruption MRI stress suite & provenance registry

`CORRUPTION_NAMES` provides 13 physics-inspired MRI corruptions across severities `1..5`: `rician_noise`, `gaussian_noise`, `bias_field`, `gamma_shift`, `intensity_scale`, `intensity_offset`, `kspace_ghosting`, `motion_blur`, `gibbs_ringing`, `anisotropic_downsample`, `low_field_1p5t_snr`, `drop_modality` (`S1=T1c`, `S2=T2w`, `S3=T1n`, `S4=FLAIR`, `S5=T1c+T2w`), and `spike_artifact`.

```python
import numpy as np

from scanvidence.robustness import CORRUPTION_NAMES, CorruptionSuite, apply_corruption

assert len(CORRUPTION_NAMES) == 13
vol = np.random.default_rng(0).normal(100.0, 20.0, size=(4, 16, 16, 16)).astype(np.float32)

no_t1c_t2w = apply_corruption(vol, "drop_modality", severity=5, seed=0)
assert np.all(no_t1c_t2w[1] == 0.0) and np.all(no_t1c_t2w[2] == 0.0)

suite = CorruptionSuite(
    corruptions=("rician_noise", "bias_field", "drop_modality"), severities=(1, 3, 5)
)
report = suite.run_benchmark(vol, lambda v: float(np.mean(v > 100.0)), seed=17)
print("clean:", report["clean_score"], "mean_drop:", report["mean_drop"])
```

```bash
# Audit split_v1/v2 SHA-256 + base-patient overlaps and legacy run summaries
python scripts/reconcile_baselines.py --out runs/registry.json
```

#### PR #17: `SymModCBNet` missing-modality invariance & exact $O(n)$ ZZ dequantization

Note two PR #17 implementation details:
- `SymModCBNet` (`2,232,326` trainable params, 3 `stride=2` encoder downsamples) does **not** inherit from `BaseModel`. Although its `BiSymMFABlock` docstring mentions `n_members` Rank-1 BatchEnsemble, the implemented block uses a standard 2-layer GELU FFN with no `n_members` parameter.
- `scripts/dequantize_qsvm_audit.py` is **import-only** (no `if __name__ == "__main__":` CLI).

```python
import numpy as np
import torch
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector

from scanvidence.models import SymModCBNet
from scripts.dequantize_qsvm_audit import exact_linear_zz_kernel

# 1. SymModCBNet: always call .eval() before deterministic invariance checks!
net = SymModCBNet().eval()
x = torch.randn(1, 4, 16, 16, 16)
x_nan = x.clone()
x_nan[:, 1] = float("nan")  # corrupt T1c
mod_mask = torch.tensor([[1.0, 0.0, 1.0, 1.0]])  # mask out T1c
with torch.no_grad():
    logits, aux = net(x, modality_mask=mod_mask, return_aux=True)
    logits_nan = net(x_nan, modality_mask=mod_mask, return_aux=False)
assert torch.allclose(logits, logits_nan, atol=1e-6)
print(f"SymModCBNet params={net.parameter_count:,}, logits={tuple(logits.shape)}, aux={list(aux)}")

# 2. Exact O(n) transfer-matrix dequantization vs Qiskit ZZFeatureMap(n=9, reps=1, linear)
X = np.random.default_rng(17).uniform(0.0, 2.0 * np.pi, size=(3, 9))
K_exact = exact_linear_zz_kernel(X)
fm = ZZFeatureMap(feature_dimension=9, reps=1, entanglement="linear")
states = np.array([Statevector(fm.assign_parameters(row)).data for row in X])
K_qiskit = np.abs(states @ states.conj().T) ** 2
print(f"Max |K_exact - K_qiskit| = {float(np.max(np.abs(K_exact - K_qiskit))):.3e}")  # ~3.109e-15
```

### 6.8 Scenario H — `BrainTumorTask`, CLI, FastAPI & Local Research Workstation

#### Task orchestrator & CLI

```bash
python -m scanvidence detect --task brain_tumor \
  --config configs/brain_tumor.yaml --scan patient_001.nii.gz
```

```python
from scanvidence.tasks import BrainTumorTask

task = BrainTumorTask.from_config("configs/brain_tumor.yaml")
result = task.run("/nonexistent/BraTS-GLI-00001-000.nii.gz")
print(result.model_dump(exclude={"explanations"}))
# {'task': 'BrainTumorTask', 'prediction': 'unknown', 'confidence': 0.0, 'uncertainty': None}
```

> **`BrainTumorTask` status as of PR #18 (`2509123`) (see Bug #6):**
> - **Fixed in PR #18:** `_load_models()` forwards `num_classes`, `dropout`, and `widths` from `config` (supporting 3-class `B0+` pure `state_dict` checkpoints with `mode="sigmoid"`), `preprocess()` strips `.nii.gz` / `.nii` suffixes, bare `except Exception` blocks are replaced with explicit exception tuples (`ImportError` / `AttributeError` included for cross-version Qiskit pickles) + warning logs, `predict()` exposes `biomarker_source` (`cached_radiomics` / `median_fallback` / `unavailable`) and `segmentation_mode`, and `uncertainty` reports normalized binary Shannon entropy (`binary_uncertainty_summary`) alongside `margin_error` and `uncertainty_flag`.
> - **Still active:** `preprocess(scan_path)` does **not** load NIfTI voxels (so `task.run(scan_path)` runs `predict_segmentation()` in `"unavailable_no_volume_or_weights"` mode unless callers inject `volume`), `extract_biomarkers()` ignores `seg_res`, `_load_models()` still pins the legacy `split_v1` QSVM SHA-256 (`eb14eeb783a8c3e40d2a4683bf2a060fb6fba44efa2412b47d46605152aaf429`), and `explain()` returns `method="Raw_Biomarker_Values"` (`heatmap=None`), **not** SHAP.

#### FastAPI (`scanvidence.api.create_app`)

```python
from fastapi.testclient import TestClient

from scanvidence.api import create_app

client = TestClient(create_app())
print(
    client.post(
        "/api/v1/detect/brain_tumor", json={"task": "wrong_task", "scan_path": "missing.nii.gz"}
    ).status_code
)  # 200 (Bug #13!)
print(
    client.post(
        "/api/v1/detect/brain_tumor", json={"task": "brain_tumor", "scan_path": "../secret.nii.gz"}
    ).status_code
)  # 400
```

#### Local zero-dependency research workstation (`server.py` / `run_platform.sh`)

```bash
# Default: Research Mode (molecular predictions disabled -> UNAVAILABLE_RESEARCH_MODE)
bash run_platform.sh
# Equivalent explicit invocation (binds 127.0.0.1 only):
python3 server.py 8000
# Optional explicitly labeled synthetic heuristics (NOT model inference):
python3 server.py 8000 --demo-mode
```

Security properties & honesty caveats verified live against `server.py` on `origin/main`:
- Binds socket strictly to `127.0.0.1`, accepts loopback `Host` headers (`localhost:<port>`, `127.0.0.1:<port>`, `[::1]:<port>`), and enforces same-origin `Origin` and `Sec-Fetch-Site` on `POST`.
- Sets `X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, `Cross-Origin-Resource-Policy: same-origin`, `Referrer-Policy: same-origin`, `Permissions-Policy`, and strict `Content-Security-Policy`.
- Verified live `GET` blocks returning `404`: `/.env`, `/team-access/index.html`, `/assets/nifti/foo.nii.gz` (plus non-PNG files under `uploads/`). Note: `POST` still reads `web/assets/nifti/` server-side (`server.py:865`).
- **Honesty status (`2509123` / PR #18 merged):** `GET /api/health` now returns honest live local-workstation status (`"platform": "Scanvidence Local Research Workstation"`, `"research_only": true`, `"demo_mode"`, `"bind_scope": "loopback_only"`, `"segmentation_backend": "heuristic_local_preview"`, `"model_weights_loaded": false`, `"qpu_connected": false`, `"average_inference_latency_seconds": null`, `"registered_cases"`). *(Historical note: prior to PR #18 on `dabda9c`, `/api/health` returned hardcoded `Clinical Platform v2.0`, `ibm_fez`, `ABDM Milestone-2`, and `1.60s` claims.)* Still note that `server.py`'s `segment_continuous_mri()` is a **heuristic saliency detector** (not `SegResNetB0`) and pre-populated `PATIENT_REGISTRY` entries (`BraTS-GLI-00000/00002/00003-000`) are static showcase records.

### 6.9 Scenario I — Edge Export (ONNX / Core ML)

**Dependency & testing gap:** `pyproject.toml` declares **no** `export` optional extra (`onnx`, `onnxruntime`, `onnxscript`, and `coremltools` are absent from core, dev, and CI), and **neither exporter is executed in CI or locally verified in this environment** (probed macOS `arm64`, Python `3.10.21` / `3.12.0` / `3.14.6`).

- **Compatible checkpoint contract:** Both `export_onnx.py` and `export_coreml.py` hardcode `SegResNetB0(in_channels=4, num_classes=4, widths=(16, 32, 64, 128))`, load either a raw `state_dict` or `{"state_dict": ...}` via `torch.load(..., map_location="cpu", weights_only=False)` (Bug #10), trace a static `(1, 4, 96, 96, 96)` input (`input_volume` → `output_logits`), and write `B0_onnx.onnx` (`opset_version=17`) or `B0_coreml.mlpackage`. `B0+` (`num_classes=3`) and custom `widths` fail `load_state_dict` until CLI flags are added.
- **Suggested clean-venv install & export commands (*untested in this environment*):**

```bash
# ONNX (PyTorch >= 2.5 dynamo exporter requires onnxscript; onnxruntime verifies parity)
pip install -e . onnx onnxruntime onnxscript
python -m scanvidence.deployment.export_onnx --checkpoint checkpoints/best.pt --out-dir exports/onnx

# Core ML (macOS only)
pip install -e . coremltools
python -m scanvidence.deployment.export_coreml --checkpoint checkpoints/best.pt --out-dir exports/coreml
```

- **Recommended parity check after exporting (*untested here — run in the export venv before distributing*):** compare `onnxruntime.InferenceSession("exports/onnx/B0_onnx.onnx").run(None, {"input_volume": x.numpy()})[0]` against PyTorch `model.eval()(x).numpy()` with `np.allclose(..., atol=1e-4)` across random `(1, 4, 96, 96, 96)` inputs. Consider adding `[project.optional-dependencies] export` and a CPU smoke test in CI before shipping exported binaries.

---

## 7. Known Bugs, Runtime Gotchas & Quarantined Scripts/Docs

### Runtime bugs & gotchas

| # | Area | Exact Behavior / Verified Symptom | Workaround |
|---|---|---|---|
| **1** | **`cli.py overfit`** *(**fixed in PR #18 `2509123`**)* | Previously (`dabda9c`) overwrote `trainer.loss_fn = SegmentationLoss(...)`, forced `epochs=max(epochs, 300)` / `lr=3e-4`, and omitted `cache_dir` | On `2509123+`, `overfit` preserves `region_bce_dice`, honors `--epochs`/`--lr`, forwards `--cache-dir`, and rejects `region_bce_dice` with `--num-classes != 3` |
| **2** | **`SegmentationTrainer.predict()`** | `predict()` always runs `logits.argmax(dim=1)` (wrong semantics `[0,1,2]` on `B0+` `[ET, TC, WT]`). `_validate()` supports region sigmoid thresholding since PR #16 (`2bacbb1`) | Use `sliding_window_predict(..., mode="sigmoid", num_classes=3)` |
| **3** | **`configs/b0_plus.yaml` & manifest filter** | `cli.py` rejects `--config` (`SystemExit(2)`); `_load_frozen_manifest()` silently filters `if cid in by_id` (can even run with 0 val cases) | Pass flags explicitly and run the **pre-flight cohort membership check** in [§6.1](#61-scenario-a--train-b0--b0-on-split_v2json) *before* training |
| **4** | **`SegmentationTrainer.fit()` resume** *(**fixed in PR #18 `2509123`**)* | Previously (`dabda9c`) reset `best_dice = -1.0` on `start_epoch > 0`, risking overwriting a better `best.pt` | On `2509123+`, `cli.py` forwards `best_val_dice`/`epoch` via `initial_best_dice`/`initial_best_epoch`; back up `best.pt` on pre-`2509123` snapshots |
| **5** | **`BraTSPatchDataset`** | Raises `ValueError: low >= high` when `shape[dim] == patch_size` on background sampling; `cache_dir` does not key `remap_legacy_four` or `release` | Use `patch_size < min(shape)` or `foreground_prob=1.0`; use separate `cache_dir` per release/label mode |
| **6** | **`BrainTumorTask`** *(**partially fixed in PR #18 `2509123`**)* | Fixed: forwards `num_classes`/`dropout`/`widths` + `mode="sigmoid"`, strips `.nii.gz`/`.nii`, logs explicit exceptions, tracks `biomarker_source`/`segmentation_mode`, reports binary Shannon entropy. **Still open:** `weights_only=True` (rejects full trainer ckpts), `preprocess()` skips loading voxels, `extract_biomarkers()` ignores `seg_res`, pins `split_v1` QSVM SHA-256 (`eb14eeb7...`), `explain()` returns raw values | Export pure `state_dict` for `weights_only=True`; inject `volume` + `spacing_mm` directly into `predict_segmentation()` |
| **7** | **`MCDropout.predict_with_uncertainty()`** *(**fixed in PR #18 `2509123`**)* | Previously (`dabda9c`) forced `F.softmax(logits, dim=1)` for all `C > 1`; still warns when `dropout=0.0` | On `2509123+`, pass `mode="sigmoid"` for 3-channel `B0+` (`[0, 1]`-bit entropy per channel) |
| **8** | **`Normalizer("zscore")`** *(**fixed in PR #18 `2509123`**)* | Previously (`dabda9c`) shifted zero background to `-mean/std`; `method="nyul"` still raises `NotImplementedError` | On `2509123+`, `zscore` normalizes only `array > 0` in-copy and leaves background/non-positive voxels untouched |
| **9** | **`as_closest_canonical()` mismatch** | `NIfTILoader` reorients to RAS; `BraTSDataset.load_case()` and `BraTSPatchDataset._load_case()` do **not** | Verify orientation/affine consistency across cohorts before mixing loaders |
| **10** | **`export_onnx.py` / `export_coreml.py`** | Hardcode `num_classes=4` and call `torch.load(..., weights_only=False)` | Only load trusted local checkpoints; patch `num_classes=3` for `B0+` |
| **11** | **`OODGate.assess_volume()`** | Accepts `metadata` argument without reading it; `free_energy_score()` assumes softmax logits (not independent sigmoids) | Perform metadata/scanner checks externally; verify energy score distribution for `B0+` |
| **12** | **Feature selectors** | `QUBOSelector.select()` silently falls back to SA for `"qiskit"`, `"pennylane"`, `"dwave"`; `LassoSelector` does not scale features; `MRMRSelector(budget=0)` still returns `[idx]` (1 feature) | Standardize inputs before `LassoSelector`; guard `budget == 0`; do not treat `QUBOSelector(solver="qiskit")` as quantum execution |
| **13** | **`api/router.py`** | Ignores `request.task != task_name` and returns HTTP `200` with `prediction="unknown"` for missing files under `web/assets/nifti/` | Validate `request.task` and file existence in API clients / middleware |
| **14** | **`GradCAM`** | Default `target_class=3` raises `IndexError` on 3-class `B0+`; hooks persist unless `remove_hooks()` is called | Pass `target_class=0/1/2`, choose a non-decoder layer (e.g. `"encoder.2.block.conv2"`), wrap in `try/finally` |
| **15** | **`BraTSDataset` `track="METS"`** | Docstring documents `track='METS'`, but `_matches_track()` checks `startswith(f"BRATS-{self.track}")` against directory prefix `BraTS-MET` (returns 0 cases for `"METS"`) | Pass `track="MET"` or `track=None` |

### Quarantined / stale scripts & documentation

| Path | Issue | Status |
|---|---|---|
| `scripts/infer.py` | Contains **fabricated hardcoded** molecular, survival, Ki-67, 1p/19q, and SHAP values (`logit_mgmt = 0.15 - 0.0025*wt + ...`, `codeletion_confidence=98.5`, fixed `shap_impact`) | **Quarantined — never cite outputs** |
| `scripts/evaluate_b0_val.py` | Defaults to quarantined `split_v1.json`; averages unweighted logits | **Legacy only** |
| `scripts/explain_predicted_masks.py` | Hardcodes `/Users/anaskhan/Downloads/predictions_challenge_val 2`, unpinned `joblib.load`, substitutes medians for 7/9 features while heuristically overwriting `MeshVolume` and `Flatness` | **Quarantined — never cite outputs** |
| `scripts/freeze_mgmt.py` | Defaults `--split data/manifests/split_v1.json` | Pass `--split data/manifests/split_v2.json` explicitly |
| `scripts/extract_radiomics.py` | Hardcodes dev cohort assumptions from `split_v1` | Re-audit for `split_v2.json` before reuse |
| `scripts/train_segmentation.py` | Defaults `--split data/manifests/split_v1.json`; looks up `str(args.split) + ".sha256"` (`split_v2.json.sha256`) instead of `split_v2.sha256`, silently logging `split_hash=""` (note: unlike `cli.py`, exits loudly if any manifest ID is missing from `--data-root`) | Use `python -m scanvidence.training` |
| `scripts/feature_selection_qubo.py` | Exposes `--ibm-token` CLI argument (history/`ps` secret leak risk) | Use env vars / saved Qiskit profile |
| `Dockerfile` | `CMD ["python", "-m", "scanvidence"]` omits required `detect` subcommand | Pass explicit `detect ...` args |
| `configs/brain_tumor.yaml` | Configures `TumorClassifier` / `resnet50` / `num_classes: 4  # glioma, meningioma, pituitary, no-tumor` (contradicts both `TumorClassifier`'s `num_classes=3` pituitary-excluded contract and `BrainTumorTask`) | Use `configs/b0_plus.yaml` flags for segmentation |
| `ARCHITECTURE.md` | Stale claims (clinical/production phrasing, quarantined `92.2%` WT Dice, `+6.7%` QSVM lift) | **Do not use as source of truth** |
| `DEVELOPMENT.md` | Minor stale mentions: `docs/ARCHITECTURE.md` (lives at root), `52 entries` (`docs/references.bib` has **46**), `scanvidence/demo/` (does not exist on `origin/main`) | Governance rules remain canonical |
| `CONTRIBUTING.md` | Lists `pytest -m "not slow"` instead of `pytest -m "not slow and not gpu"` | Follow CI command in [§8](#8-contributor-workflow--ci-verification) |
| `.pre-commit-config.yaml` | Pins `ruff v0.4.4` (drifts from latest CI Ruff formatting Markdown blocks) | Upgrade local `ruff` (`pip install -U ruff`) |
| `CHANGELOG.md` | Mentions `NVIDIA A1000 8GB` (actual lab GPU in `run.json` is `NVIDIA T1000 8GB`) | Historical typo |
| `scanvidence/README.md`, `scanvidence/models/backbone/README.md` | Contain `conda activate scanvence` typo | Use `scanvidence` |

---

## 8. Contributor Workflow & CI Verification

Every PR must pass the exact CI fast tier (`DEVELOPMENT.md`):

```bash
ruff format .
ruff check . && ruff format --check . && mypy scanvidence --ignore-missing-imports && python -m compileall -q scripts && pytest -m "not slow and not gpu"
```

CI (`.github/workflows/ci.yml`) also verifies `split_v1`/`split_v2` SHA-256 sidecars and explicitly runs the longitudinal leakage guard (mandatory whenever touching splitting, calibration, or evaluation code):

```bash
pytest tests/test_data/test_splitting.py tests/test_data/test_splitting_longitudinal.py -v
```

**Non-negotiable repo rules:**
1. Never skip, weaken, delete, or `xfail` `tests/test_data/test_splitting.py`.
2. Never add, download, or commit patient data, raw MRI scans, derivatives, model checkpoints, or API tokens.
3. Preserve documented stubs (`PyRadiomicsExtractor`, `SHAPExplainer`, `LIMEExplainer`) unless an approved Enhancement Proposal (EP) replaces them.
4. Keep CI tests CPU-only and synthetic (`@pytest.mark.slow` / `@pytest.mark.gpu` for heavy tests).
5. Always run `ruff format .` after editing Python **or** Markdown files (Ruff formats fenced Python blocks inside `.md`).

---

## 9. References & Regulatory Identifiers

### Repository BibTeX keys (`docs/references.bib`, 46 entries)

- **Datasets:** `menze_2015`, `bakas_2017`, `baid_2021`, `cheng_2016`, `brats_lighthouse_2025`, `tcga_gbm`, `tcga_lgg`
- **Preprocessing:** `smith_2002`, `segonne_2004`, `avants_2008`, `klein_2009`, `nyul_2000`
- **Segmentation & backbones:** `ronneberger_2015`, `isensee_2021`, `hatamizadeh_2022`, `capellan_martin_2025`, `he_2016`, `huang_2017`, `tan_le_2019`, `dosovitskiy_2021`
- **Radiomics:** `lambin_2012`, `vangriethuysen_2017`
- **Calibration & UQ:** `guo_2017`, `gal_ghahramani_2016`, `kendall_gal_2017`
- **XAI:** `selvaraju_2017`, `chattopadhay_2018`, `sundararajan_2017`, `zhang_2016`, `ribeiro_2016`, `lundberg_lee_2017`
- **Quantum (H3):** `lucas_2014`, `glover_2019`, `date_potok_2018`, `ibm_openplan`, `dwave_leap`, `dwave_launchpad`
- **Statistics:** `efron_1979`, `delong_1988`, `dietterich_1998`
- **Ethics & regulation:** `icmr_2017`, `icmr_2023`, `dpdp_2023`, `cdsco_2025`
- **Foundations:** `koller_friedman_2009`, `pearl_2009`

### Additional verified external citations (not yet in `docs/references.bib`)

- **Auto3DSeg `SegResNetDS`:** Myronenko et al., *arXiv:2510.25058*
- **BrainIAC:** Divyanshu Tak et al., *Nature Neuroscience* (2026), `10.1038/s41593-026-02202-6`
- **BraTS-Africa:** *Radiology: Artificial Intelligence* 7(4) (2025), `10.1148/ryai.240528`
- **RANO 2.0:** Wen et al., *JCO* (2023), `10.1200/JCO.23.01059`
- **AI-RANO Parts 1 & 2:** *The Lancet Oncology* (2024), `10.1016/S1470-2045(24)00316-4`, `10.1016/S1470-2045(24)00315-2`
- **Metrics Reloaded:** Maier-Hein et al., *Nature Methods* (2024), `10.1038/s41592-023-02151-z`
- **TRIPOD+AI:** Collins et al., *BMJ* (2024), `10.1136/bmj-2023-078378`
- **STARD-AI:** *Nature Medicine* (2025), `10.1038/s41591-025-03953-8`
- **PROBAST+AI:** *BMJ* (2025), `10.1136/bmj-2024-082505`
- **FUTURE-AI:** *BMJ* (2025), `10.1136/bmj-2024-081554`
- **CLAIM 2024:** *Radiology: Artificial Intelligence* (2024), `10.1148/ryai.240300`
- **Conformal Risk Control:** Angelopoulos et al., *ICLR* (2024)
- **Weighted Conformal Prediction:** Tibshirani et al., *NeurIPS* (2019)
- **Energy-based OOD:** Liu et al., *NeurIPS* (2020)
- **Fast DeLong:** Sun & Xu, *IEEE Signal Processing Letters* 21(11):1389–1393 (2014), `10.1109/LSP.2014.2337313`
- **Exponential concentration in quantum kernels:** Thanasilp et al., *Nature Communications* 15:4872 (2024), `10.1038/s41467-024-49287-w`
- **Linear-Ramp QAOA:** Montañez-Barrera & Michielsen, *npj Quantum Information* 11:131 (2025), `10.1038/s41534-025-01082-1` (`arXiv:2405.09169`)
- **Regulatory references:** `CDSCO/MD/GD/MDSW/01/2026` (Final, July 21, 2026); `DPDP Rules, 2025` (`G.S.R. 846(E)`, notified November 13, 2025; Phase 3 enforcement May 13, 2027); `Regulation (EU) 2026/1744` (EU AI Act Digital Omnibus: Annex III Dec 2, 2027; Annex I Aug 2, 2028)
