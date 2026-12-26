# Data Manifest Provenance Notes (Phase 0 Audit)

`split_v1.json` is retained unmodified as the historical record of prior runs.
All future training, calibration, and evaluation runs **must** use `split_v2.json`.

## Verified Findings on `split_v1.json` (Quarantined)

- **Total scans:** 1,251 (`train=875`, `val=125`, `calibration=63`, `test=188`)
- **Unique canonical base patients:** 1,133 (`118` two-timepoint pairs `-000` / `-001`)
- **Cross-partition longitudinal leaks:** **49 / 118 (41.5%)** multi-timepoint patients
  - `test ↔ train`: 18
  - `train ↔ val`: 15
  - `calibration ↔ train`: 10
  - `calibration ↔ test`: 3
  - `test ↔ val`: 2
  - `calibration ↔ val`: 1

## Verified MGMT Label Discordance (`cache/radiomics_gt_dev.csv`)

- **Labeled rows:** 577 (`train=475`, `val=76`, `calibration=26`)
- **Multi-timepoint MGMT patients:** 25 (`8` leaked across dev partitions)
- **Opposite `0/1` labels across timepoints:** **11 / 25 (44%)**
  - `BraTS-GLI-00017`, `BraTS-GLI-00072`, `BraTS-GLI-00097`, `BraTS-GLI-00477`,
    `BraTS-GLI-00607`, `BraTS-GLI-00608`, `BraTS-GLI-00630`, `BraTS-GLI-00646`,
    `BraTS-GLI-00680`, `BraTS-GLI-00736`, `BraTS-GLI-00774`
- **MGMT+ prevalence shift:** `train 50.7%` (241/475) → `val 63.2%` (48/76) → `calibration 46.2%` (12/26)
- *Action required before re-running MGMT experiments:* re-audit the raw RSNA-MICCAI 2021 mapping for the 11 discordant patient pairs.

## Remediation (`split_v2.json`)

- Built via `scripts/freeze_split.py` (`build_split`) grouping all 1,251 scans by `canonical_patient_id` (`seed=17`, fractions `0.70 / 0.10 / 0.05 / 0.15` over **1,133** base patients).
- **Verified base-patient overlap across all partitions: `0`.**
- SHA-256 digest stored in `split_v2.sha256`.

## Quarantined Legacy Segmentation Scores

Prior reported Dice values are marked `PROVENANCE_PENDING` until re-evaluated on `split_v2.json` with recorded `ckpt_sha256` and `split_sha256`:

- Model card / `ARCHITECTURE.md`: WT `0.9223` / TC `0.8808` / ET `0.8345` (mean `0.8792`, no split hash)
- `runs/eval-b0-frozen-val`: WT `0.8753` / TC `0.8388` / ET `0.7958` (mean `0.8366`, no `ckpt_sha256`)
- `runs/full-b0-seed17`: mean patch Dice `0.7926` (`test=0`)
- `checkpoints/run.json`: best patch Dice `0.8953` (`split_hash: ""`)
