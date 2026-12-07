# Safety-aware personalized federated learning for multilingual Parkinson speech

**Source-code release candidate — 5 December 2026.** Original trainer algorithms are retained, with portable data configuration and newly written reporting tools. This archive is **not independently verified as a complete exact reproduction of every published inferential statistic**. See `REPRODUCIBILITY_STATUS.md`.

## Contents

- `01_primary_methods/`: Centralized, Local, FedAvg, FedProx, FedPer, q-FedAvg, Median, Krum, Proposed.
- `03_component_ablation_A-H/`: matched A–H configurations; see `run_ablation_A_H.py` for historical code-switch mapping. F is final Proposed, G is minimax, H sets proximal μ=0.
- `04_demographic_sensitivity/`: demographic sensitivity; separate restricted metadata and participant prediction inputs are **not included**.
- `05_DP_SGD/`: exploratory conditional recording-feature-replacement DP-SGD and zero-noise control. **Not participant-level DP or joint five-release DP**.
- `06_evaluation/`: new portable descriptive results aggregator, reconstructed REML/bootstrap analysis, and original legacy summarizer retained for historical reference.
- `common/`: shared train/model/manifest code; `PD_DATA_ROOT` supplies local paths.
- `tests/`: synthetic, nonclinical tests for the public reporting workflow.

## Environment

Recommended: Python 3.10–3.12 and a compatible CUDA/PyTorch installation for training. Install packages from `requirements.txt` (versions recorded in your local lockfile); match the original authors' dependency versions for exact numerical reproduction. No models, patient records, original manifest, generated acoustic features or original numerical training outputs are included in this source-only archive.

## Data layout (user-provided lawful access required)

Set `PD_DATA_ROOT` or pass `--data-root` to the primary and ablation launchers. The root must contain:

```
PD_DATA_ROOT/
  English/{Train,Test,precomputed_TS_mel/{Train,Test}}/
  Chinese/{Train,Test,precomputed_TS_mel/{Train,Test}}/
  Spanish/{Train,Test,precomputed_TS_mel/{Train,Test}}/
  Italian/{Train,Test,precomputed_TS_mel/{Train,Test}}/
  Czech/{Train,Test,precomputed_TS_mel/{Train,Test}}/
```

Raw WAV labels are inferred by the original dataset-specific scanners. Each precomputed feature must be an `.npy` tensor of the expected log-Mel representation and basename. **Acoustic feature generation parameters and original feature bytes are not supplied**, so independently derived features may not reproduce the paper's numbers. Raw participant details must not be uploaded publicly without data-provider permission.

A `--split-manifest` CSV is mandatory, with `client,split,path,participant_id,label`; split is `model_train`, `val`, `test`, or `excluded_dev`. The original parser requires **matching exact full paths** between the manifest and files scanned on disk. Relocating files changes the manifest hash and makes it impossible to claim the same exact historical manifest bytes unless the original paths can be preserved (e.g., mapped mount/symlink). The frozen original manifest is not included for privacy/path reasons; preserve and verify the original manifest separately.

## Training

```
python run_primary.py --method Proposed --seed 32 --split-manifest /secure/manifest.csv --data-root /secure/PD --output-root runs_publication --dry-run
python run_primary.py --method all --seed 32 --split-manifest /secure/manifest.csv --data-root /secure/PD --output-root runs_publication
python run_ablation_A_H.py --configuration F --seed 32 --split-manifest /secure/manifest.csv --data-root /secure/PD --output-root runs_ablation
```

Repeat for seeds `32 42 52 62 123`. Main Centralized/Local: 300 epochs; federated methods: 100 rounds × 3 local epochs; post-training personalization: 5 epochs. Other per-method optimizer settings are retained from the research scripts; they are not artificially made identical.

## Summaries from new launcher output paths

```
python 06_evaluation/summarize_public_runs.py --primary-root runs_publication --ablation-root runs_ablation --out results_public
python 06_evaluation/paired_mixed_effects.py --client-seed results_public/primary_client_seed.csv --bootstrap 3000 --output results_public/mixed_effects_reconstruction.csv
```

The first command fails loudly if any of the required 5 × 9 or 5 × 8 runs is missing. The second is an **independent balanced-design REML plus parametric bootstrap reconstruction**; it has not been compared against the original inferential program and must not be asserted to match manuscript reported P values without verification. The old `summarize_final_Eprime.py` remains for historical directory layouts and is not the public entry point.

## DP-SGD (optional, requires Opacus)

```
PD_DATA_ROOT=/secure/PD PYTHONPATH=common:05_DP_SGD python 05_DP_SGD/dp_train.py --manifest /secure/original-manifest.csv --root runs_dp --seed 32 --epsilon 10
PD_DATA_ROOT=/secure/PD PYTHONPATH=common:05_DP_SGD python 05_DP_SGD/dp_train.py --manifest /secure/original-manifest.csv --root runs_dp --seed 32 --control
PD_DATA_ROOT=/secure/PD PYTHONPATH=common:05_DP_SGD python 05_DP_SGD/summarize_dp.py --root runs_dp --eps 10 --control
```

Repeat both arms for all five seeds. The DP script checks the original manifest SHA-256 before full historical reproduction. `--allow-other-manifest` explicitly disables that SHA constraint for independent studies and **does not reproduce the fixed original experiment**. Sampling is Poisson, clipping is per-recording, noise is OS-entropy Box–Muller; ideal-Gaussian RDP accounting is conditional on all fixed inputs specified in Methods. Finite precision is not independently certified. Do not interpret as participant-level, adaptive-validation-protected, or jointly released five-model differential privacy.

## Test

```
python -m pytest -q tests
python -m compileall -q .
```

See `REPRODUCIBILITY_STATUS.md` for what is and is not verified, and `METHODS_ALIGNMENT.md` for detailed alignment and release caveats. No actual clinical recordings or numerical results are bundled.
