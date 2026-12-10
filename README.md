# CSC 586: Detecting Novel Cyberattacks

Reproducible implementation of the submitted proposal, *Detecting Novel Cyberattacks Through Anomaly Detection and Distribution Shift: A Comparative Evaluation of Held-Out Attack Families*.

The primary research question is whether supervised classifiers and normal-only novelty detectors can flag an attack family completely absent from model development while keeping false alarms on normal traffic manageable. The project also includes the instructor-requested closed-set binary/multiclass benchmark, class-imbalance study, SHAP feature ablation, PCA comparison, statistical analysis, and computational measurements.

Read the [research plan](docs/project_plan.md), [workflow diagram](docs/workflow.md), [progress-meeting guide](docs/meeting_guide.md), [meeting brief](docs/progress_meeting_brief.md), and [pipeline walkthrough](docs/pipeline_interworkings.md) before interpreting the outputs.

The observed Python and package versions for the completed LOAFO run are recorded in [the software environment note](docs/software_versions.md) and the supplied `run_metadata.json`. `requirements.txt` pins the recorded package versions and keeps constraints for supporting libraries whose versions were not included in the run metadata.

## Dataset and storage

Use the official UNSW-NB15 partitions:

- `data/raw/UNSW_NB15_training-set.csv`
- `data/raw/UNSW_NB15_testing-set.csv`

The current project data stays on the HPC filesystem. Do not commit the raw CSVs, account tokens, scheduler logs, or private storage paths. The dataset reference is the [UNSW-NB15 dataset page](https://research.unsw.edu.au/projects/unsw-nb15-dataset).

## Methods

### Closed-set reference benchmark

Stratified five-fold group CV compares Decision Tree, Random Forest, Extra Trees, XGBoost, and Logistic Regression on binary normal/attack and multiclass attack-family labels. Exact repeated feature rows stay together in a fold. Final closed-set metrics are calculated on the official test partition. The focused multiclass imbalance study compares no sampling, class weighting, RandomOverSampler, and SMOTENC on a mixed feature set without raw source/destination ports; binary flags are treated as categorical. On a matched numeric-continuous no-port feature set, it also compares SMOTE, BorderlineSMOTE, and ADASYN against the same no-sampling, class-weight, and random-over baselines. The output records each feature mode and sampler status.

### Unseen-family primary experiment

For each eligible family, remove it from the official training partition before fitting preprocessing or models. Fit the five supervised models using normal and known attacks. Fit separate preprocessing and optional PCA for Isolation Forest, One-Class SVM, and novelty-mode Local Outlier Factor using only the same fixed, seeded cap of normal fitting rows given to those detectors. This keeps the full novelty pipeline normal-only. Each model's alert threshold is selected from normal validation scores at the configured 1% false-positive target. After settings are fixed, score the official test partition for the reported benchmark metrics.

**Test-set history:** the initial Random Forest/Isolation Forest pilot and the expanded benchmark have both been evaluated on the official test partition. The supplied terminal transcript contains repeated completion messages for the closed-set, reference, and LOAFO runs; confirm whether these are repeated executions or transcript duplication. Re-running the same fixed configuration does not create independent evidence, and the official test is not a blind holdout. Freeze choices now, do not tune against these test metrics, and report the latest saved outputs as benchmark results with this limitation.

Run each model with and without PCA. For no-PCA Random Forest, TreeSHAP ranks original input features using a seeded sample of fitting rows; a top-k model and a model with bottom-ranked features removed provide the feature ablation. Neither test examples nor the held-out family's training examples select features.

After each holdout's predictions are complete, a separate exploratory analysis measures feature shift from the known-family fitting rows to the held-out family's official-test rows using training-defined PSI bins. It relates mean family PSI to held-out recall descriptively; it does not tune models and is not interpreted as causal evidence.

## HPC setup and run order

For a copy-and-run checklist, see [the HPC runbook](docs/hpc_runbook.md). The source bundle contains code and documentation only; keep the two dataset CSVs in `data/raw/` on the HPC.

From the project root on the HPC filesystem. On a cluster with a preinstalled scientific Python stack or a home quota, follow [the HPC runbook](docs/hpc_runbook.md) before creating a virtual environment or installing anything. The runbook checks existing modules and uses a NumPy/SHAP pair compatible with the reported HPC environment.

```bash
# Use this setup only in a fresh environment with enough storage/quota.
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# Software-only end-to-end smoke; generates and discards a small synthetic dataset.
python scripts/smoke_pipeline.py

# After confirming the environment's NumPy/Numba compatibility, also exercise TreeSHAP.
python scripts/smoke_pipeline.py --with-shap

python scripts/inspect_data.py \
  --train data/raw/UNSW_NB15_training-set.csv \
  --test data/raw/UNSW_NB15_testing-set.csv

# Smoke run: one family, without PCA or SHAP, to check package imports and resources.
python scripts/run_experiments.py \
  --train data/raw/UNSW_NB15_training-set.csv \
  --test data/raw/UNSW_NB15_testing-set.csv \
  --max-holdout-families 1 --skip-pca --skip-shap \
  --output-dir reports/smoke_core

# Explainability smoke run: one family with SHAP, still without PCA.
python scripts/run_experiments.py \
  --train data/raw/UNSW_NB15_training-set.csv \
  --test data/raw/UNSW_NB15_testing-set.csv \
  --holdout Generic --skip-pca \
  --output-dir reports/smoke_shap

# Full closed-set 5-fold benchmark and focused imbalance study.
python scripts/run_closed_set.py \
  --train data/raw/UNSW_NB15_training-set.csv \
  --test data/raw/UNSW_NB15_testing-set.csv

# Leakage-aware adaptation of the linked paper's RO + SFE + 10-component PCA method.
# First run a one-model/two-fold HPC smoke with reduced cluster settings and separate outputs.
python scripts/run_reference_replication.py \
  --train data/raw/UNSW_NB15_training-set.csv \
  --test data/raw/UNSW_NB15_testing-set.csv \
  --folds 2 --models DecisionTree --clusters 3 \
  --cluster-fit-cap 2000 --pca-components 5 \
  --output-dir reports/reference_smoke

# Then run the configured paper-method reproduction.
python scripts/run_reference_replication.py \
  --train data/raw/UNSW_NB15_training-set.csv \
  --test data/raw/UNSW_NB15_testing-set.csv

# Full LOAFO suite with PCA and SHAP feature ablations.
python scripts/run_experiments.py \
  --train data/raw/UNSW_NB15_training-set.csv \
  --test data/raw/UNSW_NB15_testing-set.csv

# Family-level intervals and paired comparisons for the LOAFO outputs.
python scripts/analyze_results.py \
  --metrics reports/tables/metrics.csv \
  --per-attack reports/tables/per_attack_recall.csv \
  --config reports/run_config.json \
  --feature-shift reports/tables/feature_shift_summary.csv \
  --feature-shift-by-feature reports/tables/feature_shift_by_feature.csv \
  --shap-feature-importance reports/tables/shap_feature_importance.csv \
  --output-dir reports/tables
```

If you created `.venv`, activate it at the start of each session. Otherwise use the HPC Python environment whose package versions you checked in the runbook; avoid installing into the cluster's shared base environment.

The default `n_jobs: null` derives a worker limit from the process CPU affinity, scheduler allocation (Slurm, PBS, or LSF when available), and logical CPU count, then uses the smallest detected limit. The same limit caps estimator workers, joblib workers, and BLAS/OpenMP thread pools and is recorded in each run's metadata. Set `n_jobs` to a positive integer in `config/experiment.json` to request fewer workers; the request is still capped by the detected allocation.

Before full runs, review `data_quality.csv` for exact train/test feature-row overlap or conflicting duplicate labels. Do not run the full experiment until both smoke runs confirm that XGBoost, SHAP, One-Class SVM, and LOF work in the HPC environment; the closed-set run also checks SMOTENC. One-Class SVM with an RBF kernel can be expensive; LOF uses novelty mode and scores only validation/test rows. Both are constrained by the configured normal-training cap. Record any deliberate configuration change before examining final-test metrics.

The full suite is designed to run each stage independently. Outputs in `reports/` are derived from raw data and are safe to regenerate. Keep a copy of the exact config and metadata for every run.

The reference-paper reproduction arm runs the described RandomOverSampler + K-Means/Gaussian-Mixture feature embedding + ten-component PCA method with Decision Tree, Random Forest, Extra Trees, and XGBoost on closed-set binary and multiclass tasks. The article does not specify the SFE cluster count or output encoding, so this implementation uses the values recorded in `config/experiment.json` and its `run_metadata.json`: ten clusters, one-hot K-Means assignments, diagonal-GMM component probabilities, and a seeded 20,000-row cap for fitting the clusterers. The paper's method section places preprocessing, resampling, SFE, and PCA before its data split; this implementation fits all learned steps inside each training fold to avoid leakage. It also preserves the official train/test partitions, original attack-family labels, and duplicate rows, reporting duplicate audits instead of merging or dropping rows that could alter the LOAFO question. The instructor requested five-fold or stratified K-fold analysis, while the paper reports ten-fold CV; this implementation uses stratified group five-fold CV to keep exact repeated feature rows together. Treat the results as a leakage-aware reproduction adaptation, not an exact reproduction of the paper's reported scores.

## Outputs

### Inspection

- `reports/tables/dataset_counts.csv`: class counts and proportions for both official partitions.
- `reports/tables/holdout_eligibility.csv`: whether each family appears in both partitions and is eligible.
- `reports/tables/data_quality.csv`: missing values, repeated feature rows, same-feature groups with conflicting binary/family labels within each partition, and exact shared train/test feature-row hashes or labels. These checks report possible issues; they do not silently delete observations.

### Closed-set and imbalance benchmarks

- `closed_set_cv_metrics.csv` and `closed_set_cv_summary.csv`: fold-level metrics and mean/standard deviation for both tasks.
- `closed_set_test_metrics.csv`, `closed_set_confusion_matrices.csv`, and `closed_set_per_class_recall.csv`: final official-test metrics for the five supervised models.
- `imbalance_cv_metrics.csv`, `imbalance_cv_summary.csv`, and `imbalance_test_metrics.csv`: multiclass Random Forest/XGBoost results, grouped by feature mode and sampler. A sampler status shows when a method could not generate any examples in a fold.
- `reports/closed_set_run_config.json` and `closed_set_run_metadata.json`: resolved settings, train/test hashes, software and compute environment, model and sampler lists, and run status. A status of `running` means the run did not reach its normal completion point.
- `reports/reference_replication/reference_sfe_pca_cv_metrics.csv` and `reference_sfe_pca_cv_summary.csv`: fold-level and aggregate binary/multiclass results for the paper-style RO + SFE + 10-component PCA method.
- `reports/reference_replication/reference_sfe_pca_test_metrics.csv`, `reference_sfe_pca_confusion_matrices.csv`, and `reference_sfe_pca_per_class_recall.csv`: final official-test results after fitting the reproduction arm on the full official training partition.
- `reports/reference_replication/run_config.json`, `run_metadata.json`, and `run_warnings.csv`: resolved settings, dataset hashes, software/compute environment, fold count, operational SFE choices, run status, and captured Python warnings.

### LOAFO experiments

- `metrics.csv`: one row per held-out family, model, and PCA/feature-ablation variant.
- `summary_metrics.csv`: mean and standard deviation across held-out-family runs.
- `per_attack_recall.csv`: recall for every test attack family in every run.
- `shap_feature_importance.csv`: per-family global feature ranking from Random Forest TreeSHAP.
- `feature_shift_summary.csv` and `feature_shift_by_feature.csv`: fitting-defined, per-family and per-feature PSI comparisons; exploratory only.
- `heldout_recall.png`, `test_fpr.png`, and `pca_effects.png`: primary comparisons.
- `run_config.json` and `run_metadata.json`: settings, data hashes, software versions, schema, platform, available CPU count, scheduler allocation fields, effective parallel-worker limit, numerical-library thread settings when present, and run status.

For the closed-set and LOAFO runs, use the metadata status before interpreting tables: `complete` means the configured run reached its final reporting step; `running` means it stopped before that point and its outputs may be partial.

After the LOAFO run, `analyze_results.py` adds:

- `summary_confidence_intervals.csv`: equal-weight family bootstrap intervals for recall, FPR, and compute metrics.
- `per_attack_recall_confidence_intervals.csv`: Wilson interval for each family's recall.
- `paired_family_comparisons.csv`: exact paired sign-flip tests on held-out recall across the same attack-family holdouts with Holm correction. Test-normal FPR comparisons across holdouts remain descriptive because those runs reuse the same official test-normal rows.
- `feature_shift_recall_association.csv` and `reports/figures/feature_shift_vs_heldout_recall.png`: descriptive Spearman correlation and family-bootstrap intervals between feature shift and held-out recall. Nine families are too few for a strong inferential claim.
- When the same run includes SHAP output, `feature_shift_shap_weighted_by_feature.csv`, `feature_shift_shap_weighted_by_family.csv`, `feature_shift_shap_weighted_association.csv`, `feature_shift_shap_weighted_comparison.csv`, and `reports/figures/feature_shift_shap_weighted_vs_recall.png`: the feature table lists SHAP weights and each feature's weighted PSI contribution; the summary compares unweighted PSI with a Random-Forest-SHAP-weighted PSI against no-PCA Random Forest held-out recall, with a paired family-bootstrap interval for the difference in absolute correlations. The weights come from fitting rows; this is exploratory and uses only nine family-level observations.
- `reports/figures/family_level_uncertainty.png`: no-PCA held-out recall and test FPR with family-level bootstrap intervals.

The primary aggregate gives equal weight to each held-out family. Also show per-family results because Worms has only 44 official test examples in the previously inspected partition; its interval will be wide. Cross-validation folds and attack-family holdouts are different units and must not be pooled as if independent.

## GitHub contents

Commit source code, scripts, documentation, requirements, configuration, citations, and reviewed report/results. Do not commit the raw dataset, caches, virtual environments, generated temporary files, HPC credentials, or private paths. The run metadata records hashes of the input CSVs so data identity is documented without uploading the data.
