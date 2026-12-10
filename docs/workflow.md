# Project workflow

```mermaid
flowchart TD
    A[Official UNSW-NB15 train and test CSVs] --> B[Schema, labels, counts, missing values, and duplicate checks]
    B --> C[Exclude targets and identifiers; choose feature columns]
    C --> D{Evaluation tracks and follow-up analysis}
    D --> E[Closed-set reference: all attack families represented]
    D --> F[LOAFO: remove one entire attack family from training]
    E --> E1[Stratified 5-fold comparison: 5 supervised models]
    E --> E4[Reference-paper replication arm]
    E4 --> E5[Random oversampling + K-Means/GMM features + PCA to 10 components]
    E1 --> E2[Binary and multiclass results]
    E5 --> E2
    E2 --> E3[Imbalance ablations: matched no-port SMOTENC and numeric SMOTE variants]
    F --> F1[Supervised preprocessing: known-family fitting rows]
    F1 --> F2[Supervised models: known normal and known attacks]
    F --> F3[Novelty preprocessing and detectors: capped normal fitting rows only]
    F2 --> F4[Validation scores from normal rows choose 1% FPR threshold]
    F3 --> F4
    F4 --> G[Freeze models and thresholds]
    G --> H[Evaluate official test once for that run]
    H --> H1[Held-out attack recall and PR-AUC]
    H --> H2[Test-normal false-positive rate]
    H --> H3[Familiar-attack performance]
    H --> I[PCA and SHAP-ranked feature ablations]
    H --> J[Runtime, inference latency, memory, and feature dimensions]
    H --> M[Training-defined PSI by held-out family]
    M --> M1[Unweighted and Random-Forest-SHAP-weighted PSI]
    M1 --> N[Exploratory shift versus recall analysis]
    H1 --> K[Family-level confidence intervals and paired comparisons]
    H2 --> K
    H3 --> K
    I --> L[Tables, plots, report, and progress-meeting explanation]
    J --> L
    K --> L
    N --> L
```

## What each boundary protects

- **Targets and identifiers:** `label` and `attack_cat` define outcomes; they are never model inputs. `id`, `srcip`, and `dstip` are excluded to reduce shortcut learning.
- **Fitting versus validation:** fitting rows estimate preprocessing and model parameters. Validation normal rows set the alert threshold. Validation attack labels do not choose the threshold.
- **Held-out family:** no record from the held-out family in the official training CSV is used to fit preprocessing, train the model, resample classes, select features, or set thresholds.
- **Normal-only novelty path:** scaling, categorical vocabularies, and optional PCA for Isolation Forest, One-Class SVM, and LOF are fit only on the same capped normal fitting rows used by the detectors. The supervised path has its own preprocessing fit on normal plus known attacks.
- **Official test:** its labels are used to calculate final metrics after models, features, and thresholds are frozen. Held-out-family features are compared with fitting data for PSI only after that run's predictions are complete; the comparison does not change model decisions.
- **Shift index:** numeric bin edges and categorical reference levels come from fitting data. PSI is a descriptive distribution distance, not a causal explanation or a model-selection signal.
- **Two supervised evaluation tracks:** closed-set classification measures recognition of attack classes seen during training. LOAFO measures transfer to one attack family absent from training. The scores answer different questions. The PSI analysis is a follow-up description of the LOAFO outcomes.
- **Reference-paper reproduction:** the separate RO + SFE + PCA arm learns its ordinal encoding, oversampling, cluster assignments/probabilities, and PCA inside each training fold. The paper leaves cluster count and cluster-output encoding unspecified; those operational choices are recorded in the run config and metadata. This arm is a transparent reproduction adaptation, while the LOAFO track answers the submitted proposal's unseen-family question.
