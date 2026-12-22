# PhyCS-Former: cross-dataset Alzheimer's disease classification from EEG

Code for the paper **[PAPER TITLE]** by Fida Haque Shafi, Department of Electrical & Computer Engineering, Rajshahi University of Engineering & Technology (RUET), Bangladesh. Submitted to *Computers in Biology and Medicine*. Repository: https://github.com/FidaHaqueShafi/phycs-former-ad-eeg.

The repository trains PhyCS-Former (a ~0.23M-parameter transformer with self-supervised pretraining and domain adaptation) and compares it with baselines, in within-dataset and cross-dataset AD vs. healthy-control classification.

## Datasets (no EEG data is included)
| Name | Source | Use |
|---|---|---|
| Dataset A | OpenNeuro ds004504 (AD / FTD / CN), https://openneuro.org/datasets/ds004504 | Train/test, AD vs HC |
| Dataset B | CAUEEG (Chung-Ang University Hospital). **Cannot be redistributed.** Request access via https://forms.gle/gqas9pXfDZLPWqX97 (see https://github.com/ipis-mjkim/caueeg-dataset) | Train/test, dementia (AD-tagged) vs normal |
| Dataset C | OpenNeuro ds005048, https://openneuro.org/datasets/ds005048 | Test-only third cohort |

Preprocessed versions were uploaded as private Kaggle datasets named `dataset-a`, `dataset-b`, `dataset-c`; the notebooks read them from `/kaggle/input/`. Recreate them with notebooks 01, 04 and 15.

## Run order (`notebooks/`)
1. `01_datasetA_preprocess`, `04_datasetB_preprocess`, `15_datasetC_preprocess`: preprocessing.
2. `02_datasetA_baseline`: simple baselines on Dataset A.
3. `03_datasetA_phycs_ssl`, `03b_..._ablation`, `03c_..._tuning`: PhyCS-Former SSL, objective ablation, validation-only tuning (`configs/03c_best_config.json`).
4. `05_cross_dataset_A_B` and `05_tuned_colab`: main A→B and B→A experiment (`configs/05tuned_config.json`, `configs/config.json`).
5. `06_within_dataset_all_models` (run once per dataset), `06b_cross_dataset_baselines`: baselines.
6. `09_ablation_cross_dataset`: ablation.
7. `10_phycs_v2_cross_dataset`, `12_phycs_weight_averaging`, `13_ensemble_source_oof*`, `14_robustness`, `17_phycs_ideas125`: extra variants and ensembles (several are reported as negative results; check the paper for which are used).
8. `11_age_matching_cpu_check`, `16_lodo_test_on_C`: age check, test on Dataset C.
9. `07_xai*` (incl. 3-seed versions), `08_figures_tables`: explainability, figures, tables.
`utils/` holds the 10-metric and efficiency helper cells. `folds/` lists subject-level splits per seed and fold (`datasetA_folds_06A.csv`, `datasetB_folds_06B.csv`; columns seed, fold, subject, split).

## Kaggle settings
GPU T4 x2, Internet ON (to fetch pretrained baselines), Python 3. Attach the dataset(s) named above and edit the dataset paths/username at the top of each notebook (placeholder `YOUR_KAGGLE_USERNAME`). Free-tier quota is 30 GPU h/week; the full set needs roughly 20-25 h.

## Metrics
Accuracy, balanced accuracy, sensitivity, specificity, precision, F1, MCC, Cohen's kappa, ROC-AUC, PR-AUC, subject-level, with 95% CIs and DeLong/Wilcoxon tests. Outputs are CSVs (results, summary, subject_preds, probes) in `/kaggle/working/`.

## Citation
[Add the paper citation / Zenodo DOI after archiving.] Licence: MIT (see LICENSE).
