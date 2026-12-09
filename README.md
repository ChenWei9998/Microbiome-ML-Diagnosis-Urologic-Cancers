# Comprehensive Performance Evaluation of Machine Learning Models in Microbial Diagnosis of Urologic Cancers

This repository provides the reproducible, leakage-free analysis scripts, cross-validation split definitions, and summary evaluation tables supporting the revised manuscript submitted to *Frontiers in Oncology* (Manuscript ID: 1820898).

## Authors

- **Luo Lei**<sup>1</sup>
- **Wang Zhankun**<sup>1</sup>
- **Guan Fengju**<sup>2</sup>
- **Li Bin**<sup>1</sup>
- **Ma Xiaocheng**<sup>1</sup>
- **Chen Wei**<sup>1,\*</sup> (Corresponding Author; Email: [ChenWei9998@outlook.com](mailto:ChenWei9998@outlook.com))

1. Urological Department, The Affiliated Hospital of Qingdao University, Qingdao, 266000, China  
2. Operating Room, The Affiliated Hospital of Qingdao University, Qingdao, 266000, China  

## Public Sequence Accessions (No Raw Data Hosted Here)

Raw sequencing reads and sample-level abundance matrices are not stored in this repository. All raw 16S rRNA amplicon sequences are publicly available from their original repositories:

| Cohort | Cancer / Specimen | Cases / Controls | Accession | Notes |
| :--- | :--- | :---: | :--- | :--- |
| Chen et al. | RCC (stool) | 51 / 40 | NCBI `PRJNA842560` | 16S rRNA V3–V4 (Illumina NovaSeq PE250) |
| Bucevic Popovic et al. | BLCA (clean-catch midstream urine) | 12 / 11 | NCBI `PRJEB22327` | 16S rRNA V4 (Illumina MiSeq); excludes blank `ERR2804816` and ultra-low-depth `ERR2804810` |
| Zeng et al. | BLCA (clean-catch midstream urine) | 62 / 19 | NGDC `CRA003441` | 16S rRNA V4 (Illumina MiSeq); non-neoplastic urine controls |

Quality-filtered reads (`fastp v0.23.2`, Phred >= 20, zero ambiguous `N` bases) were taxonomically profiled using Parallel-META 3 against GreenGenes2 (97% similarity threshold) prior to downstream Python analyses.

## Repository Structure

```text
.
├── README.md
├── main.py                              # Unified entry point to run the full pipeline
├── requirements.txt                     # Python package dependencies
├── Supplementary_Table_S1.docx          # Complete performance tables (S1a–S1d) with 95% CIs
├── code/
│   ├── diversity_and_differential.py    # Alpha/beta diversity, PCoA, PERMANOVA, differential genera
│   ├── model_evaluation.py              # Leakage-free nested 5x3 CV & hold-out ML evaluation
│   ├── plot_figures.py                  # Generates Figures 1–4 (TIFF, PDF, PNG)
│   └── requirements.txt
├── splits/
│   ├── split.csv                        # Stratified 80:20 development vs. hold-out partition IDs
│   └── split_membership.csv             # Exact outer 5-fold CV & hold-out sample assignments
└── results/
    ├── alpha_stats.csv                  # Genus-level Chao1, Shannon, Simpson test results
    ├── beta_stats.csv                   # Bray-Curtis PERMANOVA statistics (9,999 permutations)
    ├── cohort_counts.csv                # Specimen-matched sample counts by cohort
    ├── performance.csv                  # AUROC, accuracy, sensitivity, specificity, PPV, NPV + 95% CIs
    ├── paired_model_auc.csv             # Two-sided paired DeLong AUROC comparisons
    ├── selected_features.csv            # Selected genera per development-set classifier
    └── fit_warnings.csv                 # Convergence log (0 warnings)
```

## Leakage-Free Machine Learning Pipeline

1. **Stratified 80:20 Split**: Each specimen-matched cohort (RCC stool `n = 91`; BLCA urine `n = 104`) is first partitioned 80:20 (stratified by study and disease status) into an 80% development set (`n = 72` RCC; `n = 83` BLCA) and a locked 20% independent hold-out test set (`n = 19` RCC; `n = 21` BLCA).
2. **Strictly Training-Fold Preprocessing**: Inside each training fold only:
   - Unclassified reads are excluded and genus relative abundances are transformed (`raw`, `sqrt`, or `log1p(10000 * x)`).
   - Prior to oversampling, genera are ranked by absolute Pearson correlation with disease status (averaged across the two studies for BLCA) to select the top `k` (`5`, `10`, or `20`) genera.
   - `1:1` random oversampling is applied strictly within each training fold (within each study for BLCA); validation and hold-out test sets are never oversampled.
   - Zero-mean unit-variance standardization (`StandardScaler`) is fitted strictly on the balanced training fold (within each study for BLCA) and applied directly to validation/test folds.
3. **Nested Cross-Validation and Single Hold-Out Evaluation**: Eight classifiers (`LogisticRegression`, `Linear SVC`, `Radial SVC`, `GaussianNB`, `DecisionTreeClassifier`, `RandomForestClassifier`, `XGBClassifier`, and `MLPClassifier`) are evaluated using nested cross-validation (5 outer folds, 3 inner folds tuning `k` and transformation) on the 80% development set, followed by 5-fold CV tuning on the development set and a single test evaluation on the 20% hold-out set at a probability threshold of `0.50` (`0.0` decision margin for SVMs).
4. **Statistical Uncertainty and Model Comparisons**: 95% CIs are computed using 10,000 stratified bootstrap resamples for AUROC and Wilson score intervals for proportions. Classifier AUROCs are compared via two-sided paired DeLong tests.

## Summary Performance

| Classifier | RCC Stool Nested CV (`n = 72`)<br>AUROC / Acc | RCC Stool Hold-out (`n = 19`)<br>AUROC (95% CI) / Acc | BLCA Urine Nested CV (`n = 83`)<br>AUROC / Acc | BLCA Urine Hold-out (`n = 21`)<br>AUROC (95% CI) / Acc |
| :--- | :---: | :---: | :---: | :---: |
| Logistic regression | 0.924 / 81.9% | 1.000 (1.000–1.000) / 89.5% | 0.749 / 72.3% | 0.622 (0.289–0.933) / 61.9% |
| Linear SVM | 0.904 / 81.9% | 0.955 (0.830–1.000) / 94.7% | 0.703 / 69.9% | 0.622 (0.300–0.933) / 61.9% |
| Radial SVM | 0.921 / 83.3% | 0.977 (0.898–1.000) / 94.7% | 0.714 / 71.1% | 0.600 (0.311–0.867) / 57.1% |
| Naive Bayes | 0.958 / 86.1% | 0.920 (0.761–1.000) / 84.2% | 0.726 / 68.7% | 0.767 (0.522–0.956) / 66.7% |
| Decision tree | 0.899 / 83.3% | 0.983 (0.932–1.000) / 84.2% | 0.713 / 73.5% | 0.794 (0.556–1.000) / 81.0% |
| **Random forest** | **0.952 / 86.1%** | **1.000 (1.000–1.000) / 89.5%** | **0.741 / 73.5%** | **0.822 (0.578–1.000) / 85.7%** |
| **XGBoost** | **0.932 / 86.1%** | **0.977 (0.898–1.000) / 89.5%** | **0.790 / 75.9%** | **0.833 (0.500–1.000) / 85.7%** |
| Neural network | 0.907 / 84.7% | 0.989 (0.932–1.000) / 94.7% | 0.718 / 65.1% | 0.656 (0.389–0.889) / 61.9% |

Full metrics including sensitivity, specificity, PPV, NPV, confusion-matrix counts, and 95% CIs are available in [`Supplementary_Table_S1.docx`](Supplementary_Table_S1.docx) and [`results/performance.csv`](results/performance.csv).

## Reproduction

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Place the compiled `genus.csv`, `alpha.tsv`, and `sample_manifest.csv` files (from Supplementary Data 1 accompanying the manuscript) in `inputs/`, then run:

```bash
python main.py
```

Or execute individual steps directly:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python code/diversity_and_differential.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python code/model_evaluation.py
python code/plot_figures.py figures
```

## Contact

For questions regarding the code or study, please contact **Chen Wei** at [ChenWei9998@outlook.com](mailto:ChenWei9998@outlook.com).
