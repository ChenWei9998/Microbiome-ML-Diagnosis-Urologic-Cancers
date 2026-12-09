# Cross-Validation and Hold-Out Split Definitions

This folder stores the exact sample assignment lists (by public NCBI/NGDC sequencing run ID only; zero raw sequences or abundance data):

- `split.csv`: Stratified 80:20 development vs. independent hold-out test partition for RCC stool (`PRJNA842560`, `n = 91`) and BLCA urine (`PRJEB22327` + `CRA003441`, `n = 104`).
- `split_membership.csv`: Exact fold-by-fold train/assessment sample assignments across all nested 5-fold cross-validation outer folds and fixed hold-out evaluations.
