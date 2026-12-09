"""Leakage-free nested cross-validation and independent hold-out evaluation of eight ML classifiers."""
from itertools import combinations
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from joblib import dump
from scipy.special import expit
from scipy.stats import false_discovery_control, norm
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / 'inputs'
OUT = ROOT / 'results'
OUT.mkdir(parents=True, exist_ok=True)

M = pd.read_csv(IN / 'sample_manifest.csv', index_col='sample_id').sort_index()
splits = pd.read_csv(IN / 'split.csv', index_col='SampleID').loc[M.index]
assert (M.case == splits.case).all() and (M.task == splits.cohort).all()

GENUS_DF = pd.read_csv(IN / 'genus.csv', index_col=0).drop(columns='Unclassified').loc[M.index]
X_RAW = GENUS_DF.to_numpy(float)
TAXA_NAMES = GENUS_DF.columns.to_numpy()
Y = M.case.to_numpy(int)
STUDY = M.study.to_numpy()
STRATA = np.array([f'{s}_{y}' for s, y in zip(STUDY, Y)])

GRID = [(k, kind) for kind in ('raw', 'sqrt', 'log') for k in (5, 10, 20)]

MODELS = {
    'Logistic regression': lambda: LogisticRegression(C=0.1, max_iter=2000),
    'Linear SVM': lambda: SVC(kernel='linear', C=0.5),
    'Radial SVM': lambda: SVC(C=1.0),
    'Naive Bayes': lambda: GaussianNB(var_smoothing=1e-3),
    'Decision tree': lambda: DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, random_state=42),
    'Random forest': lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=2, max_features='sqrt', random_state=42, n_jobs=1),
    'XGBoost': lambda: XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, reg_lambda=2.0, n_jobs=1, random_state=42),
    'Neural network': lambda: MLPClassifier(hidden_layer_sizes=(32,), alpha=0.2, solver='lbfgs', max_iter=5000, random_state=42),
}


def transform(arr: np.ndarray, kind: str) -> np.ndarray:
    if kind == 'raw':
        return arr
    if kind == 'sqrt':
        return np.sqrt(arr)
    if kind == 'log':
        return np.log1p(10000.0 * arr)
    raise ValueError(kind)


def corr_vec(xt: np.ndarray, yy: np.ndarray):
    c = xt - xt.mean(axis=0)
    yc = yy - yy.mean()
    nm = np.sqrt((c ** 2).sum(axis=0) * (yc ** 2).sum())
    ok = nm > 1e-12
    sc = np.zeros(len(nm))
    sc[ok] = (yc @ c[:, ok]) / nm[ok]
    return sc, ok


def prepare_fold(tr: np.ndarray, te: np.ndarray, k: int, kind: str, task: str):
    """Strictly fold-internal feature ranking, class-balanced oversampling, and within-cohort standardization."""
    assert not (set(tr) & set(te)), 'Data leakage guard triggered: train and assessment overlap!'
    xt = transform(X_RAW[tr], kind)
    xv = transform(X_RAW[te], kind)
    yy = Y[tr]

    sc, ok = corr_vec(xt, yy)
    if task == 'BLCA':
        st_tr = STUDY[tr]
        parts = [corr_vec(xt[st_tr == u], yy[st_tr == u])[0]
                 for u in np.unique(st_tr) if len(np.unique(yy[st_tr == u])) == 2]
        if parts:
            sc = np.mean(parts, axis=0)
    sc = np.where(ok, np.abs(sc), -np.inf)
    sel = np.argsort(-sc, kind='stable')[:min(k, int(ok.sum()))]

    rng = np.random.default_rng(42)
    u_parts, y_parts = [], []
    v = np.zeros((len(te), len(sel)))
    scalers = {}
    for st_name in np.unique(STUDY[tr]):
        mtr = np.flatnonzero(STUDY[tr] == st_name)
        mte = np.flatnonzero(STUDY[te] == st_name)
        top = int(np.bincount(yy[mtr]).max())
        bal_idx = np.concatenate([
            np.r_[g, rng.choice(g, top - len(g), replace=True)]
            for cl in (0, 1) if len(g := mtr[yy[mtr] == cl])
        ])
        scaler = StandardScaler().fit(xt[bal_idx][:, sel])
        scalers[st_name] = scaler
        u_parts.append(scaler.transform(xt[bal_idx][:, sel]))
        y_parts.append(yy[bal_idx])
        if len(mte):
            v[mte] = scaler.transform(xv[mte][:, sel])

    u_all = np.vstack(u_parts)
    y_all = np.concatenate(y_parts)
    perm = rng.permutation(len(y_all))
    return u_all[perm], y_all[perm], v, sel, scalers


def predict_score(model, v: np.ndarray) -> np.ndarray:
    return expit(model.decision_function(v)) if isinstance(model, SVC) else model.predict_proba(v)[:, 1]


def wilson(num: int, den: int):
    if den == 0:
        return (np.nan, np.nan, np.nan)
    z = norm.ppf(0.975)
    p = num / den
    denom = 1.0 + z * z / den
    center = (p + z * z / (2.0 * den)) / denom
    radius = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * den)) / den) / denom
    return (float(p), float(max(0.0, center - radius)), float(min(1.0, center + radius)))


def win_matrix(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    return (pos[:, None] > neg) + 0.5 * (pos[:, None] == neg)


def boot_resamples(w: np.ndarray, rng: np.random.Generator, n_boot: int = 10000) -> np.ndarray:
    a, b = w.shape
    cases = rng.multinomial(a, np.full(a, 1.0 / a), size=n_boot)
    controls = rng.multinomial(b, np.full(b, 1.0 / b), size=n_boot)
    return np.einsum('bi,ij,bj->b', cases, w, controls, optimize=True) / (a * b)


def run():
    pred_rows, tuning_rows, feature_rows, split_rows, warn_rows = [], [], [], [], []
    models_dir = OUT / 'fitted_models'
    models_dir.mkdir(exist_ok=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)

        for task in ('RCC', 'BLCA'):
            ids = np.flatnonzero(M.task.to_numpy() == task)
            dev = ids[splits.partition.to_numpy()[ids] == 'development']
            te = ids[splits.partition.to_numpy()[ids] == 'test']
            assert not (set(dev) & set(te))

            outer_folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(dev, STRATA[dev]))

            # 1. Nested 5x3 cross-validation within 80% development set
            for fold_idx, (ot, ov) in enumerate(outer_folds, 1):
                tr_idx, va_idx = dev[ot], dev[ov]
                for idx in tr_idx:
                    split_rows.append([task, 'development_nested', fold_idx, M.index[idx], 'train'])
                for idx in va_idx:
                    split_rows.append([task, 'development_nested', fold_idx, M.index[idx], 'assessment'])

                inner_folds = list(StratifiedKFold(3, shuffle=True, random_state=42).split(tr_idx, STRATA[tr_idx]))
                cached_inner = {
                    (j, k, kind): prepare_fold(tr_idx[it], tr_idx[iv], k, kind, task)
                    for j, (it, iv) in enumerate(inner_folds)
                    for (k, kind) in GRID
                }

                for mname, make in MODELS.items():
                    best_cfg, best_auc = GRID[0], -1.0
                    for (k, kind) in GRID:
                        fold_vals = []
                        for j, (_, iv) in enumerate(inner_folds):
                            u, b, v, _, _ = cached_inner[(j, k, kind)]
                            est = make().fit(u, b)
                            fold_vals.append(roc_auc_score(Y[tr_idx[iv]], predict_score(est, v)))
                        mean_val = float(np.mean(fold_vals))
                        tuning_rows.append([task, 'development_nested', fold_idx, mname, k, kind, mean_val])
                        if mean_val > best_auc:
                            best_auc = mean_val
                            best_cfg = (k, kind)

                    u, b, v, sel, _ = prepare_fold(tr_idx, va_idx, *best_cfg, task)
                    est = make().fit(u, b)
                    sc = predict_score(est, v)
                    yp = (sc >= 0.5).astype(int)
                    for idx, sval, pval in zip(va_idx, sc, yp):
                        pred_rows.append([task, 'development_nested', fold_idx, mname, M.index[idx], STUDY[idx], int(Y[idx]), float(sval), int(pval), 0.5])

            # 2. Final tuning by 5-fold CV on full 80% development set -> single evaluation on 20% hold-out test set
            for idx in dev:
                split_rows.append([task, 'fixed_holdout', 1, M.index[idx], 'train'])
            for idx in te:
                split_rows.append([task, 'fixed_holdout', 1, M.index[idx], 'assessment'])

            cached_dev = {
                (j, k, kind): prepare_fold(dev[it], dev[iv], k, kind, task)
                for j, (it, iv) in enumerate(outer_folds)
                for (k, kind) in GRID
            }

            saved_task_models = {}
            for mname, make in MODELS.items():
                best_cfg, best_auc = GRID[0], -1.0
                for (k, kind) in GRID:
                    fold_vals = []
                    for j, (_, iv) in enumerate(outer_folds):
                        u, b, v, _, _ = cached_dev[(j, k, kind)]
                        est = make().fit(u, b)
                        fold_vals.append(roc_auc_score(Y[dev[iv]], predict_score(est, v)))
                    mean_val = float(np.mean(fold_vals))
                    tuning_rows.append([task, 'fixed_holdout', 1, mname, k, kind, mean_val])
                    if mean_val > best_auc:
                        best_auc = mean_val
                        best_cfg = (k, kind)

                u, b, v, sel, scalers = prepare_fold(dev, te, *best_cfg, task)
                est = make().fit(u, b)
                sc = predict_score(est, v)
                yp = (sc >= 0.5).astype(int)
                for rank_order, col_idx in enumerate(sel, 1):
                    feature_rows.append([task, mname, best_cfg[0], best_cfg[1], rank_order, TAXA_NAMES[col_idx]])
                for idx, sval, pval in zip(te, sc, yp):
                    pred_rows.append([task, 'fixed_holdout', 1, mname, M.index[idx], STUDY[idx], int(Y[idx]), float(sval), int(pval), 0.5])
                saved_task_models[mname] = {
                    'estimator': est,
                    'k': best_cfg[0],
                    'transform': best_cfg[1],
                    'features': TAXA_NAMES[sel].tolist(),
                    'scalers': scalers,
                    'threshold': 0.5,
                    'cv_selection_auc': best_auc,
                    'development_samples': M.index[dev].tolist(),
                }
            dump(saved_task_models, models_dir / f'{task}_holdout_models.joblib')

        for w in caught:
            warn_rows.append([str(w.category.__name__), str(w.message)])

    pred_df = pd.DataFrame(pred_rows, columns=['task', 'design', 'fold', 'model', 'sample_id', 'study', 'case', 'score', 'prediction', 'threshold'])
    pred_df.to_csv(OUT / 'predictions.csv', index=False)
    pd.DataFrame(tuning_rows, columns=['task', 'design', 'fold', 'model', 'k', 'transform', 'cv_auc']).to_csv(OUT / 'cv_tuning.csv', index=False)
    pd.DataFrame(feature_rows, columns=['task', 'model', 'k', 'transform', 'rank', 'genus']).to_csv(OUT / 'selected_features.csv', index=False)
    pd.DataFrame(split_rows, columns=['task', 'design', 'fold', 'sample_id', 'role']).to_csv(OUT / 'split_membership.csv', index=False)
    pd.DataFrame(warn_rows, columns=['category', 'message']).to_csv(OUT / 'fit_warnings.csv', index=False)

    # Compute comprehensive performance metrics + 95% CIs
    perf_rows = []
    for (task, design, mname), g in pred_df.groupby(['task', 'design', 'model'], sort=False):
        rng = np.random.default_rng(701)
        areas, boots = [], []
        for _, fg in g.sort_values('sample_id').groupby('fold'):
            pos = fg.loc[fg.case.eq(1), 'score'].to_numpy(float)
            neg = fg.loc[fg.case.eq(0), 'score'].to_numpy(float)
            w = win_matrix(pos, neg)
            auc_val = float(w.mean())
            np.testing.assert_allclose(auc_val, roc_auc_score(fg.case, fg.score))
            areas.append(auc_val)
            boots.append(boot_resamples(w, rng))
        auc_mean = float(np.mean(areas))
        auc_lo, auc_hi = [float(q) for q in np.quantile(np.mean(boots, axis=0), [0.025, 0.975])]

        tn = int(((g.case == 0) & (g.prediction == 0)).sum())
        fp = int(((g.case == 0) & (g.prediction == 1)).sum())
        fn = int(((g.case == 1) & (g.prediction == 0)).sum())
        tp = int(((g.case == 1) & (g.prediction == 1)).sum())

        row = {
            'task': task, 'design': design, 'model': mname,
            'n': len(g), 'cases': tp + fn, 'controls': tn + fp,
            'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp,
            'auc': auc_mean, 'auc_lo': auc_lo, 'auc_hi': auc_hi,
        }
        for key, num, den in [
            ('accuracy', tn + tp, len(g)),
            ('sensitivity', tp, tp + fn),
            ('specificity', tn, tn + fp),
            ('ppv', tp, tp + fp),
            ('npv', tn, tn + fn),
        ]:
            est, lo, hi = wilson(num, den)
            row[key], row[f'{key}_lo'], row[f'{key}_hi'] = est, lo, hi
        perf_rows.append(row)

    perf_df = pd.DataFrame(perf_rows)
    perf_df.to_csv(OUT / 'performance.csv', index=False)

    # Paired DeLong comparisons across the 8 models (both unadjusted p and BH-adjusted q)
    contrast_frames = []
    for (task, design), td_rows in pred_df.groupby(['task', 'design'], sort=False):
        stats = []
        model_order = list(MODELS.keys())
        groups = {m: td_rows[td_rows.model.eq(m)].sort_values('sample_id') for m in model_order}
        for left, right in combinations(model_order, 2):
            a_all, b_all = groups[left], groups[right]
            assert a_all.sample_id.tolist() == b_all.sample_id.tolist()
            fold_deltas, fold_vars = [], []
            for (_, a), (_, b) in zip(a_all.groupby('fold'), b_all.groupby('fold')):
                pos_a, neg_a = a.loc[a.case.eq(1), 'score'].to_numpy(float), a.loc[a.case.eq(0), 'score'].to_numpy(float)
                pos_b, neg_b = b.loc[b.case.eq(1), 'score'].to_numpy(float), b.loc[b.case.eq(0), 'score'].to_numpy(float)
                diff = win_matrix(pos_a, neg_a) - win_matrix(pos_b, neg_b)
                v_pos = diff.mean(axis=1)
                v_neg = diff.mean(axis=0)
                fold_deltas.append(float(diff.mean()))
                fold_vars.append(float(v_pos.var(ddof=1) / len(v_pos) + v_neg.var(ddof=1) / len(v_neg)))
            k_folds = len(fold_deltas)
            delta = float(np.mean(fold_deltas))
            se = float(np.sqrt(np.sum(fold_vars)) / k_folds)
            pval = float(2 * norm.sf(abs(delta / se))) if se > 0 else (1.0 if np.isclose(delta, 0.0) else np.nan)
            stats.append([task, design, left, right, delta, pval])
        frame = pd.DataFrame(stats, columns=['task', 'design', 'left', 'right', 'auc_left_minus_right', 'p_delong'])
        ok = frame.p_delong.notna()
        frame.loc[ok, 'q_bh'] = false_discovery_control(frame.loc[ok, 'p_delong'].to_numpy())
        contrast_frames.append(frame)
    pd.concat(contrast_frames, ignore_index=True).to_csv(OUT / 'paired_model_auc.csv', index=False)

    print(f'Completed with {len(warn_rows)} convergence warnings.')
    print(perf_df[['task', 'design', 'model', 'auc', 'accuracy', 'sensitivity', 'specificity', 'ppv', 'npv']].round(3).to_string(index=False))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
