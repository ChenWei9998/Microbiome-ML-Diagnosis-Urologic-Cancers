"""Specimen-matched diversity, ordination, PERMANOVA, and differential genus analysis."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import mannwhitneyu, rankdata, norm, false_discovery_control

ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / 'inputs'
OUT = ROOT / 'results'
OUT.mkdir(parents=True, exist_ok=True)

meta = pd.read_csv(IN / 'sample_manifest.csv', index_col='sample_id').sort_index()
alpha = pd.read_csv(IN / 'alpha.tsv', sep='\t', index_col=0)
alpha.index = alpha.index.str.strip()
genus_full = pd.read_csv(IN / 'genus.csv', index_col=0).loc[meta.index]
genus = genus_full.drop(columns='Unclassified')


def strat_p(x: np.ndarray, y: np.ndarray, study: np.ndarray) -> float:
    """Van Elteren within-study stratified rank-sum test (two-sided)."""
    u = var = 0.0
    for level in np.unique(study):
        idx = study == level
        v = x[idx]
        z = y[idx]
        n = len(z)
        n1 = int(z.sum())
        n0 = n - n1
        r = rankdata(v)
        dev = r - r.mean()
        u += dev[z == 1].sum() / (n + 1)
        var += n1 * n0 * np.sum(dev ** 2) / (n * (n - 1) * (n + 1) ** 2)
    return float(2 * norm.sf(abs(u) / np.sqrt(var))) if var > 0 else 1.0


meta.groupby(['task', 'study', 'specimen', 'case']).size().rename('n').to_csv(OUT / 'cohort_counts.csv')

div_rows, beta_rows, coord_rows, alpha_rows, diff_rows = [], [], [], [], []

for task in ['RCC', 'BLCA']:
    m = meta[meta.task.eq(task)].sort_index()
    y = m.case.to_numpy(int)
    st = m.study.to_numpy()
    A = alpha.loc[m.index]

    for nm in ('Chao1', 'Shannon', 'Simpson'):
        v = A[nm].to_numpy(float)
        pv = mannwhitneyu(v[y == 1], v[y == 0], method='asymptotic').pvalue if task == 'RCC' else strat_p(v, y, st)
        div_rows.append([task, nm, float(np.median(v[y == 0])), float(np.median(v[y == 1])), float(pv)])
        alpha_rows.extend([[task, nm, sid, int(lbl), float(val)] for sid, lbl, val in zip(m.index, y, v)])

    # Bray-Curtis PCoA & PERMANOVA (9,999 permutations; stratified by study for BLCA)
    mat = genus_full.loc[m.index].to_numpy(float)
    D = squareform(pdist(mat, 'braycurtis'))
    H = np.eye(len(D)) - np.ones_like(D) / len(D)
    B = -0.5 * H @ (D ** 2) @ H
    ev, V = np.linalg.eigh(B)
    order = ev.argsort()[::-1]
    ev, V = ev[order], V[:, order]
    pxy = V[:, :2] * np.sqrt(ev[:2])
    expl = ev[:2] / ev[ev > 0].sum()
    coord_rows.extend([[task, sid, int(lbl), float(r[0]), float(r[1]), float(expl[0]), float(expl[1])]
                       for sid, lbl, r in zip(m.index, y, pxy)])

    residual = np.eye(len(y))
    groups = [np.flatnonzero(st == h) for h in np.unique(st)]
    for ix in groups:
        residual[np.ix_(ix, ix)] -= 1.0 / len(ix)
    G = residual @ B @ residual
    total = float(np.trace(G))

    def pseudo_f(label: np.ndarray) -> float:
        v = residual @ label
        ss = float((v @ G @ v) / (v @ v))
        return ss / ((total - ss) / (len(y) - len(groups) - 1))

    obs = pseudo_f(y)
    rng = np.random.default_rng(42)
    exceed = 0
    for _ in range(9999):
        z = y.copy()
        for ix in groups:
            z[ix] = rng.permutation(y[ix])
        exceed += int(pseudo_f(z) >= obs - 1e-12)
    beta_rows.append([task, obs, (exceed + 1) / 10000.0])

    # Differential genus analysis (FDR-adjusted BH q < 0.05 and |log2FC| > 1)
    gx = genus.loc[m.index]
    gx = gx.loc[:, gx.ne(0).any()]
    pvals, effects = [], []
    for col in gx.columns:
        v = gx[col].to_numpy(float)
        pv = mannwhitneyu(v[y == 1], v[y == 0], method='asymptotic').pvalue if task == 'RCC' else strat_p(v, y, st)
        pvals.append(float(pv))
        effects.append(float(np.log2((v[y == 1].mean() + 1e-6) / (v[y == 0].mean() + 1e-6))))
    qvals = false_discovery_control(np.asarray(pvals))
    for col, eff, pv, qv in zip(gx.columns, effects, pvals, qvals):
        diff_rows.append([task, col, eff, pv, float(qv), bool(qv < 0.05 and abs(eff) > 1.0)])

pd.DataFrame(div_rows, columns=['cohort', 'index', 'control_median', 'case_median', 'p']).to_csv(OUT / 'alpha_stats.csv', index=False)
pd.DataFrame(beta_rows, columns=['cohort', 'pseudo_F', 'p']).to_csv(OUT / 'beta_stats.csv', index=False)
pd.DataFrame(alpha_rows, columns=['cohort', 'index', 'SampleID', 'case', 'value']).to_csv(OUT / 'alpha_values.csv', index=False)
pd.DataFrame(coord_rows, columns=['cohort', 'SampleID', 'case', 'PC1', 'PC2', 'axis1_fraction', 'axis2_fraction']).to_csv(OUT / 'ordination.csv', index=False)
pd.DataFrame(diff_rows, columns=['cohort', 'genus', 'log2FC', 'p', 'q_BH', 'significant']).to_csv(OUT / 'genus_differences.csv', index=False)

print('Diversity and differential genus tables written successfully.')
df_diff = pd.DataFrame(diff_rows, columns=['cohort', 'genus', 'log2FC', 'p', 'q_BH', 'significant'])
for t in ['RCC', 'BLCA']:
    sub = df_diff[(df_diff.cohort == t) & df_diff.significant]
    pos = (sub.log2FC > 1).sum()
    neg = (sub.log2FC < -1).sum()
    print(f'{t} significant genera: enriched={pos}, depleted={neg}')
