"""Step 6: main effect with leave-out rider rate, effect by time left to the promise, and dose (reads <data_dir>/orders.pkl).
1. Leakage fix: the first rider's rejection rate is recomputed from that rider's offers on OTHER days only
   (the old control used all 8 days, including the order itself). Main DML (A0, A1 controls of step 7) re-run.
2. Heterogeneity by slack at the first offer: minutes from first offer to promised arrival, quintiles.
3. Dose-response: exactly 1, exactly 2, 3+ rejections vs none.
Usage: python3 06_dose_slack.py <waybill_csv> <data_dir> <out_csv>
"""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import KFold
wb_csv, data, out = sys.argv[1:4]
f = pd.read_pickle(f'{data}/orders.pkl')
wb = pd.read_csv(wb_csv); off = wb[(wb.is_prebook == 0) & (wb.dispatch_time > 0)]
g = off.assign(rej=1 - off.is_courier_grabbed).groupby(['courier_id', 'dt']).rej.agg(['sum', 'count'])
tot = g.groupby('courier_id').sum(); p0 = off.is_courier_grabbed.rsub(1).mean(); K = 20
idx = pd.MultiIndex.from_arrays([f.courier_id, f.dt])
own = g.reindex(idx).fillna(0).values; allr = tot.reindex(f.courier_id).fillna(0).values
f['rate1'] = ((allr[:, 0] - own[:, 0]) + K * p0) / ((allr[:, 1] - own[:, 1]) + K)
# step-7 extra controls (restaurant history on other days; same restaurant +-30 min, leave-one-out)
h = f.groupby(['poi_id', 'dt']).agg(n=('late', 'size'), sl=('late', 'sum'), sd=('D', 'sum'))
ht = h.groupby('poi_id').sum(); oth = ht.reindex(h.index.get_level_values(0)).values - h.values
h['poi_late_other_days'] = (oth[:, 1] + 0.15 * 20) / (oth[:, 0] + 20); h['poi_rej_other_days'] = (oth[:, 2] + 0.10 * 20) / (oth[:, 0] + 20)
f = f.join(h[['poi_late_other_days', 'poi_rej_other_days']], on=['poi_id', 'dt'])
f = f.sort_values('platform_order_time'); f['nb_late'] = np.nan; f['nb_n'] = 0.0
for p, q in f.groupby('poi_id'):
    t = q.platform_order_time.values; w = 1 - q.D.values; y = q.late.values * w
    cw, cy = np.r_[0, np.cumsum(w)], np.r_[0, np.cumsum(y)]
    lo, hi = np.searchsorted(t, t - 1800, 'left'), np.searchsorted(t, t + 1800, 'right')
    n = cw[hi] - cw[lo] - w; s = cy[hi] - cy[lo] - y
    f.loc[q.index, 'nb_n'] = n; f.loc[q.index, 'nb_late'] = np.where(n > 0, s / np.maximum(n, 1), np.nan)
f['slack1'] = (f.estimate_arrived_time - f.dispatch_time) / 60
base = ['da_id', 'dt', 'hour', 'mod', 'is_weekend', 'drc', 'dcr1', 'prom', 'lag1', 'ready1', 'load1', 'rate1', 'area_orders_30m', 'poi_id']
ext = base + ['poi_late_other_days', 'poi_rej_other_days', 'nb_late', 'nb_n']
P = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
def dml(d, cols, yname, D):
    X = d[cols].astype(float); y = d[yname]; T = D.astype(float)
    ry, rd = np.zeros(len(d)), np.zeros(len(d)); clf = set(np.unique(y)) <= {0.0, 1.0}
    for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
        rd[te] = T.values[te] - lgb.LGBMClassifier(**P).fit(X.iloc[tr], T.iloc[tr]).predict_proba(X.iloc[te])[:, 1]
        my = (lgb.LGBMClassifier if clf else lgb.LGBMRegressor)(**P).fit(X.iloc[tr], y.iloc[tr])
        ry[te] = y.values[te] - (my.predict_proba(X.iloc[te])[:, 1] if clf else my.predict(X.iloc[te]))
    th = (rd * ry).sum() / (rd ** 2).sum(); psi = (ry - th * rd) * rd
    return th, np.sqrt((psi ** 2).mean() / (rd ** 2).mean() ** 2 / len(rd)), len(d)
rows = []
def add(test, y, th, se, n, **kw):
    rows.append(dict(test=test, outcome=y, effect=round(th, 6), se=round(se, 6), ci_low=round(th - 1.96 * se, 6), ci_high=round(th + 1.96 * se, 6), n=n, **kw)); print(rows[-1], flush=True)
for y in ['late', 'delay']:
    add('1 A0 base controls, rider rate from other days', y, *dml(f, base, y, f.D))
    add('1 A1 + restaurant controls, rider rate from other days', y, *dml(f, ext, y, f.D))
q = pd.qcut(f.slack1, 5)
for i, b in enumerate(q.cat.categories):
    d = f[q == b]
    add(f'2 slack quintile {i+1} ({b.left:.1f} to {b.right:.1f} min)', 'late', *dml(d, ext, 'late', d.D),
        base_late_never_rejected=round(d.loc[d.D == 0, 'late'].mean(), 4), treated_share=round(d.D.mean(), 4))
for k, lab in [(1, '1'), (2, '2'), (3, '3+')]:
    d = f[(f.nrej == 0) | ((f.nrej == k) if k < 3 else (f.nrej >= 3))]
    add(f'3 dose: {lab} rejection(s) vs none', 'late', *dml(d, ext, 'late', (d.nrej > 0)))
pd.DataFrame(rows).to_csv(out, index=False)
