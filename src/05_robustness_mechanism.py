"""Step 5: main effect, robustness and mechanism of the rejection effect (reads <data_dir>/orders.pkl from step 4).
A. DML with extra controls for hidden restaurant/time shocks: restaurant late and reject rates on OTHER days,
   and late rate of other non-rejected orders from the same restaurant within +-30 min (leave-one-out).
B. Linear model with restaurant x day fixed effects; sensitivity (Cinelli & Hazlett 2020 robustness value) and
   partial R2 of the strongest observed controls as benchmarks.
C. Mechanism: DML effect on each part of the delay (order->accept, accept->pickup, pickup->arrival) and on the
   final rider's distance to the restaurant and load when accepting.
Rider rejection-rate control: from the rider's offers on other days only.
Usage: python3 05_robustness_mechanism.py <waybill_csv> <data_dir> <out_csv>
"""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import KFold
wb_csv, data, out = sys.argv[1:4]
f = pd.read_pickle(f'{data}/orders.pkl')
def hav(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = [np.radians(np.asarray(x, float) / 1e6) for x in (lat1, lng1, lat2, lng2)]
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lng2-lng1)/2)**2
    return 6371 * 2 * np.arcsin(np.sqrt(a))
wb = pd.read_csv(wb_csv); acc = wb[wb.is_courier_grabbed == 1]
# first rider's rejection rate from that rider's offers on OTHER days only
off = wb[(wb.is_prebook == 0) & (wb.dispatch_time > 0)]
gr = off.assign(rej=1 - off.is_courier_grabbed).groupby(['courier_id', 'dt']).rej.agg(['sum', 'count'])
gt = gr.groupby('courier_id').sum(); p0 = 1 - off.is_courier_grabbed.mean()
own = gr.reindex(pd.MultiIndex.from_arrays([f.courier_id, f.dt])).fillna(0).values; allr = gt.reindex(f.courier_id).fillna(0).values
f['rate1'] = ((allr[:, 0] - own[:, 0]) + 20 * p0) / ((allr[:, 1] - own[:, 1]) + 20)
st = acc.groupby('courier_id').grab_time.apply(np.sort).to_dict(); en = acc.groupby('courier_id').arrive_time.apply(np.sort).to_dict()
f['final_load'] = [np.searchsorted(st.get(c, []), t, 'left') - np.searchsorted(en.get(c, []), t, 'right') for c, t in zip(f.courier_final, f.grab_time)]
f['final_dist_km'] = hav(f.glat, f.glng, f.sender_lat, f.sender_lng)
f.loc[f.glat <= 0, 'final_dist_km'] = np.nan
f['seg_assign'] = (f.grab_time - f.platform_order_time) / 60
f['seg_pickup'] = (f.fetch_time - f.grab_time) / 60
f['seg_ride'] = (f.arrive_time - f.fetch_time) / 60
# restaurant history on other days (leave-one-day-out)
g = f.groupby(['poi_id', 'dt']).agg(n=('late', 'size'), sl=('late', 'sum'), sd=('D', 'sum'))
tot = g.groupby('poi_id').sum()
oth = (tot.reindex(g.index.get_level_values(0)).values - g.values)
g['poi_late_other_days'] = (oth[:, 1] + 0.15 * 20) / (oth[:, 0] + 20); g['poi_rej_other_days'] = (oth[:, 2] + 0.10 * 20) / (oth[:, 0] + 20)
f = f.join(g[['poi_late_other_days', 'poi_rej_other_days']], on=['poi_id', 'dt'])
# same restaurant, +-30 min, other non-rejected orders (leave-one-out)
f = f.sort_values('platform_order_time'); f['nb_late'] = np.nan; f['nb_n'] = 0.0
for p, q in f.groupby('poi_id'):
    t = q.platform_order_time.values; w = (1 - q.D.values); y = q.late.values * w
    cw, cy = np.r_[0, np.cumsum(w)], np.r_[0, np.cumsum(y)]
    lo, hi = np.searchsorted(t, t - 1800, 'left'), np.searchsorted(t, t + 1800, 'right')
    n = cw[hi] - cw[lo] - w; s = cy[hi] - cy[lo] - y
    f.loc[q.index, 'nb_n'] = n; f.loc[q.index, 'nb_late'] = np.where(n > 0, s / np.maximum(n, 1), np.nan)
base = ['da_id', 'dt', 'hour', 'mod', 'is_weekend', 'drc', 'dcr1', 'prom', 'lag1', 'ready1', 'load1', 'rate1', 'area_orders_30m', 'poi_id']
extra = ['poi_late_other_days', 'poi_rej_other_days', 'nb_late', 'nb_n']
P = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
def dml(cols, yname, sub=None):
    d = f if sub is None else f[sub]; d = d[d[yname].notna()]
    X = d[cols].astype(float); y = d[yname]; D = d.D
    ry, rd = np.zeros(len(d)), np.zeros(len(d))
    for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
        mc = lgb.LGBMClassifier(**P).fit(X.iloc[tr], D.iloc[tr]); rd[te] = D.values[te] - mc.predict_proba(X.iloc[te])[:, 1]
        clf = set(np.unique(y)) <= {0.0, 1.0}
        my = (lgb.LGBMClassifier if clf else lgb.LGBMRegressor)(**P).fit(X.iloc[tr], y.iloc[tr])
        ry[te] = y.values[te] - (my.predict_proba(X.iloc[te])[:, 1] if clf else my.predict(X.iloc[te]))
    th = (rd * ry).sum() / (rd ** 2).sum(); psi = (ry - th * rd) * rd
    se = np.sqrt((psi ** 2).mean() / (rd ** 2).mean() ** 2 / len(rd))
    return th, se, len(d)
rows = []
def add(test, outcome, th, se, n, note=''):
    rows.append(dict(test=test, outcome=outcome, effect=round(th, 6), se=round(se, 6), ci_low=round(th - 1.96 * se, 6), ci_high=round(th + 1.96 * se, 6), n=n, note=note))
for y in ['late', 'delay']:
    add('A0 DML base controls', y, *dml(base, y))
    add('A1 DML + restaurant history + same-restaurant +-30min late rate', y, *dml(base + extra, y))
    add('A2 as A1, first offer to nearest-known rider only (dcr1<=1km)', y, *dml(base + extra, y, sub=f.dcr1 <= 1.0))
# B. linear FE (restaurant x day), demeaned OLS + robustness value
B = f.copy(); B['dcr1_na'] = B.dcr1.isna().astype(float); B['dcr1'] = B.dcr1.fillna(B.dcr1.median())
B['nb_na'] = B.nb_late.isna().astype(float); B['nb_late'] = B.nb_late.fillna(B.late.mean())
H = pd.get_dummies(B.hour, prefix='h', drop_first=True).astype(float)
Z = pd.concat([B[['D', 'drc', 'dcr1', 'dcr1_na', 'prom', 'lag1', 'ready1', 'load1', 'rate1', 'area_orders_30m', 'nb_late', 'nb_na', 'nb_n']], H], axis=1)
grp = B.poi_id.astype(str) + '_' + B.dt.astype(str)
Zd = Z - Z.groupby(grp.values).transform('mean'); yd = B.late - B.late.groupby(grp.values).transform('mean')
keep = Zd.columns[Zd.std() > 1e-9]; Zm = Zd[keep].values
beta, *_ = np.linalg.lstsq(Zm, yd.values, rcond=None); e = yd.values - Zm @ beta
dof = len(yd) - Zm.shape[1] - grp.nunique()
XtXi = np.linalg.inv(Zm.T @ Zm); meat = (Zm * e[:, None]); 
# cluster-robust by restaurant
cl = B.poi_id.values; S = pd.DataFrame(meat).groupby(cl).sum().values; V = XtXi @ (S.T @ S) @ XtXi
se_cl = np.sqrt(np.diag(V)); se_ols = np.sqrt(np.diag(XtXi) * (e @ e) / dof)
k = list(keep).index('D'); t = beta[k] / se_ols[k]; fq = t / np.sqrt(dof)
RV = 0.5 * (np.sqrt(fq ** 4 + 4 * fq ** 2) - fq ** 2)
add('B linear, restaurant x day FE, cluster by restaurant', 'late', beta[k], se_cl[k], len(yd), f'robustness value RV={RV:.3f}; partial R2(D,Y)={t**2/(t**2+dof):.4f}')
tt = beta / se_ols; pr2 = tt ** 2 / (tt ** 2 + dof)
bench = sorted([(pr2[i], c) for i, c in enumerate(keep) if c != 'D'], reverse=True)[:3]
for v, c in bench: rows.append(dict(test='B benchmark: partial R2 of observed control with late', outcome=c, effect=round(v, 4)))
# C. mechanism
for y in ['seg_assign', 'seg_pickup', 'seg_ride', 'final_dist_km', 'final_load']:
    add('C mechanism (DML, A1 controls)', y, *dml(base + extra, y))
res = pd.DataFrame(rows); res.to_csv(out, index=False); print(res.to_string())
