"""Step 4: build the order-level analysis file (work/orders.pkl) and a first DML estimate.
Is the lateness of rejected orders caused by the rejection, or by riders rejecting harder orders?
Double ML (partialling out, 5-fold cross-fitting, LightGBM) on order level, non-prebook accepted orders,
step-1 rule (order-to-arrival 1-180 min). Treatment: >=1 rejection. Controls: all info at the FIRST offer
(area, day, hour, distances incl. first rider's distance, promise, est. ready, dispatch lag, first rider load,
first rider's historical reject rate, area pressure proxy). Outcomes: late (0/1), delay minutes,
and assignment lag (order -> accepted). Usage: python3 04_build_orders.py <waybill_csv> <data_dir> <out_csv>
"""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import KFold
wb_csv, data, out = sys.argv[1:4]
wb = pd.read_csv(wb_csv); wb = wb[(wb.is_prebook == 0) & (wb.dispatch_time > 0)].copy()
def hav(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = [np.radians(np.asarray(x, float) / 1e6) for x in (lat1, lng1, lat2, lng2)]
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lng2-lng1)/2)**2
    return 6371 * 2 * np.arcsin(np.sqrt(a))
acc = wb[wb.is_courier_grabbed == 1]
ev = pd.concat([acc[['courier_id', 'grab_time', 'grab_lat', 'grab_lng']].set_axis(['courier_id', 'ev_t', 'lat', 'lng'], axis=1),
                acc[['courier_id', 'fetch_time', 'sender_lat', 'sender_lng']].set_axis(['courier_id', 'ev_t', 'lat', 'lng'], axis=1),
                acc[['courier_id', 'arrive_time', 'recipient_lat', 'recipient_lng']].set_axis(['courier_id', 'ev_t', 'lat', 'lng'], axis=1)])
ev = ev[(ev.ev_t > 0) & (ev.lat > 0)].sort_values('ev_t')
first = wb.sort_values('dispatch_time').drop_duplicates('order_id')
first = pd.merge_asof(first, ev, left_on='dispatch_time', right_on='ev_t', by='courier_id', direction='backward', allow_exact_matches=False)
first.loc[first.dispatch_time - first.ev_t > 3600, ['lat', 'lng']] = np.nan
st = acc.groupby('courier_id').grab_time.apply(np.sort).to_dict(); en = acc.groupby('courier_id').arrive_time.apply(np.sort).to_dict()
first['load1'] = [np.searchsorted(st.get(c, []), t, 'right') - np.searchsorted(en.get(c, []), t, 'right') for c, t in zip(first.courier_id, first.dispatch_time)]
rr = pd.read_csv(f'{data}/rider_rej_rate_all.csv', index_col=0).rider_rej_rate
first['rate1'] = first.courier_id.map(rr)
first['dcr1'] = hav(first.lat, first.lng, first.sender_lat, first.sender_lng)
o = acc.drop_duplicates('order_id').set_index('order_id')
f = first.drop(columns=['arrive_time', 'grab_time', 'fetch_time', 'grab_lat', 'grab_lng']).set_index('order_id').join(o[['arrive_time', 'grab_time', 'fetch_time', 'grab_lat', 'grab_lng']].rename(columns={'grab_lat': 'glat', 'grab_lng': 'glng'}), how='inner')
f['nrej'] = wb.groupby('order_id').is_courier_grabbed.apply(lambda s: (s == 0).sum()).reindex(f.index)
f = f[((f.arrive_time - f.platform_order_time) / 60).between(1, 180)]
f['D'] = (f.nrej > 0).astype(float)
f['late'] = (f.arrive_time > f.estimate_arrived_time).astype(float)
f['delay'] = (f.arrive_time - f.estimate_arrived_time) / 60
f['assign_lag'] = (f.grab_time - f.platform_order_time) / 60
f['hour'] = pd.to_datetime(f.dispatch_time, unit='s', utc=True).dt.tz_convert('Asia/Shanghai').dt.hour
f['mod'] = f.hour * 60 + pd.to_datetime(f.dispatch_time, unit='s', utc=True).dt.tz_convert('Asia/Shanghai').dt.minute
f['drc'] = hav(f.sender_lat, f.sender_lng, f.recipient_lat, f.recipient_lng)
f['prom'] = (f.estimate_arrived_time - f.platform_order_time) / 60
f['lag1'] = (f.dispatch_time - f.platform_order_time) / 60
rdy = np.where(f.estimate_meal_prepare_time > 0, f.estimate_meal_prepare_time, f.platform_order_time + 600)
f['ready1'] = (rdy - f.dispatch_time) / 60
f = f.sort_values('platform_order_time')
f['area_orders_30m'] = 0.0
for a, g in f.groupby('da_id'):
    t = g.platform_order_time.values; f.loc[g.index, 'area_orders_30m'] = np.arange(len(t)) - np.searchsorted(t, t - 1800)
f['courier_final'] = o.courier_id.reindex(f.index)
f.to_pickle(f'{data}/orders.pkl')
X = f[['da_id', 'dt', 'hour', 'mod', 'is_weekend', 'drc', 'dcr1', 'prom', 'lag1', 'ready1', 'load1', 'rate1', 'area_orders_30m', 'poi_id']].astype(float)
P = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
def crossfit(y, clf=False):
    r = np.zeros(len(y))
    for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
        m = (lgb.LGBMClassifier if clf else lgb.LGBMRegressor)(**P).fit(X.iloc[tr], y.iloc[tr])
        r[te] = m.predict_proba(X.iloc[te])[:, 1] if clf else m.predict(X.iloc[te])
    return r
dhat = crossfit(f.D, clf=True); rd = f.D.values - dhat
rows = []
for yname in ['late', 'delay', 'assign_lag']:
    ry = f[yname].values - crossfit(f[yname], clf=(yname == 'late'))
    th = (rd * ry).sum() / (rd ** 2).sum(); psi = (ry - th * rd) * rd; se = np.sqrt((psi ** 2).mean() / (rd ** 2).mean() ** 2 / len(rd))
    raw = f.loc[f.D == 1, yname].mean() - f.loc[f.D == 0, yname].mean()
    rows.append(dict(outcome=yname, raw_diff=round(raw, 4), dml_effect=round(th, 4), se=round(se, 4), ci_low=round(th - 1.96 * se, 4), ci_high=round(th + 1.96 * se, 4)))
res = pd.DataFrame(rows); res['n'] = len(f); res['treated_share'] = round(f.D.mean(), 4)
res.to_csv(out, index=False); print(res.to_string())
