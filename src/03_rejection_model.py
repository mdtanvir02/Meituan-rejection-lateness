"""Step 3: rider rejection models (offer level), features known when the offer is made.
Each waybill row = one offer of an order to a rider; is_courier_grabbed=0 means the rider rejected.
Rider position at offer time is approximated by the rider's latest known event before the offer
(grab location, restaurant at fetch, customer at arrival; only events within the last 60 min).
Rider history: smoothed rejection rate of the rider on 17-22 Oct only (so no test-day leakage).
Outputs (data_dir): rej_pred.txt  = predictor, fit 17-22 Oct  (used by the dispatch policy)
                    rej_true.txt  = 'world' model, fit all 8 days (used to draw rejections in the simulator)
                    rider_rej_rate.csv (17-22 Oct), rider_rej_rate_all.csv (8 days, world), rej_extra_min.txt (delay added by one rejection, within-cell estimate)
Usage: python3 03_rejection_model.py <waybill_csv> <data_dir> <out_txt>
"""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
wb_csv, data, out_txt = sys.argv[1:4]
wb = pd.read_csv(wb_csv); wb = wb[wb.is_prebook == 0].copy()

def hav(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = [np.radians(np.asarray(x, float) / 1e6) for x in (lat1, lng1, lat2, lng2)]
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lng2-lng1)/2)**2
    return 6371 * 2 * np.arcsin(np.sqrt(a))

acc = wb[wb.is_courier_grabbed == 1]
ev = pd.concat([acc[['courier_id', 'grab_time', 'grab_lat', 'grab_lng']].set_axis(['c', 't', 'lat', 'lng'], axis=1),
                acc[['courier_id', 'fetch_time', 'sender_lat', 'sender_lng']].set_axis(['c', 't', 'lat', 'lng'], axis=1),
                acc[['courier_id', 'arrive_time', 'recipient_lat', 'recipient_lng']].set_axis(['c', 't', 'lat', 'lng'], axis=1)])
ev = ev[(ev.t > 0) & (ev.lat > 0)].sort_values('t')
off = wb[['dt', 'order_id', 'courier_id', 'da_id', 'is_courier_grabbed', 'dispatch_time', 'platform_order_time',
          'estimate_arrived_time', 'estimate_meal_prepare_time', 'sender_lat', 'sender_lng', 'recipient_lat', 'recipient_lng']].copy()
off = off[off.dispatch_time > 0].sort_values('dispatch_time')
m = pd.merge_asof(off, ev.rename(columns={'c': 'courier_id', 't': 'ev_t'}), left_on='dispatch_time', right_on='ev_t',
                  by='courier_id', direction='backward', allow_exact_matches=False)
m.loc[m.dispatch_time - m.ev_t > 3600, ['lat', 'lng']] = np.nan
m['dist_courier_rest_km'] = hav(m.lat, m.lng, m.sender_lat, m.sender_lng)
m['dist_rest_cust_km'] = hav(m.sender_lat, m.sender_lng, m.recipient_lat, m.recipient_lng)
m['promised_min'] = (m.estimate_arrived_time - m.platform_order_time) / 60
m['dispatch_lag_min'] = (m.dispatch_time - m.platform_order_time) / 60
rdy = np.where(m.estimate_meal_prepare_time > 0, m.estimate_meal_prepare_time, m.platform_order_time + 600)
m['est_ready_after_dispatch_min'] = (rdy - m.dispatch_time) / 60
m['hour'] = pd.to_datetime(m.dispatch_time, unit='s', utc=True).dt.tz_convert('Asia/Shanghai').dt.hour
# rider load at offer time: accepted orders grabbed before and not yet delivered
a = acc[['courier_id', 'grab_time', 'arrive_time']]
st = a.groupby('courier_id').grab_time.apply(np.sort).to_dict(); en = a.groupby('courier_id').arrive_time.apply(np.sort).to_dict()
m['courier_load'] = [np.searchsorted(st.get(c, []), t, 'right') - np.searchsorted(en.get(c, []), t, 'right')
                     for c, t in zip(m.courier_id, m.dispatch_time)]
m['rej'] = 1 - m.is_courier_grabbed
def rate(df, k=20):
    g = df.groupby('courier_id').rej.agg(['sum', 'count']); p0 = df.rej.mean()
    return ((g['sum'] + k * p0) / (g['count'] + k)).rename('rider_rej_rate'), p0
r_tr, p0_tr = rate(m[m.dt <= 20221022]); r_all, p0_all = rate(m)
r_tr.to_csv(f'{data}/rider_rej_rate.csv'); r_all.to_csv(f'{data}/rider_rej_rate_all.csv')
F = ['da_id', 'hour', 'dist_courier_rest_km', 'dist_rest_cust_km', 'promised_min', 'dispatch_lag_min',
     'est_ready_after_dispatch_min', 'courier_load', 'rider_rej_rate']
P = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=200, subsample=0.8, subsample_freq=1,
         colsample_bytree=0.8, verbose=-1)
tr = m[m.dt <= 20221022].join(r_tr, on='courier_id'); te = m[m.dt > 20221022].join(r_tr, on='courier_id')
te['rider_rej_rate'] = te.rider_rej_rate.fillna(p0_tr)
pred = lgb.LGBMClassifier(**P).fit(tr[F], tr.rej)
allm = m.join(r_all, on='courier_id')
true = lgb.LGBMClassifier(**P).fit(allm[F], allm.rej)
pred.booster_.save_model(f'{data}/rej_pred.txt'); true.booster_.save_model(f'{data}/rej_true.txt')
auc = roc_auc_score(te.rej, pred.predict_proba(te[F])[:, 1])
# delay added by >=1 rejection: within area x day x hour x distance-bin x promise-bin cells (minutes)
o = acc.drop_duplicates('order_id').copy()
o['nrej'] = o.order_id.map(m.groupby('order_id').rej.sum()).fillna(0); o['rj'] = (o.nrej > 0).astype(float)
o['delay'] = (o.arrive_time - o.estimate_arrived_time) / 60
o = o[((o.arrive_time - o.platform_order_time) / 60).between(1, 180)].copy()  # same rule as step 1
o['h'] = pd.to_datetime(o.platform_order_time, unit='s', utc=True).dt.tz_convert('Asia/Shanghai').dt.hour
o['d'] = hav(o.sender_lat, o.sender_lng, o.recipient_lat, o.recipient_lng)
o['cell'] = (o.da_id.astype(str) + o.dt.astype(str) + o.h.astype(str) + pd.cut(o.d, [0, 1, 2, 3, 4, 6, 100]).astype(str)
             + pd.cut((o.estimate_arrived_time - o.platform_order_time) / 60, [0, 30, 40, 50, 60, 1e9]).astype(str))
o = o.groupby('cell').filter(lambda x: x.rj.nunique() == 2)
dm = lambda c: o[c] - o.groupby('cell')[c].transform('mean')
extra = float((dm('delay') * dm('rj')).sum() / (dm('rj') ** 2).sum())
open(f'{data}/rej_extra_min.txt', 'w').write(f'{extra:.3f}')
msg = (f'offers {len(m)}, reject rate {m.rej.mean():.3f}, rider position known {m.lat.notna().mean():.3f}\n'
       f'predictor AUC on 23-24 Oct offers: {auc:.3f}\nextra delay per rejected order (within-cell): {extra:.2f} min\n')
open(out_txt, 'w').write(msg); print(msg)
