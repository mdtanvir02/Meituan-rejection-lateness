"""Step 1: clean Meituan TSL waybills, build delay label and dispatch-time features.
Usage: python3 01_clean.py <all_waybill_info_meituan_0322.csv> <out_dir>
"""
import sys, numpy as np, pandas as pd

src, out = sys.argv[1], sys.argv[2]
d = pd.read_csv(src).drop(columns=['Unnamed: 0'])
log = [('raw waybills', len(d))]

# --- area-level load is computed on ALL placed orders (incl. later-rejected waybills, deduped by order)
orders = d.drop_duplicates('order_id')[['order_id', 'da_id', 'platform_order_time']]

# --- cleaning rules
def keep(mask, why):
    global d
    d = d[mask].copy(); log.append((why, len(d)))
keep(d.is_courier_grabbed == 1, 'accepted waybills only (rejected ones have no times)')
keep(d.is_prebook == 0, 'drop pre-booked orders (different promise logic)')
keep((d.arrive_time > 0) & (d.fetch_time > 0) & (d.grab_time > 0), 'complete timestamps')
keep((d.platform_order_time <= d.dispatch_time) & (d.dispatch_time <= d.grab_time) &
     (d.grab_time <= d.fetch_time) & (d.fetch_time <= d.arrive_time), 'time order consistent')
dur = (d.arrive_time - d.platform_order_time) / 60
keep((dur >= 1) & (dur <= 180), 'order-to-arrival 1-180 min')

# --- geometry (coords = degrees x 1e6, shifted not scaled per data report)
def hav(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = [np.radians(x / 1e6) for x in (lat1, lng1, lat2, lng2)]
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lng2-lng1)/2)**2
    return 6371 * 2 * np.arcsin(np.sqrt(a))
d['dist_rest_cust_km'] = hav(d.sender_lat, d.sender_lng, d.recipient_lat, d.recipient_lng)
d['dist_courier_rest_km'] = hav(d.grab_lat, d.grab_lng, d.sender_lat, d.sender_lng)
keep(d.dist_rest_cust_km <= 15, 'restaurant-customer distance <= 15 km')

# --- label (target)
d['delay_min'] = (d.arrive_time - d.estimate_arrived_time) / 60
d['late'] = (d.delay_min > 0).astype(int)

# --- features known at dispatch time t = dispatch_time
t = d.dispatch_time
ts = pd.to_datetime(t, unit='s', utc=True).dt.tz_convert('Asia/Shanghai')
d['hour'] = ts.dt.hour
d['min_of_day'] = ts.dt.hour * 60 + ts.dt.minute
d['dow'] = pd.to_datetime(d.dt.astype(str)).dt.dayofweek
d['promised_min'] = (d.estimate_arrived_time - d.platform_order_time) / 60
d['dispatch_lag_min'] = (t - d.platform_order_time) / 60
ready = d.estimate_meal_prepare_time.where(d.estimate_meal_prepare_time > 0)
d['est_ready_after_dispatch_min'] = (ready - t) / 60

# courier load: orders the courier holds at t (grabbed before t, not yet delivered)
g = d.sort_values('grab_time'); load = np.zeros(len(d), dtype=np.int32)
pos = pd.Series(np.arange(len(d)), index=d.index)
for cid, grp in d.groupby('courier_id'):
    gr = np.sort(grp.grab_time.values); ar = np.sort(grp.arrive_time.values)
    tt = grp.dispatch_time.values
    load[pos[grp.index].values] = np.searchsorted(gr, tt, 'left') - np.searchsorted(ar, tt, 'right')
d['courier_load'] = np.clip(load, 0, None)

# area demand and supply in the 30 min before t
def window_count(times_by_area, area, tt, w=1800):
    res = np.zeros(len(tt), dtype=np.int32)
    for a in np.unique(area):
        ref = times_by_area.get(a, np.array([])); m = area == a
        res[m] = np.searchsorted(ref, tt[m], 'right') - np.searchsorted(ref, tt[m] - w, 'left')
    return res
ord_by_area = {a: np.sort(x.values) for a, x in orders.groupby('da_id').platform_order_time}
grab_by_area = {a: np.sort(x.values) for a, x in d.groupby('da_id').grab_time}
area, tt = d.da_id.values, t.values
d['area_orders_30m'] = window_count(ord_by_area, area, tt)
d['area_grabs_30m'] = window_count(grab_by_area, area, tt)
d['area_pressure'] = d.area_orders_30m / d.area_grabs_30m.clip(lower=1)

cols = ['order_id', 'waybill_id', 'courier_id', 'poi_id', 'da_id', 'dt', 'dow', 'is_weekend', 'hour',
        'min_of_day', 'dist_rest_cust_km', 'dist_courier_rest_km', 'promised_min', 'dispatch_lag_min',
        'est_ready_after_dispatch_min', 'courier_load', 'area_orders_30m', 'area_grabs_30m',
        'area_pressure', 'platform_order_time', 'dispatch_time', 'estimate_arrived_time', 'arrive_time',
        'delay_min', 'late']
d = d[cols]
train, test = d[d.dt <= 20221022], d[d.dt >= 20221023]
train.to_csv(f'{out}/train_days1-6.csv.gz', index=False)
test.to_csv(f'{out}/test_days7-8.csv.gz', index=False)
log += [('train rows (17-22 Oct)', len(train)), ('test rows (23-24 Oct)', len(test))]
pd.DataFrame(log, columns=['step', 'rows']).to_csv(f'{out}/cleaning_log.csv', index=False)
print(pd.DataFrame(log, columns=['step', 'rows']).to_string(index=False))
print('late share train/test', round(train.late.mean(), 3), round(test.late.mean(), 3))
print(d.describe().T[['mean', '50%', 'min', 'max']].round(2).to_string())
