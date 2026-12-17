"""Step 7: one full-day dispatch simulation run on real test-day orders (23-24 Oct 2022) and rider staffing.
Orders: real orders of delivery areas 5, 7, 9 (times, locations, promise, estimated ready time).
Riders: real riders who served those areas that day, on their real shifts (first wave start to last wave end),
        staffing level s keeps a random share s of them (same subset for every policy).
Travel (calibrated on single-order waves, step 4 notes): minutes = 3.86 + 4.50*km + empirical residual;
        pickup leg uses 2.0 + 4.50*km + residual. Common random numbers across policies.
Food is ready at estimated ready time + delay drawn from real data (fetch - estimate when the rider was
        surely waiting; <data_dir>/ready_delay_min.npy from step 2).
Batching: a rider holds up to MAX_LOAD orders (default 3); a new order's pickup and drop-off are inserted
        into the rider's remaining stops at the positions that minimise the sum of delivery times.
Dispatch every 2 min; each rider gets at most 1 new order per round. Seeds vary noise and rider subset.
CO2: travel km x EF_G_PER_KM (see step 4b notes for the source).
Step 5 (REJ=1): every offer is rejected with probability from the 'world' rejection model (fit on all 8 days,
        03_rejection_model.py); a rejected order returns to the queue and is never re-offered to that rider.
        Uniform draws per (order, attempt) are common across policies. PO_REJ / PO_REJ5 = Lai objective +
        predicted rejection probability (predictor fit 17-22 Oct) x extra delay (1.76 min from data / 5 min).
PO_FAST (step 8): Lai objective, but an order rejected in a dispatch round is re-offered at once in the same
        round (up to 3 extra passes, only rejected orders, only riders not yet used this round).
Usage: python3 07_simulate.py <raw_dir> <waybill_csv> <data_dir> <out_csv> <day> <staffing> <policy> [max_load] [seed] [rej]
"""
import sys, ast, numpy as np, pandas as pd, lightgbm as lgb
from scipy.optimize import linear_sum_assignment

raw, wb_csv, data, out_csv, DAY, STAFF, POLICY = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), float(sys.argv[6]), sys.argv[7]
AREAS, DT, KNN, LAMBDA, FORCE_MIN = [5, 7, 9], 120, 30, 0.2, 10
MAX_LOAD = int(sys.argv[8]) if len(sys.argv) > 8 else 3
SEED = int(sys.argv[9]) if len(sys.argv) > 9 else 0
REJ = int(sys.argv[10]) if len(sys.argv) > 10 else 0   # 1 = riders may reject offers (step 5, world model rej_true)
EF_G_PER_KM = 6.91  # g CO2 per km, e-bike electricity use, China (Zhou et al. 2023, Sustainable Cities and Society 89:104312, doi 10.1016/j.scs.2022.104312)
rng = np.random.default_rng(DAY * 100 + SEED)

# ---- prediction models (as step 2/3)
tr = pd.read_csv(f'{data}/train_days1-6.csv.gz'); fit, cal = tr[tr.dt <= 20221021], tr[tr.dt == 20221022]
F = ['da_id', 'dow', 'is_weekend', 'hour', 'min_of_day', 'dist_rest_cust_km', 'dist_courier_rest_km',
     'promised_min', 'dispatch_lag_min', 'est_ready_after_dispatch_min', 'courier_load',
     'area_orders_30m', 'area_grabs_30m', 'area_pressure']
CAT = pd.CategoricalDtype(sorted(tr.da_id.unique()))
X = lambda df: df[F].astype({'da_id': CAT})
P = dict(n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=100, subsample=0.8,
         subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=1)
def qmodel(a):
    m = lgb.LGBMRegressor(objective='quantile', alpha=a, **P).fit(X(fit), fit.delay_min)
    if a == 0.5: return m, 0.0
    sc = cal.delay_min.values - m.predict(X(cal)); n = len(sc)
    return m, np.quantile(sc, np.ceil((n + 1) * a) / n)
M = {a: qmodel(a) for a in (0.5, 0.8, 0.9)}

# ---- real data for the day
wb = pd.read_csv(wb_csv)
allo = wb.sort_values('is_courier_grabbed', ascending=False).drop_duplicates('order_id')
ord_by_area = {a: np.sort(x.values) for a, x in allo.groupby('da_id').platform_order_time}
grab_by_area = {a: np.sort(x.values) for a, x in wb[wb.is_courier_grabbed == 1].groupby('da_id').grab_time}
day = wb[(wb.dt == DAY) & (wb.is_courier_grabbed == 1) & (wb.is_prebook == 0) & wb.da_id.isin(AREAS)].copy()
day = day.sort_values('platform_order_time').reset_index(drop=True)
day['ready'] = np.where(day.estimate_meal_prepare_time > 0, day.estimate_meal_prepare_time, day.platform_order_time + 600)
waves = pd.read_csv(f'{raw}/courier_wave_info_meituan.csv'); waves = waves[waves.dt == DAY]
shifts = waves.groupby('courier_id').agg(start=('wave_start_time', 'min'), end=('wave_end_time', 'max'))
riders = shifts.loc[shifts.index.intersection(day.courier_id.unique())].copy()
riders = riders.sample(frac=1, random_state=SEED).iloc[:int(round(STAFF * len(riders)))].reset_index()
first = day.drop_duplicates('courier_id').set_index('courier_id')
riders['lat'] = first.loc[riders.courier_id, 'sender_lat'].values.astype(float)
riders['lng'] = first.loc[riders.courier_id, 'sender_lng'].values.astype(float)
riders['end'] = riders.end + 1800
R = len(riders)
# route state per rider: position/time of last completed stop + remaining stops [(kind, g)]
pos_lat = riders.lat.values.copy(); pos_lng = riders.lng.values.copy(); pos_t = riders.start.values.astype(float)
stops = [[] for _ in range(R)]

def hav(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = [np.radians(np.asarray(x, float) / 1e6) for x in (lat1, lng1, lat2, lng2)]
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lng2-lng1)/2)**2
    return 6371 * 2 * np.arcsin(np.sqrt(a))
day['d_rc'] = hav(day.sender_lat, day.sender_lng, day.recipient_lat, day.recipient_lng)
# common random numbers: residuals drawn once per order (calibrated spread of single-order delivery legs)
res_pool = np.array([-4.42, -2.5, -1.5, -0.85, 0.0, 1.0, 2.5, 5.24])
day['eps_d'] = rng.choice(res_pool, len(day)); day['eps_p'] = rng.choice(res_pool, len(day)) * 0.5
rd = np.load(f'{data}/ready_delay_min.npy'); day['ready'] = day.ready + rng.choice(rd, len(day)) * 60
if REJ or POLICY.startswith('PO_REJ'):
    BP, BT = lgb.Booster(model_file=f'{data}/rej_pred.txt'), lgb.Booster(model_file=f'{data}/rej_true.txt')
    rr_tr = pd.read_csv(f'{data}/rider_rej_rate.csv', index_col=0).rider_rej_rate
    rr_all = pd.read_csv(f'{data}/rider_rej_rate_all.csv', index_col=0).rider_rej_rate
    RR_TR = rr_tr.reindex(riders.courier_id).fillna(rr_tr.mean()).values
    RR_ALL = rr_all.reindex(riders.courier_id).fillna(rr_all.mean()).values
    EXTRA = float(open(f'{data}/rej_extra_min.txt').read()) if POLICY == 'PO_REJ' else 5.0
FR = ['da_id', 'hour', 'dist_courier_rest_km', 'dist_rest_cust_km', 'promised_min', 'dispatch_lag_min',
      'est_ready_after_dispatch_min', 'courier_load', 'rider_rej_rate']
U = np.random.default_rng(DAY * 1000 + SEED + 7).random((len(day), 60))   # common draws for rejections
attempt = np.zeros(len(day), int); refused = [set() for _ in range(len(day))]; n_offers = 0; n_rej = 0
leg = lambda base, km, eps: np.maximum(1.0, base + 4.50 * km + eps) * 60

LAT = {'p': day.sender_lat.values.astype(float), 'd': day.recipient_lat.values.astype(float)}
LNG = {'p': day.sender_lng.values.astype(float), 'd': day.recipient_lng.values.astype(float)}
READY, EPSP, EPSD = day.ready.values, day.eps_p.values, day.eps_d.values
def schedule(lat, lng, t_start, seq):
    """times of each stop and km driven for a stop sequence"""
    t, km, out = t_start, 0.0, []
    for kind, g in seq:
        d = hav(lat, lng, LAT[kind][g], LNG[kind][g]); km += d
        if kind == 'p': t = max(t + leg(2.0, d, EPSP[g]), READY[g])
        else: t = t + leg(3.86, d, EPSD[g])
        out.append(t); lat, lng = LAT[kind][g], LNG[kind][g]
    return out, km
def advance(r, t):
    """complete stops finished by time t"""
    global pos_lat, pos_lng, pos_t, route_km
    while stops[r]:
        times, _ = schedule(pos_lat[r], pos_lng[r], pos_t[r], stops[r][:1])
        if times[0] > t: break
        kind, g = stops[r].pop(0); route_km += hav(pos_lat[r], pos_lng[r], LAT[kind][g], LNG[kind][g])
        pos_lat[r], pos_lng[r], pos_t[r] = LAT[kind][g], LNG[kind][g], times[0]
        if kind == 'd': deliver[g] = times[0]
    if not stops[r]: pos_t[r] = max(pos_t[r], min(t, riders.end.iat[r]))
def best_insert(r, g):
    base = stops[r]; best = None; n = len(base)
    for i in range(n + 1):
        for j in range(i + 1, n + 2):
            seq = base[:i] + [('p', g)] + base[i:]; seq = seq[:j] + [('d', g)] + seq[j:]
            times, km = schedule(pos_lat[r], pos_lng[r], pos_t[r], seq)
            score = sum(tt for (k, _), tt in zip(seq, times) if k == 'd')
            if best is None or score < best[0]: best = (score, seq, km)
    return best
route_km = 0.0
t0 = int(day.platform_order_time.min() // DT * DT); assigned = np.full(len(day), -1); deliver = np.full(len(day), np.nan)
nxt = 0; pending = []
t = t0
while (assigned < 0).any() or any(stops):
    while nxt < len(day) and day.platform_order_time.iat[nxt] <= t: pending.append(nxt); nxt += 1
    for r in range(R): advance(r, t)
    load = np.array([sum(1 for k, _ in st if k == 'd') for st in stops])
    used = set(); work = list(pending); n_pass = 4 if POLICY == 'PO_FAST' else 1
    for pas in range(n_pass):   # PO_FAST: orders rejected in this round are re-offered at once (up to 3 more passes)
        load = np.array([sum(1 for k, _ in st if k == 'd') for st in stops])
        avail = np.where((riders.start.values <= t) & (riders.end.values >= t) & (load < MAX_LOAD))[0]
        avail = np.array([a for a in avail if a not in used], dtype=int)
        if not (work and len(avail)): break
        o = day.iloc[work]
        D = hav(o.sender_lat.values[:, None], o.sender_lng.values[:, None], pos_lat[avail][None], pos_lng[avail][None])
        k = min(KNN, len(avail)); nn = np.argpartition(D, k - 1, axis=1)[:, :k]
        oi = np.repeat(np.arange(len(o)), k); rj = nn.ravel(); dcr = D[oi, rj]
        c = pd.DataFrame({'da_id': o.da_id.values[oi], 'dist_courier_rest_km': dcr})
        ts = pd.Timestamp(t, unit='s', tz='Asia/Shanghai')
        c['dow'] = ts.dayofweek; c['is_weekend'] = o.is_weekend.values[oi]; c['hour'] = ts.hour
        c['min_of_day'] = ts.hour * 60 + ts.minute; c['dist_rest_cust_km'] = o.d_rc.values[oi]
        c['promised_min'] = (o.estimate_arrived_time.values[oi] - o.platform_order_time.values[oi]) / 60
        c['dispatch_lag_min'] = (t - o.platform_order_time.values[oi]) / 60
        c['est_ready_after_dispatch_min'] = (o.ready.values[oi] - t) / 60
        c['courier_load'] = load[avail][rj]
        for nm, ref in [('area_orders_30m', ord_by_area), ('area_grabs_30m', grab_by_area)]:
            c[nm] = [np.searchsorted(ref[a], t, 'right') - np.searchsorted(ref[a], t - 1800, 'left') for a in c.da_id]
        c['area_pressure'] = c.area_orders_30m / c.area_grabs_30m.clip(lower=1)
        Xc = X(c); p50 = M[0.5][0].predict(Xc); q80 = M[0.8][0].predict(Xc) + M[0.8][1]; q90 = M[0.9][0].predict(Xc) + M[0.9][1]
        trav = dcr + c.dist_rest_cust_km.values
        if REJ or POLICY.startswith('PO_REJ'):
            cr = c[FR[:-1]].copy(); cr['rider_rej_rate'] = RR_TR[avail][rj]
            p_hat = BP.predict(cr[FR]); cr['rider_rej_rate'] = RR_ALL[avail][rj]; p_true = BT.predict(cr[FR])
        if REJ: blocked = np.array([avail[r_] in refused[work[i_]] for i_, r_ in zip(oi, rj)])
        BIG = 1e9; postpone = np.full(len(o), 1e6)
        if POLICY == 'NEAREST': cost = dcr
        elif POLICY in ('PO', 'PO_FAST'): cost = p50
        elif POLICY == 'CC_SOFT': cost = trav + LAMBDA * np.maximum(q90, 0)
        elif POLICY == 'CC20':
            waited = c.dispatch_lag_min.values >= FORCE_MIN
            cost = np.where((q80 <= 0) | waited, trav + LAMBDA * np.maximum(q90, 0), BIG)
            postpone = np.where((t - o.platform_order_time.values) / 60 >= FORCE_MIN, 1e6, 50.0)
        elif POLICY == 'PO_CC20':   # Lai objective + chance constraint P(late) <= 20%
            waited = c.dispatch_lag_min.values >= FORCE_MIN
            cost = np.where((q80 <= 0) | waited, p50, BIG)
            postpone = np.where((t - o.platform_order_time.values) / 60 >= FORCE_MIN, 1e6, 50.0)
        elif POLICY == 'PO_TAIL':   # Lai objective + penalty on conformal P90 lateness
            cost = p50 + 1.0 * np.maximum(q90, 0)
        elif POLICY.startswith('PO_REJ'):   # Lai objective + predicted rejection risk x extra delay
            cost = p50 + p_hat * EXTRA
        if REJ: cost = np.where(blocked, BIG, cost)
        ptab = {(i_, j_): p_ for i_, j_, p_ in zip(oi, rj, p_true)} if REJ else None
        Cm = np.full((len(o), len(avail) + len(o)), BIG)
        Cm[oi, rj] = cost; Cm[np.arange(len(o)), len(avail) + np.arange(len(o))] = postpone
        rows, cols = linear_sum_assignment(Cm)
        done = []; rej_now = []
        for i, j in zip(rows, cols):
            if j >= len(avail) or Cm[i, j] >= BIG: continue
            r = avail[j]; g = work[i]; used.add(r)
            if REJ:
                n_offers += 1
                if U[g, min(attempt[g], 59)] < ptab[(i, j)]:
                    attempt[g] += 1; refused[g].add(r); n_rej += 1; rej_now.append(g); continue
            if not stops[r]: pos_t[r] = max(pos_t[r], t)
            _, seq, _ = best_insert(r, g); stops[r] = seq; assigned[g] = r; done.append(g)
        pending = [g for g in pending if g not in set(done)]; work = rej_now
    t += DT
    if t > t0 + 2 * 86400: break


delay = (deliver - day.estimate_arrived_time.values) / 60
res = dict(day=DAY, staffing=STAFF, policy=POLICY, orders=len(day), riders=R,
           late_pct=round(100 * np.nanmean(delay > 0), 2), mean_delay_min=round(np.nanmean(delay), 2),
           p90_delay_min=round(np.nanpercentile(delay, 90), 2), mean_lateness_if_late=round(np.nanmean(delay[delay > 0]), 2),
           p95_delay_min=round(np.nanpercentile(delay, 95), 2), late_gt10_pct=round(100 * np.nanmean(delay > 10), 2),
           seed=SEED, max_load=MAX_LOAD, travel_km_per_order=round(route_km / len(day), 3),
           co2_g_per_order=round(route_km / len(day) * EF_G_PER_KM, 2), unassigned=int((assigned < 0).sum()), rej=REJ,
           reject_rate=round(n_rej / max(n_offers, 1), 4), orders_rejected_pct=round(100 * np.mean(attempt > 0), 2))
pd.DataFrame([res]).to_csv(out_csv, index=False); print(res)
