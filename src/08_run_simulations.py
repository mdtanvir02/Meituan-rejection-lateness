"""Step 8: run the 48 simulation runs of the paper and summarise them.
2 days (23, 24 Oct 2022) x 2 staffing levels (80%, 100%) x 3 seeds x 4 dispatch rules, riders may reject (rej=1),
at most 2 orders per rider. Rules: PO = baseline (minimise predicted median delay); PO_REJ / PO_REJ5 = baseline +
predicted rejection probability x 1.76 / 5 min; PO_FAST = baseline + instant re-offer of rejected orders.
Writes <results_dir>/sim_runs.csv (one row per run) and sim_summary.csv (paired differences vs PO).
Usage: python3 08_run_simulations.py <raw_dir> <waybill_csv> <data_dir> <results_dir> [parallel_jobs]
"""
import sys, os, subprocess, itertools, pandas as pd
from concurrent.futures import ThreadPoolExecutor
raw, wb_csv, data, res = sys.argv[1:5]; jobs = int(sys.argv[5]) if len(sys.argv) > 5 else 4
here = os.path.dirname(os.path.abspath(__file__)); tmp = os.path.join(data, 'sim_runs'); os.makedirs(tmp, exist_ok=True)
runs = list(itertools.product([20221023, 20221024], [0.8, 1.0], [0, 1, 2], ['PO', 'PO_REJ', 'PO_REJ5', 'PO_FAST']))
def one(r):
    day, staff, seed, pol = r; out = os.path.join(tmp, f'{day}_{staff}_{seed}_{pol}.csv')
    if not os.path.exists(out):
        subprocess.run([sys.executable, '-I', os.path.join(here, '07_simulate.py'), raw, wb_csv, data, out,
                        str(day), str(staff), pol, '2', str(seed), '1'], check=True, stdout=subprocess.DEVNULL)
    return out
with ThreadPoolExecutor(jobs) as ex: files = list(ex.map(one, runs))
b = pd.concat([pd.read_csv(f) for f in files], ignore_index=True); b.to_csv(f'{res}/sim_runs.csv', index=False)
k = ['day', 'staffing', 'seed']; po = b[b.policy == 'PO'].set_index(k); rows = []
for pol in ['PO_REJ', 'PO_REJ5', 'PO_FAST']:
    z = b[b.policy == pol].set_index(k); dl = z.late_pct - po.late_pct; dp = z.p95_delay_min - po.p95_delay_min
    rows.append(dict(policy=pol, late_diff_pp=round(dl.mean(), 3), late_min=round(dl.min(), 2), late_max=round(dl.max(), 2),
                     late_wins=int((dl < 0).sum()), p95_diff=round(dp.mean(), 3), p95_wins=int((dp < 0).sum()),
                     rejected_orders_diff_pp=round((z.orders_rejected_pct - po.orders_rejected_pct).mean(), 2),
                     km_per_order_diff=round((z.travel_km_per_order - po.travel_km_per_order).mean(), 4), n=len(dl)))
s = pd.DataFrame(rows); s.to_csv(f'{res}/sim_summary.csv', index=False); print(s.to_string())
