"""Step 2: empirical food-ready delays for the simulator (<data_dir>/ready_delay_min.npy).
Delay = pickup (fetch) time minus the platform's estimated food-ready time, in minutes, clipped to [-15, 60].
Only waybills where the rider was surely waiting at the restaurant are used: the rider accepted the order
at least 5 minutes before the estimated ready time after allowing for the ride to the restaurant
(2.0 + 4.5 min per km from the acceptance location). Training days 17-22 Oct 2022 only.
Usage: python3 02_ready_delay.py <all_waybill_info_meituan_0322.csv> <data_dir>
"""
import sys, numpy as np, pandas as pd
wb_csv, data = sys.argv[1:3]
wb = pd.read_csv(wb_csv)
def hav(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = [np.radians(np.asarray(x, float) / 1e6) for x in (lat1, lng1, lat2, lng2)]
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lng2-lng1)/2)**2
    return 6371 * 2 * np.arcsin(np.sqrt(a))
o = wb[(wb.is_courier_grabbed == 1) & (wb.estimate_meal_prepare_time > 0) & (wb.fetch_time > 0) & (wb.dt <= 20221022)].copy()
d = (o.fetch_time - o.estimate_meal_prepare_time) / 60
km = hav(o.grab_lat, o.grab_lng, o.sender_lat, o.sender_lng)
waiting = o.grab_time + (2.0 + 4.5 * km + 5) * 60 <= o.estimate_meal_prepare_time
x = d[waiting].clip(-15, 60).values
np.save(f'{data}/ready_delay_min.npy', x)
print(f'ready delays: {len(x)} waybills, mean {x.mean():.2f} min, median {np.median(x):.2f} min')
