"""Step 9: manuscript figures (600 dpi TIFF + vector PDF + PNG).
Fig 1 order process, Fig 2 research design, Fig 3 delay distribution,
Fig 4 robustness estimates, Fig 5 dose, Fig A1 slack (appendix), Fig 6 paired simulation runs.
Usage: python3 09_figures.py <results_dir> <figures_out_dir> <data_dir>"""
import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R, OUT, DATA = sys.argv[1], sys.argv[2], sys.argv[3]
ORG = '#c0611b'   # second series; palette validated (CVD dE 22.9)
from matplotlib.patches import FancyBboxPatch
INK, MUTED, GRID, ACC = '#1f1f1f', '#6b6b6b', '#d9d9d9', '#2f63b0'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False})
def save(fig, name):
    fig.savefig(f'{OUT}/{name}.tiff', dpi=600, pil_kwargs={'compression': 'tiff_lzw'}, bbox_inches='tight')
    fig.savefig(f'{OUT}/{name}.pdf', bbox_inches='tight')   # vector, for the LaTeX version
    fig.savefig(f'{OUT}/{name}.png', dpi=300, bbox_inches='tight'); plt.close(fig)
r1 = lambda v: f'{np.floor(v * 10 + 0.5) / 10:.1f}'   # round half up, as in the text
def forest(ax, labels, est, lo, hi, xlabel, ref=None):
    y = np.arange(len(labels))[::-1]
    ax.hlines(y, lo, hi, color=ACC, lw=1.6); ax.plot(est, y, 'o', color=ACC, ms=6, mec='white', mew=1)
    for yi, e in zip(y, est): ax.text(hi[list(y).index(yi)] + 0.15, yi, r1(e), va='center', color=INK, fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels(labels); ax.set_xlabel(xlabel)
    ax.grid(axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True); ax.tick_params(axis='y', length=0)
    if ref is not None: ax.axvline(ref, color=MUTED, lw=0.8, ls='--')
# ---- Fig 1
r = pd.read_csv(f'{R}/robustness_mechanism.csv'); r = r[r.outcome == 'late']
pick = [('A0 DML base controls', 'Double ML, first-offer controls'),
        ('A1 DML + restaurant history + same-restaurant +-30min late rate', '+ restaurant history and same-restaurant\nlate rate (±30 min)'),
        ('A2 as A1, first offer to nearest-known rider only (dcr1<=1km)', 'As above, first rider within 1 km'),
        ('B linear, restaurant x day FE, cluster by restaurant', 'Linear, restaurant × day fixed effects,\nclustered by restaurant')]
d = pd.DataFrame([r[r.test == k].iloc[0] for k, _ in pick])
fig, ax = plt.subplots(figsize=(6.3, 2.6))
forest(ax, [l for _, l in pick], d.effect.values * 100, d.ci_low.values * 100, d.ci_high.values * 100,
       'Effect of at least one rejection on the late-delivery rate (percentage points, 95% CI)')
ax.axvline(9.5, color=MUTED, lw=0.8, ls='--'); ax.text(9.55, 3.35, 'raw gap 9.5', color=MUTED, fontsize=8, va='center')
ax.set_xlim(0, 11); save(fig, 'Figure4_robustness')
# ---- Fig 2
s = pd.read_csv(f'{R}/dose_slack.csv'); s = s[s.outcome == 'late']
dose = s[s.test.str.startswith('3 dose')]; sl = s[s.test.str.startswith('2 slack')]
fig, a1 = plt.subplots(figsize=(4.2, 2.6))
x = np.arange(3)
a1.errorbar(x, dose.effect * 100, yerr=[(dose.effect - dose.ci_low) * 100, (dose.ci_high - dose.effect) * 100], fmt='o-', color=ACC,
            ms=6, lw=1.6, capsize=3, mec='white', mew=1)
for xi, e in zip(x, dose.effect * 100): a1.text(xi + 0.12, e, r1(e), color=INK, fontsize=8, va='center')
a1.set_xticks(x); a1.set_xticklabels(['1', '2', '3 or more']); a1.set_xlabel('Number of rejections')
a1.set_ylabel('Effect on late-delivery rate (pp)')
a1.grid(axis='y', color=GRID, lw=0.6); a1.set_axisbelow(True); a1.set_ylim(0, 18); save(fig, 'Figure5_dose')
# appendix figure: effect by time left to the promise
labs = ['≤28.7', '28.7–29.8', '29.8–32.7', '32.7–39.5', '>39.5']; x2 = np.arange(5)
fig, a2 = plt.subplots(figsize=(5.2, 2.6))
a2.errorbar(x2, sl.effect * 100, yerr=[(sl.effect - sl.ci_low) * 100, (sl.ci_high - sl.effect) * 100], fmt='o', color=ACC,
            ms=6, capsize=3, mec='white', mew=1)
for xi, e in zip(x2, sl.effect * 100): a2.text(xi + 0.12, e, r1(e), color=INK, fontsize=8, va='center')
a2.set_xticks(x2); a2.set_xticklabels(labs, fontsize=8); a2.set_xlabel('Minutes left to the promise at the first offer (quintiles)')
a2.set_ylabel('Effect on late-delivery rate (pp)')
a2.grid(axis='y', color=GRID, lw=0.6); a2.set_axisbelow(True); a2.set_ylim(0, 12); save(fig, 'FigureA1_slack')
# ---- Fig 3
b = pd.read_csv(f'{R}/sim_runs.csv'); f8 = b[b.policy == 'PO_FAST']
k = ['day', 'staffing', 'seed']; base = b[b.policy == 'PO'].set_index(k).late_pct
rows = [('Instant re-offer\nafter a rejection', f8.set_index(k).late_pct),
        ('Rejection-risk\npenalty, 1.76 min', b[b.policy == 'PO_REJ'].set_index(k).late_pct),
        ('Rejection-risk\npenalty, 5 min', b[b.policy == 'PO_REJ5'].set_index(k).late_pct)]
fig, ax = plt.subplots(figsize=(6.3, 2.4)); rng = np.random.default_rng(0)
for i, (lab, ser) in enumerate(rows):
    dlt = (ser - base.reindex(ser.index)).values; y = 2 - i
    ax.plot(dlt, y + rng.uniform(-0.12, 0.12, len(dlt)), 'o', color=ACC, ms=5, alpha=0.85, mec='white', mew=0.6)
    ax.plot([dlt.mean()] * 2, [y - 0.25, y + 0.25], color=INK, lw=1.6)
    ax.text(1.75, y, f'mean {dlt.mean():+.2f}'.replace('-', '−') + f'; better in {int((dlt < 0).sum())} of {len(dlt)}', va='center', fontsize=8, color=INK)
ax.axvline(0, color=MUTED, lw=0.8, ls='--'); ax.set_yticks([2, 1, 0]); ax.set_yticklabels([l for l, _ in rows])
ax.set_xlabel('Change in late-delivery rate vs. baseline dispatch (percentage points; each dot = one paired run)')
ax.set_xlim(-2, 3.4); ax.grid(axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True); ax.tick_params(axis='y', length=0)
save(fig, 'Figure6_simulation_runs')
print('ok')

def box(ax, x, y, w, h, text, fc='white', ec=MUTED, fs=8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.04', fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=INK, fontweight='bold' if bold else 'normal')
def arrow(ax, x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', color=MUTED, lw=1))
# ---- Fig 1: order process and where a rejection enters (estimates from Table 2)
fig, ax = plt.subplots(figsize=(6.3, 2.5)); ax.set_xlim(-0.15, 10.05); ax.set_ylim(0, 4); ax.axis('off')
steps = [(0.0, 'Order\nplaced'), (1.7, 'Offer to\nrider 1'), (3.4, 'Rider 1\nrejects'), (5.1, 'Rider 2\naccepts'), (6.8, 'Pickup at\nrestaurant'), (8.5, 'Arrival at\ncustomer')]
for i, (x, t) in enumerate(steps):
    box(ax, x, 2.3, 1.4, 1.0, t, fc='#eef3fb' if i in (2, 3) else 'white', ec=ACC if i in (2, 3) else MUTED)
    if i: arrow(ax, steps[i - 1][0] + 1.4, 2.8, x, 2.8)
def brace(x1, x2, y, text, col):
    ax.plot([x1, x1, x2, x2], [y + 0.15, y, y, y + 0.15], color=col, lw=1.2)
    ax.text((x1 + x2) / 2, y - 0.3, text, ha='center', va='top', fontsize=8, color=INK)
brace(0.0, 5.1, 1.9, 'Order to acceptance:\n+2.18 min after a rejection', ACC)
brace(5.1, 6.8, 1.9, 'Acceptance to pickup:\n+0.10 min', MUTED)
brace(6.8, 9.9, 1.9, 'Pickup to arrival:\nno measurable change', MUTED)
ax.text(5.0, 0.05, 'Late = arrival after the delivery time promised at checkout.  Effect of at least one rejection on the late rate: +7.4 pp.', ha='center', fontsize=8, color=MUTED)
save(fig, 'Figure1_order_process')
# ---- Fig 2: research design
fig, ax = plt.subplots(figsize=(7.2, 3.9)); ax.set_xlim(0, 12); ax.set_ylim(0, 6.6); ax.axis('off')
for x, t in [(0.1, 'Meituan INFORMS TSL data\n17–24 Oct 2022, 23 areas\n654,343 offer records'),
             (4.15, 'Sample: not pre-booked,\ndispatched, delivered in\n1–180 min; 546,340 orders'),
             (8.2, 'Treatment: at least one\nrejection (10.3% of orders)\nControls: first-offer data')]:
    box(ax, x, 5.0, 3.7, 1.35, t, fs=7.5)
arrow(ax, 3.8, 5.67, 4.15, 5.67); arrow(ax, 7.85, 5.67, 8.2, 5.67)
ax.text(0.1, 4.55, 'Part 1. Causal effect of a rejection', fontsize=8, fontweight='bold', color=ACC)
for i, t in enumerate(['Double ML\n(5-fold cross-fitting)\nSection 5.1', 'Robustness: restaurant\ncontrols, nearby riders,\nfixed effects, sensitivity\nSection 5.2',
                       'Mechanism: which\nstage absorbs\nthe delay\nSection 5.3', 'Dose: 1, 2, 3+\nrejections\nSection 5.4']):
    box(ax, 0.1 + i * 2.98, 2.75, 2.8, 1.55, t, ec=ACC, fs=7.5)
ax.text(0.1, 2.3, 'Part 2. Dispatch simulation: 3 areas, 2 days, 2 staffing levels, 3 seeds = 12 paired runs (Section 5.5)', fontsize=8, fontweight='bold', color=ORG)
for i, t in enumerate(['Baseline: assign to minimise\npredicted median delay; riders\nreject with probabilities\nestimated from the data',
                       'Alternative A: baseline\n+ penalty for predicted\nrejection risk', 'Alternative B: baseline\n+ instant re-offer of a\nrejected order']):
    box(ax, 0.1 + i * 4.05, 0.3, 3.7, 1.7, t, ec=ORG, fs=7.5)
save(fig, 'Figure2_research_design')
# ---- Fig 3: delay distribution by rejection
f = pd.read_pickle(f'{DATA}/orders.pkl')
fig, ax = plt.subplots(figsize=(6.3, 2.8)); bins = np.arange(-40, 41, 1)
for lab, sub, col in [('Never rejected', f[f.D == 0], ACC), ('Rejected at least once', f[f.D == 1], ORG)]:
    h, e = np.histogram(sub.delay.clip(-39.5, 39.5), bins=bins); h = h / len(sub) * 100
    ax.step(e[:-1], h, where='post', color=col, lw=1.6, label=f'{lab} ({sub.late.mean()*100:.1f}% late)')
ax.axvspan(-2.2, 0, color=GRID, alpha=0.6, lw=0); ax.axvline(0, color=INK, lw=0.8)
ax.text(-2.6, 0.6, 'promised\ntime', fontsize=8, color=INK, ha='right')
ax.text(11, 3.3, 'Shaded band: last 2.2 min before the promise\n(7.1% of never-rejected orders arrive in it)', fontsize=8, color=INK)
ax.set_xlabel('Arrival minus promised time (minutes; values beyond ±40 shown at the ends)'); ax.set_ylabel('Share of orders (%)')
ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8, loc='upper right')
save(fig, 'Figure3_delay_distribution')
print('ok2')
