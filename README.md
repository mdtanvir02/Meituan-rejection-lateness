# The lateness cost of rider rejections in on-demand food delivery

Code for the paper *When a rider says no: the lateness cost of courier rejections in on-demand food delivery* (under review).

Using the public Meituan INFORMS TSL challenge data, the code estimates how much a rider's rejection of an offered order raises the chance of late delivery (double machine learning, robustness and sensitivity checks), finds which delivery stage absorbs the delay, and compares two dispatch responses in a simulation.

## Data

The data are **not** included and may not be redistributed. Request them from the INFORMS TSL Data-Driven Research Challenge (TSL-Meituan 2024): <https://connect.informs.org/tsl/tslresources/datachallenge>, under the challenge's academic-use terms.

Put these two files in `data/raw/`:

| File | Used by |
|---|---|
| `all_waybill_info_meituan_0322.csv` | all steps |
| `courier_wave_info_meituan.csv` | simulation (step 7) |

Nothing derived from the order-level data is stored in this repository. `work/` (intermediate files) and `data/` are git-ignored. `results/` holds only aggregate estimates.

## Setup

Python 3.13 was used.

```bash
pip install -r requirements.txt
```

## Run

```bash
./run_all.sh          # set JOBS=8 to run more simulations in parallel
```

Or run the steps one at a time, in this order:

| Step | Script | Output | Paper |
|---|---|---|---|
| 1 | `src/01_clean.py` | cleaned train (17–22 Oct) and test (23–24 Oct) orders | Data section |
| 2 | `src/02_ready_delay.py` | empirical food-ready delays for the simulator | Appendix A |
| 3 | `src/03_rejection_model.py` | rejection predictor and the simulator's rejection model; rider rejection rates | Appendix B |
| 4 | `src/04_build_orders.py` | order-level analysis file with first-offer controls; first DML estimate | Data, Methods |
| 5 | `src/05_robustness_mechanism.py` | main effect, robustness, sensitivity value, delay stages, final rider | Sections 5.1–5.3, Fig. 4, Table 3, Appendix D |
| 6 | `src/06_dose_slack.py` | effect by number of rejections and by time left to the promise | Section 5.4, Fig. 5, Appendix C |
| 7 | `src/07_simulate.py` | one simulation run (called by step 8) | Section 5.5, Appendix A |
| 8 | `src/08_run_simulations.py` | 48 runs: 2 days × 2 staffing levels × 3 seeds × 4 dispatch rules, with paired summary | Section 5.5, Table 4, Fig. 6 |
| 9 | `src/09_figures.py` | Figures 1–6 and C1 (PDF, PNG, 600 dpi TIFF) | all figures |

Each script prints its usage line when opened. Steps 4–6 take roughly 10–30 minutes each on a laptop. One simulation run takes about 4 minutes, so step 8 takes about 50 minutes with 4 parallel jobs.

`07_simulate.py` also contains other dispatch rules (`NEAREST`, `CC_SOFT`, `CC20`, `PO_CC20`, `PO_TAIL`) from earlier exploratory work. The paper does not report them.

## Results in this repository

`results/` contains the aggregate tables behind the paper: `robustness_mechanism.csv`, `dose_slack.csv`, `sim_runs.csv`, `sim_summary.csv`, `rejection_model.txt`. Running the pipeline reproduces them. Random seeds are fixed.

## License

MIT (see `LICENSE`). The license covers the code only, not the Meituan data.
