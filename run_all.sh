#!/usr/bin/env bash
# Reproduce all results and figures. Put the Meituan files in data/raw/ first (see README).
set -euo pipefail
RAW=data/raw; WB=$RAW/all_waybill_info_meituan_0322.csv; W=work; R=results; F=figures
mkdir -p $W $R $F
python3 src/01_clean.py $WB $W
python3 src/02_ready_delay.py $WB $W
python3 src/03_rejection_model.py $WB $W $R/rejection_model.txt
python3 src/04_build_orders.py $WB $W $R/first_dml.csv
python3 src/05_robustness_mechanism.py $WB $W $R/robustness_mechanism.csv
python3 src/06_dose_slack.py $WB $W $R/dose_slack.csv
python3 src/08_run_simulations.py $RAW $WB $W $R ${JOBS:-4}   # 48 runs of src/07_simulate.py
python3 src/09_figures.py $R $F $W
