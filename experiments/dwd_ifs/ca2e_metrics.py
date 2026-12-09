"""
Evaluation of CA2E (one model for all stations) on the test period (2025) of the DWD/IFS dataset, with the raw IFS
HRES wind speed as reference. Queries, archive and scores: experiments/dwd_ifs/evaluation.py.

Run from the repository root:
    .venv/bin/python -m experiments.dwd_ifs.ca2e_metrics                  # all stations of the model
    .venv/bin/python -m experiments.dwd_ifs.ca2e_metrics 00282 00298      # these stations
    uv run -m experiments.dwd_ifs.ca2e_metrics --tag T6_n5_d64 --k 500      # models of a tag, k = 500
    uv run -m experiments.dwd_ifs.ca2e_metrics --tag T6_n5_d64 --rolling    # rolling archive, model CA2E_T6_n5_d64_rolling

Results:
    dwd_ifs/evaluation/metrics_evaluation.csv (rows: stations, columns: Metric, Model)
    dwd_ifs/evaluation/<model>/per_sample/<model>_<station>.npz (<model>: CA2E, CA2E_<tag>, CA2E_<tag>_k<k>, with _rolling)
    dwd_ifs/evaluation/IFS/per_sample/IFS_<station>.npz
"""
from .evaluation import main

main("CA2E")
