"""
Evaluation of SA2E (one model per station) on the test period (2024) of the DWD/IFS dataset, with the raw IFS HRES
wind speed as reference. The model embeds the forecasts of the stations of its config.location_ids. Queries, archive
and scores: experiments/dwd_ifs/evaluation.py.

Run from the repository root:
    uv run -m experiments.dwd_ifs.sa2e_metrics                   # all stations with a trained model
    uv run -m experiments.dwd_ifs.sa2e_metrics 00298 00342       # these stations
    uv run -m experiments.dwd_ifs.sa2e_metrics --tag nb2 --k 100 # models of a tag, k = 100
    uv run -m experiments.dwd_ifs.sa2e_metrics --k station           # k per station, selected on the validation period
    uv run -m experiments.dwd_ifs.sa2e_metrics --k global        # one k for all stations, selected on the validation period

Results:
    dwd_ifs/evaluation/metrics_evaluation.csv (rows: stations, columns: Metric, Model)
    dwd_ifs/evaluation/<model>/per_sample/<model>_<station>.npz (<model>: SA2E_k<k>, SA2E_<tag>_k<k>, SA2E_kall, ...)
    dwd_ifs/evaluation/k_selection/<model>.csv (--k station, --k global: selected k and validation CRPS per k)
    dwd_ifs/evaluation/IFS/per_sample/IFS_<station>.npz
"""
from .evaluation import main

main("SA2E")
