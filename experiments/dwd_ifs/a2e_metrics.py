"""
Evaluation of A2E (one model per station) on the test period (2024) of the DWD/IFS dataset, with the raw IFS HRES
wind speed as reference. Queries, archive and scores: experiments/dwd_ifs/evaluation.py.

Run from the repository root:
    .venv/bin/python -m experiments.dwd_ifs.a2e_metrics                  # all stations with a trained model
    .venv/bin/python -m experiments.dwd_ifs.a2e_metrics 00298 00342      # these stations
    uv run -m experiments.dwd_ifs.a2e_metrics --tag T3 --k 500          # models of a tag, softmax top-k with k = 500
    uv run -m experiments.dwd_ifs.a2e_metrics --k all                    # softmax over the whole usable archive (default)
    uv run -m experiments.dwd_ifs.a2e_metrics --k station                    # k per station, selected on the validation period
    uv run -m experiments.dwd_ifs.a2e_metrics --k global                 # one k for all stations, selected on the validation period
    uv run -m experiments.dwd_ifs.a2e_metrics --uniform --k station          # uniform top-k, k per station (validation period)
    uv run -m experiments.dwd_ifs.a2e_metrics --k curve                  # validation CRPS for k up to all windows
    uv run -m experiments.dwd_ifs.a2e_metrics --k all --ess-match        # logits rescaled to the ESS of the training archive length

Results:
    dwd_ifs/evaluation/metrics_evaluation.csv (rows: stations, columns: Metric, Model)
    dwd_ifs/evaluation/<model>/per_sample/<model>_<station>.npz (<model>: A2E_k<k>, A2E_<tag>_k<k>, A2E_<tag>_kall, A2E_<tag>_kstation, A2E_<tag>_kglobal;
        with --ess-match the suffix _ess)
    dwd_ifs/evaluation/k_selection/<model>.csv (--k station, --k global: selected k and validation CRPS per k)
    dwd_ifs/evaluation/IFS/per_sample/IFS_<station>.npz
"""
from .evaluation import main

main("A2E")
