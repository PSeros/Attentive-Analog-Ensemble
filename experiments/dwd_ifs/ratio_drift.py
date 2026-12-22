"""
Descriptive figures of the relation between measured and forecast wind speed at the DWD stations over the years.

Changes of the roughness around a station (growing trees, new buildings), of the station itself or of the forecast
model change the ratio of the measured to the forecast wind speed. Such effects are roughly multiplicative, so the
relation is described by the ratio R = sum(observation) / sum(forecast) over a period, with the IFS forecast
wind_speed_10m at the same hour and only hours where both are present. The ratio of the sums is used instead of the
mean of the hourly ratios, which would be dominated by the hours with small forecasts.

Figures in dwd_ifs/evaluation/ratio_drift/:
    ratio_stations_<i>.png      per station: R over centered moving windows of 30 days and 365 days, and the linear
                                trend of log R 2017-2024 (monthly log R with calendar month dummies, drawn through
                                R of 2024); title: trend in % per year and a descriptive class (`classify`)
    ratio_overview.png          365-day R of all stations relative to the mean R 2017-2024 of the station, their
                                median, and in colour the N_HIGHLIGHT stations with the largest deviation
    observations_overview.png   the same for the mean observation (same stations in colour)
    forecasts_overview.png      the same for the mean forecast (same stations in colour)
A centered window needs half a window on each side, so the 365-day curves start in July 2017 and end in July 2025.

Run from the repository root:
    .venv/bin/python -m experiments.dwd_ifs.ratio_drift
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .data import EVALUATION_DIR, StationData

FIGURE_DIR = EVALUATION_DIR / "ratio_drift"
FORECAST = "wind_speed_10m"
SHORT_WINDOW, LONG_WINDOW = 30, 365     # days
MIN_COVERAGE = 0.5                      # share of hours with observation and forecast in a window or month
MIN_SEGMENT = 12                        # months on each side of a break
HAC_LAGS = 12                           # Newey-West lags of the monthly residuals
HOURS_PER_YEAR = 8766.0

COLORS = {"short": "#b4b4b4", "long": "#257de0", "trend": "#f47230", "text": "#191919", "muted": "#666666"}
HIGHLIGHT_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # categorical slots 1-5
N_HIGHLIGHT = len(HIGHLIGHT_COLORS)
OVERVIEWS = {
    "ratio": ("ratio_overview.png", "R = Messung / Prognose", "R (365 Tage) / R 2017-2024"),
    "observations": ("observations_overview.png", "Messung (FF_10)", "Mittel (365 Tage) / Mittel 2017-2024"),
    "forecasts": ("forecasts_overview.png", "IFS-Prognose wind_speed_10m", "Mittel (365 Tage) / Mittel 2017-2024"),
}


# ----------------------------------------------------------------------------------------------------------------
# Ratio of measurement to forecast
# ----------------------------------------------------------------------------------------------------------------

def hourly_pairs(data: StationData):
    """Observation and forecast wind speed (time, station), 0 where one of them is missing, and the mask."""
    y = data.observations[:, :, 0].astype(np.float64)
    x = data.forecasts[:, :, data.variables.index(FORECAST)].astype(np.float64)
    valid = np.isfinite(y) & np.isfinite(x)
    return np.where(valid, y, 0.0), np.where(valid, x, 0.0), valid


def daily_sums(data: StationData) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray]:
    """Days and the daily sums of observation, forecast and valid hours, each (day, station)."""
    y, x, valid = hourly_pairs(data)
    day = data.time_index.floor("D")
    days = pd.DatetimeIndex(day.unique())
    position = days.get_indexer(day)
    sums = [np.zeros((len(days), y.shape[1])) for _ in range(3)]
    for total, values in zip(sums, (y, x, valid.astype(np.float64))):
        np.add.at(total, position, values)
    return days, *sums


def moving_ratio(numerator: np.ndarray, denominator: np.ndarray, n: np.ndarray, window: int) -> np.ndarray:
    """
    Centered moving ratio sum(numerator) / sum(denominator) over `window` days, (day, station); NaN where the window
    is incomplete or has less than MIN_COVERAGE of its hours (`n`: valid hours per day).
    """
    def moving_sum(a):
        c = np.concatenate([np.zeros((1, a.shape[1])), np.cumsum(a, axis=0)])
        first = np.arange(len(a)) - window // 2
        lo, hi = np.clip(first, 0, len(a)), np.clip(first + window, 0, len(a))
        out = c[hi] - c[lo]
        out[(first < 0) | (first + window > len(a))] = np.nan
        return out
    num, den, hours = moving_sum(numerator), moving_sum(denominator), moving_sum(n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(hours >= MIN_COVERAGE * 24 * window, num / den, np.nan)


def monthly_log_ratio(data: StationData, end: pd.Timestamp):
    """Monthly log R before `end`: months, decimal years relative to `end`, log R (month, station)."""
    y, x, valid = hourly_pairs(data)
    keep = data.time_index < end
    month = data.time_index[keep].tz_localize(None).to_period("M")
    months = pd.PeriodIndex(month.unique())
    position = months.get_indexer(month)
    o, f, n = (np.zeros((len(months), y.shape[1])) for _ in range(3))
    for total, values in zip((o, f, n), (y[keep], x[keep], valid[keep].astype(np.float64))):
        np.add.at(total, position, values)
    hours = np.asarray(months.days_in_month * 24, dtype=np.float64)[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        log_r = np.where(n >= MIN_COVERAGE * hours, np.log(o / f), np.nan)
    middle = months.to_timestamp(how="start") + pd.to_timedelta(months.days_in_month / 2, unit="D")
    years = (middle - end.tz_localize(None)) / pd.Timedelta(hours=HOURS_PER_YEAR)
    return months, np.asarray(years, dtype=np.float64), log_r


def newey_west_se(design: np.ndarray, residuals: np.ndarray, lags: int) -> np.ndarray:
    """Standard errors of OLS coefficients with the Newey-West (Bartlett) covariance."""
    xtx_inv = np.linalg.pinv(design.T @ design)
    u = design * residuals[:, None]
    meat = u.T @ u
    for lag in range(1, lags + 1):
        gamma = u[lag:].T @ u[:-lag]
        meat += (1 - lag / (lags + 1)) * (gamma + gamma.T)
    return np.sqrt(np.diag(xtx_inv @ meat @ xtx_inv))


def fit_station(months: pd.PeriodIndex, years: np.ndarray, log_r: np.ndarray) -> dict:
    """
    Linear trend and best single break of the monthly log R of one station (calendar month dummies for the seasonal
    cycle).

    Returns:
        slope (log R per year), slope_se, r2_trend, r2_break (share of the variance without seasonal cycle
        explained), break_month, break_step (log R after - before)
    """
    ok = np.isfinite(log_r)
    m, t, r = months[ok], years[ok], log_r[ok]
    dummies = (np.asarray(m.month)[:, None] == np.arange(1, 13)[None, :]).astype(np.float64)
    design = np.column_stack([dummies, t])
    coef, *_ = np.linalg.lstsq(design, r, rcond=None)
    residual = r - design @ coef
    seasonal_residual = r - dummies @ np.linalg.lstsq(dummies, r, rcond=None)[0]
    sst = float(np.sum(seasonal_residual ** 2))
    se = newey_west_se(design, residual, HAC_LAGS)

    best = (np.inf, None, np.nan)
    for i in range(MIN_SEGMENT, len(r) - MIN_SEGMENT + 1):
        d = np.column_stack([dummies, (np.arange(len(r)) >= i).astype(np.float64)])
        c, *_ = np.linalg.lstsq(d, r, rcond=None)
        sse = float(np.sum((r - d @ c) ** 2))
        if sse < best[0]:
            best = (sse, m[i], c[-1])
    return {
        "slope": float(coef[-1]), "slope_se": float(se[-1]),
        "r2_trend": 1 - float(np.sum(residual ** 2)) / sst,
        "r2_break": 1 - best[0] / sst,
        "break_month": str(best[1]), "break_step": float(best[2]),
    }


def classify(row) -> str:
    """Descriptive class of the course of R: stable, trend or break (larger explained variance), by size and z."""
    size = max(abs(row.change_2017_2024_pct), abs(row.break_step_pct))
    if size < 3 or (abs(row.slope / row.slope_se) < 2 and abs(row.break_step_pct) < 5):
        return "stable"
    return "break" if row.r2_break > row.r2_trend + 0.05 else "trend"


def station_table(data: StationData) -> pd.DataFrame:
    """Per station: R of 2017/18, 2024 and 2025, trend and break of log R 2017-2024 and the descriptive class."""
    end = data.test_start
    months, years, log_r = monthly_log_ratio(data, end)
    table = pd.DataFrame([{"station": station, "name": data.stations.loc[station, "name"],
                           **fit_station(months, years, log_r[:, s])}
                          for s, station in enumerate(data.station_ids)]).set_index("station")
    days, obs, fc, _ = daily_sums(data)
    for label, mask in (("R_2017_2018", (days.year >= 2017) & (days.year <= 2018)), ("R_2024", days.year == 2024),
                        ("R_2025", days.year == 2025)):
        table[label] = obs[mask].sum(axis=0) / fc[mask].sum(axis=0)
    table["change_2017_2024_pct"] = 100 * (table.R_2024 / table.R_2017_2018 - 1)
    table["trend_pct_per_year"] = 100 * (np.exp(table.slope) - 1)
    table["trend_se_pct"] = 100 * table.slope_se
    table["break_step_pct"] = 100 * (np.exp(table.break_step) - 1)
    table["kind"] = [classify(r) for r in table.itertuples()]
    return table


# ----------------------------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------------------------

def plot_stations(data: StationData, table: pd.DataFrame, per_figure: int = 24):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    days, obs, fc, n = daily_sums(data)
    short = moving_ratio(obs, fc, n, SHORT_WINDOW)
    long = moving_ratio(obs, fc, n, LONG_WINDOW)
    dates = days.tz_localize(None)
    end = data.test_start.tz_localize(None)
    hours = data.time_index.tz_localize(None)[::24]
    before = hours < end
    years = np.asarray((hours[before] - end) / pd.Timedelta(hours=HOURS_PER_YEAR), dtype=np.float64)
    stations = data.station_ids
    n_cols = 4
    paths = []
    for part, first in enumerate(range(0, len(stations), per_figure)):
        chunk = stations[first:first + per_figure]
        n_rows = int(np.ceil(len(chunk) / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 2.5 * n_rows), sharex=True,
                                 squeeze=False)
        for ax, station in zip(axes.flat, chunk):
            s = data.position(station)
            row = table.loc[station]
            ax.axvspan(end, dates[-1], color="#f0f0f0", lw=0)
            ax.axvline(data.validation_start.tz_localize(None), color="#d0d0d0", lw=0.8)
            ax.plot(dates, short[:, s], color=COLORS["short"], lw=0.7)
            ax.plot(dates, long[:, s], color=COLORS["long"], lw=2)
            ax.plot(hours[before], row.R_2024 * np.exp(row.slope * years), color=COLORS["trend"], lw=1.5)
            ax.set_title(f"{station} {row['name'][:22]}  {row.trend_pct_per_year:+.1f} %/a ({row.kind})",
                         fontsize=8.5, color=COLORS["text"], loc="left")
            ax.tick_params(labelsize=7, colors=COLORS["muted"])
            ax.grid(axis="y", color="#e8e8e8", lw=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            lo, hi = np.nanpercentile(short[:, s], [1, 99])
            ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
        for ax in list(axes.flat)[len(chunk):]:
            ax.set_visible(False)
        handles = [plt.Line2D([], [], color=COLORS["short"], lw=0.7),
                   plt.Line2D([], [], color=COLORS["long"], lw=2),
                   plt.Line2D([], [], color=COLORS["trend"], lw=1.5)]
        fig.suptitle("R = Messung / IFS-Prognose (Wind 10 m), zentriertes gleitendes Verhältnis der Summen; "
                     "grau hinterlegt: Testjahr 2025, Linie: Beginn Validierung 2024",
                     y=0.995, fontsize=10, color=COLORS["text"])
        fig.legend(handles, ["R 30 Tage", "R 365 Tage", "linearer Trend von log R 2017-2024"],
                   loc="upper center", bbox_to_anchor=(0.5, 0.975), ncol=3, frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.955))
        path = FIGURE_DIR / f"ratio_stations_{part + 1}.png"
        fig.savefig(path, dpi=110, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def relative_levels(data: StationData) -> tuple[pd.DatetimeIndex, dict]:
    """
    Centered 365-day R, mean observation and mean forecast (hours with both), each relative to the mean of the
    station over 2017-2024, (day, station).
    """
    days, obs, fc, n = daily_sums(data)
    before = days < data.test_start
    levels = {}
    for key, numerator, denominator in (("ratio", obs, fc), ("observations", obs, n), ("forecasts", fc, n)):
        moving = moving_ratio(numerator, denominator, n, LONG_WINDOW)
        levels[key] = moving / (numerator[before].sum(axis=0) / denominator[before].sum(axis=0))[None, :]
    return days, levels


def outliers(relative: np.ndarray, n: int = N_HIGHLIGHT) -> np.ndarray:
    """Positions of the n curves with the largest maximal |log| deviation from 1, largest first."""
    with np.errstate(invalid="ignore", divide="ignore"):
        score = np.nanmax(np.abs(np.log(relative)), axis=0)
    return np.argsort(-np.nan_to_num(score, nan=-1))[:n]


def spread_labels(y: np.ndarray, gap: float) -> np.ndarray:
    """Label positions near `y` with at least `gap` between neighbours (order kept)."""
    order = np.argsort(y)
    placed = np.array(y, dtype=float)[order]
    for i in range(1, len(placed)):
        placed[i] = max(placed[i], placed[i - 1] + gap)
    shift = (placed - np.array(y, dtype=float)[order]).mean()
    out = np.empty_like(placed)
    out[order] = placed - max(shift, 0) / 2
    return out


def plot_overview(data: StationData, table: pd.DataFrame):
    """
    Three figures: R, observations and forecasts (365 days, centered) relative to the mean of each station over
    2017-2024; all stations in grey, their median, and in colour the stations with the most deviating R (the same
    stations and colours in all three figures).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    days, levels = relative_levels(data)
    dates = days.tz_localize(None)
    highlight = outliers(levels["ratio"])
    stations = data.station_ids
    finite = np.concatenate([v[np.isfinite(v)] for v in levels.values()])
    ylim = (finite.min() - 0.02, finite.max() + 0.02)
    paths = []
    for key, (filename, quantity, ylabel) in OVERVIEWS.items():
        relative = levels[key]
        fig, ax = plt.subplots(figsize=(11.5, 5.2))
        for s in range(relative.shape[1]):
            if s not in highlight:
                ax.plot(dates, relative[:, s], color="#d2d2d2", lw=0.7, zorder=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            median = np.nanmedian(relative, axis=1)
        ax.plot(dates, median, color=COLORS["text"], lw=2.2, zorder=3, label="Median aller Stationen")
        ends = []
        for color, s in zip(HIGHLIGHT_COLORS, highlight):
            station = stations[s]
            ax.plot(dates, relative[:, s], color=color, lw=2, zorder=2,
                    label=f"{station} {table.loc[station, 'name']}")
            last = np.flatnonzero(np.isfinite(relative[:, s]))[-1]
            ends.append((dates[last], relative[last, s], station))
        label_y = spread_labels(np.array([e[1] for e in ends]), gap=0.022 * (ylim[1] - ylim[0]))
        for (x, y, station), ly in zip(ends, label_y):
            ax.annotate(station, (x, y), xytext=(x + pd.Timedelta(days=25), ly), fontsize=8,
                        color=COLORS["text"], va="center", annotation_clip=False)
        ax.axhline(1, color=COLORS["muted"], lw=0.8, zorder=0)
        ax.axvline(data.test_start.tz_localize(None), color="#c8c8c8", lw=0.8, zorder=0)
        ax.set_ylim(*ylim)
        ax.set_xlim(dates[0], dates[-1] + pd.Timedelta(days=120))
        ax.set_ylabel(ylabel, color=COLORS["text"])
        ax.set_title(f"{quantity}: gleitendes Mittel über 365 Tage (zentriert), relativ zum Mittel 2017-2024 "
                     f"der Station\nfarbig: die {N_HIGHLIGHT} Stationen mit der größten Abweichung von R "
                     f"(in allen drei Bildern dieselben), schwarz: Median aller {len(stations)} Stationen",
                     loc="left", fontsize=9.5, color=COLORS["text"])
        ax.legend(loc="lower left", frameon=False, fontsize=8, ncol=2)
        ax.grid(axis="y", color="#ececec", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.tight_layout()
        path = FIGURE_DIR / filename
        fig.savefig(path, dpi=120)
        plt.close(fig)
        paths.append(path)
    return paths


def main():
    data = StationData()
    table = station_table(data)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    paths = plot_stations(data, table) + plot_overview(data, table)
    pd.set_option("display.width", 220)
    columns = ["name", "R_2017_2018", "R_2024", "R_2025", "change_2017_2024_pct", "trend_pct_per_year",
               "trend_se_pct", "break_month", "break_step_pct", "kind"]
    print(table[columns].sort_values("change_2017_2024_pct").round(3).to_string())
    print(table.kind.value_counts().to_string())
    for path in paths:
        print(f"Written: {path}")


if __name__ == "__main__":
    main()
