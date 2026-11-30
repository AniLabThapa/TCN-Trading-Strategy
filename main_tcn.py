"""
main_tcn.py  (v2)
=================
TCN pair ranking on top of the existing MFDCCA pipeline. No existing file is modified.
Run AFTER main.py (needs Result/precompute_v2/mfdcca and Result/full_period/*/best_case.csv).

    python main_tcn.py

Timeline (chronological, no random splits):
    2021           : training history only
    2022 (VALID)   : walk-forward scores; TOP-K and PROBABILITY CUTOFF are tuned here
    2023-2025 (TEST): untouched during tuning; all reported results come from here

Variants reported on the TEST window:
    TCN_POOL         : TCN ranks a broad pool, trades only if prob >= cutoff, top-K
    TCN_GATE_FILTER  : the paper's thresholds select, the TCN vetoes/ranks (prob >= cutoff)
    TCN_STATIC_POOL  : same as TCN_POOL but sees only the CURRENT week's 3 features (no history)
    RANDOM_POOL_AVG  : mean over many random top-K draws from the same pool (floor)
    ORIG_*           : the published methods re-run on the same window
Plus out-of-sample AUC and block-bootstrap confidence intervals on Sharpe differences.
"""

import logging
import pickle
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from config import CONFIG
from data_processing import load_all_token_data_cached
from precompute import load_features_from_cache
from simulation import run_full_period_evaluation
from tcn_model import TCNClassifier
from trading import (
    apply_divergence_filter,
    calculate_performance_metrics,
    simulate_pair_trades,
)
from utils import generate_trading_weeks

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("main_tcn")

# ============================================================================
# SETTINGS
# ============================================================================
TCN_CFG: Dict[str, Any] = {
    "seq_len": 8,
    "pool_h": 0.50,
    "label_mode": "abs",  # "abs" or "rel"
    "val_start": pd.Timestamp("2022-01-01"),  # tuning year starts
    "test_start": pd.Timestamp("2023-01-01"),  # out-of-sample test starts
    "retrain_every": 13,
    "embargo": 1,
    "min_train": 200,
    "channels": 16,
    "dilations": (1, 2, 4),
    "dropout": 0.2,
    "epochs": 30,
    "n_seeds": 3,
    # tuned on VALIDATION only
    "cutoff_grid": [0.50, 0.55, 0.60, 0.65],
    "topk_grid": [1, 3, 5],
    # statistics
    "n_random": 100,
    "boot_block": 5,
    "boot_n": 2000,
}
OUT_DIR = Path(CONFIG["results_dir"]) / "tcn"
MKT = CONFIG["market_index"]
RF_DAILY = (1 + float(CONFIG["risk_free_rate"])) ** (1 / 252) - 1


# ============================================================================
# HELPERS
# ============================================================================
def _np(x) -> np.ndarray:
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def load_best_params(method: str) -> Dict[str, Any]:
    grid = CONFIG["parameter_grids"].get(method, {})
    if not grid:
        return {}
    row = pd.read_csv(
        Path(CONFIG["results_dir"]) / "full_period" / method / "best_case.csv"
    ).iloc[0]
    params: Dict[str, Any] = {}
    for k, spec in grid.items():
        is_int = all(isinstance(spec[s], int) for s in ("min", "max", "step"))
        params[k] = int(row[k]) if is_int else float(row[k])
    return params


def pair_table(cache_data) -> Optional[Dict[Any, np.ndarray]]:
    f = cache_data["features"]
    if not isinstance(f, dict) or not f.get("has_data", False):
        return None
    tl = list(cache_data["token_list"])
    H, dH, dA = (
        _np(f["hxy_matrix"]),
        _np(f["delta_H_matrix"]),
        _np(f["delta_alpha_matrix"]),
    )
    iu = np.triu_indices(len(tl), 1)
    h, dh, da = H[iu], dH[iu], dA[iu]
    ok = np.isfinite(h) & np.isfinite(dh) & np.isfinite(da)
    return {
        tuple(sorted((tl[i], tl[j]))): np.array([a, b, c], dtype=np.float32)
        for i, j, a, b, c in zip(iu[0][ok], iu[1][ok], h[ok], dh[ok], da[ok])
    }


def divergence_candidates(all_data, lb_start, lb_end, tokens, pairs, k, thr):
    idx = all_data[MKT].index
    lookback_dates = idx[(idx >= lb_start) & (idx <= lb_end)]
    if len(lookback_dates) < 2:
        return []
    div_dates = lookback_dates[-(k + 1) :]
    s, e = div_dates[0], div_dates[-1]
    div_price = {}
    for t in tokens:
        if t in all_data:
            d = all_data[t].loc[s:e]
            if len(d) >= 2:
                div_price[t] = d
    valid = [p for p in pairs if p[0] in div_price and p[1] in div_price]
    if not valid:
        return []
    return apply_divergence_filter(valid, div_price, k, thr)


# ============================================================================
# DATASET
# ============================================================================
def build_dataset(all_data, all_dates, weeks, params) -> Dict[str, Any]:
    L = TCN_CFG["seq_len"]
    k = int(params["divergence_lookback"])
    thr = float(params["divergence_threshold"])

    tables, metas = [], []
    for w in weeks:
        try:
            cd = load_features_from_cache(w, "mfdcca")
            tables.append(pair_table(cd))
            metas.append(cd)
        except FileNotFoundError:
            tables.append(None)
            metas.append(None)
    logger.info(
        f"Cache loaded: {sum(t is not None for t in tables)}/{len(weeks)} weeks"
    )

    records: List[Dict[str, Any]] = []
    for t in range(L - 1, len(weeks)):
        if tables[t] is None:
            continue
        seq_tabs = tables[t - L + 1 : t + 1]
        if any(s is None for s in seq_tabs):
            continue

        w = weeks[t]
        tab, cd = tables[t], metas[t]
        pool = [
            p
            for p, v in tab.items()
            if v[0] < TCN_CFG["pool_h"] and all(p in s for s in seq_tabs)
        ]
        if not pool:
            continue

        cands = divergence_candidates(
            all_data,
            cd["lookback_start"],
            cd["lookback_end"],
            cd["token_list"],
            pool,
            k,
            thr,
        )
        if not cands:
            continue

        w_idx = all_dates.searchsorted(w)
        w_end = all_dates[min(w_idx + 5, len(all_dates)) - 1]

        week_recs = []
        for fp in cands:
            p = tuple(sorted(fp["pair"]))
            raw = np.stack([s[p] for s in seq_tabs])
            diff = np.vstack([np.zeros((1, 3), dtype=np.float32), np.diff(raw, axis=0)])
            X = np.hstack([raw, diff]).astype(np.float32)  # (L, 6)

            px = {
                tok: all_data[tok].loc[w:w_end]
                for tok in (fp["long_token"], fp["short_token"])
            }
            res = simulate_pair_trades([fp], px, w, w_end)
            daily = res["Daily_Returns"]
            if not isinstance(daily, pd.Series) or daily.empty:
                continue

            v = tab[p]
            week_recs.append(
                {
                    "t": t,
                    "week": w,
                    "pair": p,
                    "X": X,
                    "ret": float(res["Weekly_Return"]),
                    "daily": daily,
                    "gate": bool(
                        v[0] < params["pair_hxy_threshold"]
                        and v[1] < params["threshold_h"]
                        and v[2] < params["threshold_alpha"]
                    ),
                }
            )

        if not week_recs:
            continue
        med = float(np.median([r["ret"] for r in week_recs]))
        for r in week_recs:
            r["y"] = (
                float(r["ret"] > med)
                if TCN_CFG["label_mode"] == "rel"
                else float(r["ret"] > 0)
            )
        records.extend(week_recs)

    logger.info(f"Dataset: {len(records)} candidate-pair rows")
    return {"records": records}


# ============================================================================
# WALK-FORWARD SCORING (validation + test weeks)
# ============================================================================
def walk_forward_scores(
    records, weeks, score_key: str, get_x: Callable[[Dict[str, Any]], np.ndarray]
) -> None:
    by_t: Dict[int, List[Dict[str, Any]]] = {}
    for r in records:
        by_t.setdefault(r["t"], []).append(r)

    eval_ts = [t for t, w in enumerate(weeks) if w >= TCN_CFG["val_start"]]
    model: Optional[TCNClassifier] = None
    last_fit: Optional[int] = None

    for t in eval_ts:
        if (
            model is None
            or last_fit is None
            or (t - last_fit) >= TCN_CFG["retrain_every"]
        ):
            cutoff = t - 1 - TCN_CFG["embargo"]
            train = [r for r in records if r["t"] <= cutoff]
            y = np.array([r["y"] for r in train]) if train else np.array([])
            if len(train) >= TCN_CFG["min_train"] and 0 < y.sum() < len(y):
                X = np.stack([get_x(r) for r in train])
                model = TCNClassifier(
                    n_features=X.shape[2],
                    channels=TCN_CFG["channels"],
                    dilations=TCN_CFG["dilations"],
                    dropout=TCN_CFG["dropout"],
                    epochs=TCN_CFG["epochs"],
                    n_seeds=TCN_CFG["n_seeds"],
                ).fit(X, y)
                last_fit = t
                logger.info(
                    f"[{score_key}] refit at {weeks[t].date()} | train rows={len(train)}"
                )
            elif model is None:
                continue

        recs = by_t.get(t, [])
        if recs and model is not None:
            probs = model.predict_proba(np.stack([get_x(r) for r in recs]))
            for r, p in zip(recs, probs):
                r[score_key] = float(p)


def auc_score(y: np.ndarray, s: np.ndarray) -> float:
    pos = y == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def report_auc(
    records, key: str, start: pd.Timestamp, end: Optional[pd.Timestamp], label: str
) -> float:
    rows = [
        r
        for r in records
        if key in r and r["week"] >= start and (end is None or r["week"] < end)
    ]
    if not rows:
        return float("nan")
    y = np.array([r["y"] for r in rows])
    s = np.array([r[key] for r in rows])
    a = auc_score(y, s)
    logger.info(f"AUC [{label}] rows={len(rows)} AUC={a:.4f} base_rate={y.mean():.3f}")
    return a


# ============================================================================
# SELECTION + SIMULATION
# ============================================================================
def make_selector(key: str, k: int, cutoff: Optional[float], gate_only: bool):
    def sel(recs):
        c = [r for r in recs if (r["gate"] or not gate_only)]
        if cutoff is not None:
            c = [r for r in c if r.get(key, 0.0) >= cutoff]
        return sorted(c, key=lambda r: r.get(key, 0.0), reverse=True)[:k]

    return sel


def simulate_selection(
    name, selector, records, weeks, all_dates, eval_weeks, verbose: bool = True
) -> Dict[str, Any]:
    by_t: Dict[int, List[Dict[str, Any]]] = {}
    for r in records:
        by_t.setdefault(r["t"], []).append(r)
    pos = {w: i for i, w in enumerate(weeks)}

    weekly_results = []
    for w in eval_weeks:
        idx = all_dates.searchsorted(w)
        wd = all_dates[idx : min(idx + 5, len(all_dates))]
        if len(wd) < 2:
            continue

        recs = [r for r in by_t.get(pos.get(w, -1), []) if "score" in r]
        chosen = selector(recs)

        if chosen:
            daily = pd.concat([r["daily"] for r in chosen], axis=1).mean(axis=1)
            active = {r["pair"] for r in chosen}
        else:
            daily = pd.Series(0.0, index=wd[1:])
            active = set()
        weekly_results.append(
            {"Week_Start": w, "Daily_Returns": daily, "Active_Pairs": active}
        )

    out_dir = OUT_DIR / "temp"
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = calculate_performance_metrics(
        weekly_results_list=weekly_results, result_dir=out_dir, period_name=name
    )
    if verbose:
        logger.info(f"{name}: Sharpe={metrics.get('Sharpe_Ratio', 0):.4f}")
    return metrics


def tune_on_validation(
    key, gate_only, records, weeks, all_dates, val_weeks
) -> Dict[str, Any]:
    """Pick (cutoff, top_k) by VALIDATION Sharpe only."""
    best = {"sharpe": -1e9, "cutoff": 0.5, "k": 3}
    for c in TCN_CFG["cutoff_grid"]:
        for k in TCN_CFG["topk_grid"]:
            m = simulate_selection(
                "val",
                make_selector(key, k, c, gate_only),
                records,
                weeks,
                all_dates,
                val_weeks,
                verbose=False,
            )
            sh = float(m.get("Sharpe_Ratio", 0.0))
            if sh > best["sharpe"]:
                best = {"sharpe": sh, "cutoff": c, "k": k}
    tag = f"{key}{'+gate' if gate_only else ''}"
    logger.info(
        f"Tuned [{tag}] on validation: cutoff={best['cutoff']} top_k={best['k']} (val Sharpe={best['sharpe']:.3f})"
    )
    return best


# ============================================================================
# STATISTICS
# ============================================================================
def _sharpe_rows(a: np.ndarray) -> np.ndarray:
    ex = a - RF_DAILY
    sd = ex.std(axis=-1, ddof=1)
    return np.where(
        sd > 1e-12, ex.mean(axis=-1) / np.where(sd > 1e-12, sd, 1.0) * np.sqrt(252), 0.0
    )


def bootstrap_sharpe_diff(a: pd.Series, b: pd.Series, seed: int = 0) -> Dict[str, any]:
    df = pd.concat([a, b], axis=1, join="inner").dropna()
    A, B = df.iloc[:, 0].to_numpy(), df.iloc[:, 1].to_numpy()
    T, blk, n = len(df), TCN_CFG["boot_block"], TCN_CFG["boot_n"]
    if T < 2 * blk:
        return {
            "diff": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_gt0": float("nan"),
        }
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(T / blk))
    starts = rng.integers(0, T - blk + 1, size=(n, nb))
    idx = (starts[:, :, None] + np.arange(blk)).reshape(n, -1)[:, :T]
    d = _sharpe_rows(A[idx]) - _sharpe_rows(B[idx])
    return {
        "diff": float(_sharpe_rows(A) - _sharpe_rows(B)),
        "ci_low": float(np.percentile(d, 2.5)),
        "ci_high": float(np.percentile(d, 97.5)),
        "p_gt0": float((d > 0).mean()),
    }


# ============================================================================
# MAIN
# ============================================================================
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_data = load_all_token_data_cached(
        start_date=CONFIG["data_loading_start"],
        end_date=CONFIG["data_loading_end"],
        market_index=MKT,
    )
    all_dates = pd.DatetimeIndex(all_data[MKT].index)
    weeks = list(
        generate_trading_weeks(
            all_dates, CONFIG["full_period_start"], CONFIG["full_period_end"]
        )
    )
    val_weeks = [w for w in weeks if TCN_CFG["val_start"] <= w < TCN_CFG["test_start"]]
    test_weeks = [w for w in weeks if w >= TCN_CFG["test_start"]]

    params = load_best_params("mfdcca")
    logger.info(f"MFDCCA params from main.py: {params}")

    ds_file = OUT_DIR / f"dataset_L{TCN_CFG['seq_len']}_{TCN_CFG['label_mode']}.pkl"
    if ds_file.exists():
        with open(ds_file, "rb") as fh:
            records = pickle.load(fh)["records"]
        logger.info(f"Loaded dataset {ds_file.name}: {len(records)} rows")
    else:
        ds = build_dataset(all_data, all_dates, weeks, params)
        with open(ds_file, "wb") as fh:
            pickle.dump(ds, fh)
        records = ds["records"]

    # ---- walk-forward scores: temporal TCN and static (current-week-only) ablation ----
    walk_forward_scores(records, weeks, "score", lambda r: r["X"])
    walk_forward_scores(records, weeks, "score_static", lambda r: r["X"][-1:, :3])

    if not any("score" in r for r in records):
        logger.error("No scored rows. Check cache / val_start / min_train.")
        return

    auc_rows = {
        "AUC_valid_TCN": report_auc(
            records,
            "score",
            TCN_CFG["val_start"],
            TCN_CFG["test_start"],
            "VALID temporal",
        ),
        "AUC_test_TCN": report_auc(
            records, "score", TCN_CFG["test_start"], None, "TEST temporal"
        ),
        "AUC_test_STATIC": report_auc(
            records, "score_static", TCN_CFG["test_start"], None, "TEST static"
        ),
    }

    # ---- tune cutoff / top-K on VALIDATION only ----
    tuned = {
        "TCN_POOL": tune_on_validation(
            "score", False, records, weeks, all_dates, val_weeks
        ),
        "TCN_GATE_FILTER": tune_on_validation(
            "score", True, records, weeks, all_dates, val_weeks
        ),
        "TCN_STATIC_POOL": tune_on_validation(
            "score_static", False, records, weeks, all_dates, val_weeks
        ),
    }
    pd.DataFrame(tuned).T.to_csv(OUT_DIR / "tuned_on_validation.csv")

    results: Dict[str, Dict[str, Any]] = {}

    # ---- published baselines on the TEST window ----
    for method in [
        "btc",
        "index",
        "pearson",
        "cointegration",
        "dcca",
        "mfdcca_raw",
        "mfdcca",
    ]:
        try:
            res = run_full_period_evaluation(
                method=method,
                params=load_best_params(method),
                start_date=TCN_CFG["test_start"],
                end_date=CONFIG["full_period_end"],
                use_cache=True,
                return_weekly_data=False,
            )
            results["ORIG_" + method.upper()] = (
                res[0] if isinstance(res, tuple) else res
            )
        except Exception as e:
            logger.warning(f"Baseline {method} skipped: {e}")

    # ---- TCN variants on the TEST window (parameters fixed from validation) ----
    for name, gate_only, key in [
        ("TCN_POOL", False, "score"),
        ("TCN_GATE_FILTER", True, "score"),
        ("TCN_STATIC_POOL", False, "score_static"),
    ]:
        t = tuned[name]
        results[name] = simulate_selection(
            name,
            make_selector(key, t["k"], t["cutoff"], gate_only),
            records,
            weeks,
            all_dates,
            test_weeks,
        )

    # ---- random floor: average over many draws, same top-K as TCN_POOL ----
    k_rand = tuned["TCN_POOL"]["k"]
    rand_sharpes, rand_metrics = [], []
    for seed in range(TCN_CFG["n_random"]):
        rng = np.random.default_rng(seed)

        def rand_sel(recs, rng=rng):
            if not recs:
                return []
            return [
                recs[i]
                for i in rng.choice(
                    len(recs), size=min(k_rand, len(recs)), replace=False
                )
            ]

        m = simulate_selection(
            "rand", rand_sel, records, weeks, all_dates, test_weeks, verbose=False
        )
        rand_sharpes.append(float(m.get("Sharpe_Ratio", 0.0)))
        rand_metrics.append(m)

    keep = [
        "Mean_Return",
        "Std_Dev",
        "Sharpe_Ratio",
        "Sortino_Ratio",
        "Max_Drawdown_%",
        "Profit_Factor",
        "Win_Rate_%",
        "Annualized_Turnover_%",
        "Gross_Profit",
        "Gross_Loss",
    ]
    results["RANDOM_POOL_AVG"] = {
        c: float(np.nanmean([m.get(c, np.nan) for m in rand_metrics])) for c in keep
    }
    rs = np.array(rand_sharpes)
    logger.info(
        f"Random top-{k_rand} Sharpe over {len(rs)} draws: mean={rs.mean():.3f} std={rs.std():.3f} "
        f"| TCN_POOL percentile={(rs < results['TCN_POOL']['Sharpe_Ratio']).mean() * 100:.0f}%"
    )

    # engine check: paper thresholds, no TCN
    results["THRESHOLD_GATE_ALL (engine check)"] = simulate_selection(
        "gate_all",
        lambda recs: [r for r in recs if r["gate"]],
        records,
        weeks,
        all_dates,
        test_weeks,
    )

    # ---- save main table ----
    table = pd.DataFrame(
        {n: {c: m.get(c, np.nan) for c in keep} for n, m in results.items()}
    )
    table.to_csv(OUT_DIR / "tcn_comparison_test_window.csv")
    for n, m in results.items():
        d = m.get("Daily_Return_Series")
        if isinstance(d, pd.Series) and not d.empty:
            d.rename("daily_return").to_csv(
                OUT_DIR / f"daily_{n.split(' ')[0].lower()}.csv"
            )

    # ---- bootstrap CI on Sharpe differences ----
    boot_rows = []
    for a_name in ["TCN_POOL", "TCN_GATE_FILTER", "TCN_STATIC_POOL"]:
        for b_name in ["ORIG_MFDCCA", "ORIG_BTC", "TCN_STATIC_POOL"]:
            if a_name == b_name:
                continue
            a = results.get(a_name, {}).get("Daily_Return_Series")
            b = results.get(b_name, {}).get("Daily_Return_Series")
            if isinstance(a, pd.Series) and isinstance(b, pd.Series):
                r = bootstrap_sharpe_diff(a, b)
                r.update({"A": a_name, "B": b_name})
                boot_rows.append(r)
    boot = pd.DataFrame(boot_rows)
    if not boot.empty:
        boot = boot[["A", "B", "diff", "ci_low", "ci_high", "p_gt0"]]
        boot.to_csv(OUT_DIR / "bootstrap_sharpe_diff.csv", index=False)

    pd.Series(auc_rows).to_csv(OUT_DIR / "auc_summary.csv", header=["AUC"])

    logger.info("\n" + table.round(4).to_string())
    if not boot.empty:
        logger.info(
            "\nSharpe difference A - B (block bootstrap 95% CI):\n"
            + boot.round(3).to_string(index=False)
        )
    logger.info(f"Saved to {OUT_DIR}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.error("Fatal error", exc_info=True)
        sys.exit(1)
