"""Walk-forward test: forecast each year with models trained only on earlier years.

    python backtest.py                    # last 3 calendar years in the data
    python backtest.py --years 2019 2023

Ratings are always computed in date order, so a match never sees its own or any
later result. The blend weight is tuned inside each training period.
"""
import argparse

import numpy as np

from predictor.data import load_matches
from predictor.features import build_table
from predictor.models import MLModel, RatingsModel, blend, metrics, recency_weights, tune_weight
from predictor.service import MIN_GAMES, TRAIN_FROM


def rps(p: np.ndarray, y: np.ndarray) -> float:
    """Ranked probability score for the ordered outcomes home / draw / away."""
    gap = np.cumsum(p, axis=1) - np.cumsum(np.eye(3)[y], axis=1)
    return float((gap[:, :2] ** 2).sum(axis=1).mean() / 2)


def fit(t):
    w = recency_weights(t["date"])
    return RatingsModel().fit(t, w), MLModel().fit(t, w)


def main() -> None:
    matches, is_demo = load_matches()
    last_year = matches["date"].max().year
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs=2, default=[last_year - 2, last_year],
                    metavar=("FIRST", "LAST"))
    args = ap.parse_args()
    if is_demo:
        print("*** DEMO DATA: these scores say nothing about real football. ***")
    table, _ = build_table(matches)
    usable = table[(table.n_h >= MIN_GAMES) & (table.n_a >= MIN_GAMES)
                   & (table.date >= TRAIN_FROM)].reset_index(drop=True)

    probs, truth = [], []
    print(f"{'year':<8}{'matches':>9}{'accuracy':>10}{'log loss':>10}{'brier':>9}{'rps':>9}")

    def show(label, p, y):
        m = metrics(p, y)
        print(f"{label:<8}{m['n']:>9}{m['accuracy']:>10.3f}{m['log_loss']:>10.4f}"
              f"{m['brier']:>9.4f}{rps(p, y):>9.4f}")

    for year in range(args.years[0], args.years[1] + 1):
        past = usable[usable.date.dt.year < year].reset_index(drop=True)
        test = usable[usable.date.dt.year == year]
        if len(past) < 500 or test.empty:
            print(f"{year:<8}skipped (not enough data)")
            continue
        split = int(len(past) * 0.85)
        r, m = fit(past.iloc[:split])
        val = past.iloc[split:]
        weight = tune_weight(r.predict_proba(val), m.predict_proba(val), val["y"].to_numpy())
        r, m = fit(past)
        p = blend(r.predict_proba(test), m.predict_proba(test), weight)
        y = test["y"].to_numpy()
        show(year, p, y)
        probs.append(p)
        truth.append(y)
    if probs:
        show("ALL", np.vstack(probs), np.concatenate(truth))


if __name__ == "__main__":
    main()
