"""Old versus new prediction models on exactly the same CLUB matches.

    python club_test.py --old-dir PATH_TO_OLD_CODE

Each year is forecast by models trained only on earlier years (the blend weight is
tuned inside that training period). Only league matches that both versions can
predict are scored. Each version runs in its own process so their code never mixes.
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
KEY = ["date", "home_team", "away_team", "tournament", "y"]
OLD_FIRST_YEAR = 2012   # the old downloader kept matches from 2012 onwards


def predict(code_dir: str, data: str, out: str, years: list[int]) -> None:
    """Walk-forward predictions using the code found in `code_dir`."""
    sys.path[0] = str(Path(code_dir).resolve())
    from predictor import service
    from predictor.data import normalise
    from predictor.features import build_table
    from predictor.models import MLModel, RatingsModel, blend, recency_weights, tune_weight

    table, _ = build_table(normalise(pd.read_csv(data, low_memory=False)))
    table = table[(table.n_h >= service.MIN_GAMES) & (table.n_a >= service.MIN_GAMES)]
    if hasattr(service, "TRAIN_FROM"):
        table = table[table.date >= service.TRAIN_FROM]
    table = table.reset_index(drop=True)

    def fit(t):
        w = recency_weights(t["date"])
        return RatingsModel().fit(t, w), MLModel().fit(t, w)

    frames = []
    for year in years:
        past = table[table.date.dt.year < year].reset_index(drop=True)
        test = table[(table.date.dt.year == year)]
        if len(past) < 500 or test.empty:
            continue
        split = int(len(past) * 0.85)
        ratings, ml = fit(past.iloc[:split])
        val = past.iloc[split:]
        weight = tune_weight(ratings.predict_proba(val), ml.predict_proba(val), val["y"].to_numpy())
        ratings, ml = fit(past)
        p = blend(ratings.predict_proba(test), ml.predict_proba(test), weight)
        # the tournament column is not part of the feature table, so key on teams + date
        part = test[["date", "home_team", "away_team", "y"]].copy()
        part[["p0", "p1", "p2"]] = p
        frames.append(part)
        print(f"  {year}: {len(test)} matches, machine-learning weight {weight:.2f}", flush=True)
    pd.concat(frames).to_csv(out, index=False)


def per_match(p: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    truth = np.eye(3)[y]
    gap = (np.cumsum(p, axis=1) - np.cumsum(truth, axis=1))[:, :2]
    return {"accuracy": (p.argmax(axis=1) == y).astype(float),
            "log_loss": -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1)),
            "brier": ((p - truth) ** 2).sum(axis=1), "rps": (gap ** 2).sum(axis=1) / 2}


def gain_interval(gain: np.ndarray, days: np.ndarray, draws: int = 2000) -> tuple[float, float]:
    """95% bootstrap interval for the mean gain, resampling whole match days."""
    by_day = pd.DataFrame({"day": days, "gain": gain}).groupby("day")["gain"].agg(["sum", "size"])
    total, count = by_day["sum"].to_numpy(), by_day["size"].to_numpy()
    rng = np.random.default_rng(0)
    means = []
    for _ in range(draws):
        pick = rng.integers(0, len(total), len(total))
        means.append(total[pick].sum() / count[pick].sum())
    return tuple(np.percentile(means, [2.5, 97.5]))


def report(m: pd.DataFrame) -> str:
    y = m["y"].to_numpy().astype(int)
    old, new = (per_match(m[[f"p{i}_{v}" for i in range(3)]].to_numpy(), y) for v in ("old", "new"))
    lines = ["## Club accuracy test: old model vs new model", "",
             f"{len(m):,} league matches, {m.date.min()} to {m.date.max()}, scored by both versions.", "",
             "| Measure | Old | New | Better |", "|---|---|---|---|"]
    for name, higher in (("accuracy", True), ("log_loss", False), ("brier", False), ("rps", False)):
        a, b = old[name].mean(), new[name].mean()
        better = "Tie" if a == b else "New" if (b > a) == higher else "Old"
        lines.append(f"| {name} | {a:.4f} | {b:.4f} | {better} |")

    gain = old["log_loss"] - new["log_loss"]     # positive means the new model is better
    low, high = gain_interval(gain, m["date"].to_numpy())
    verdict = ("**NEW model is better** on log loss." if low > 0 else
               "**OLD model is better** on log loss." if high < 0 else
               "**No clear difference** on log loss: the interval includes zero.")
    lines += ["", f"Log-loss gain of new over old: {gain.mean():+.4f} "
                  f"(95% interval {low:+.4f} to {high:+.4f}). {verdict}",
              "Accuracy: higher is better. All other measures: lower is better."]

    for title, groups in (("By year", m["date"].str[:4]), ("By league", m["tournament"])):
        lines += ["", f"### {title} (log loss)", "", "| Group | Matches | Old | New | Better |",
                  "|---|---|---|---|---|"]
        for group in sorted(groups.unique()):
            at = (groups == group).to_numpy()
            a, b = old["log_loss"][at].mean(), new["log_loss"][at].mean()
            lines.append(f"| {group} | {at.sum()} | {a:.4f} | {b:.4f} | {'New' if b < a else 'Old' if a < b else 'Tie'} |")
    lines += ["", "Single leagues and years are noisier than the total."]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-dir", help="folder holding the old version of the code")
    ap.add_argument("--data", default=str(ROOT / "data" / "matches.csv"))
    ap.add_argument("--years", type=int, nargs="+")
    ap.add_argument("--predict", nargs=3, metavar=("CODE_DIR", "DATA", "OUT"), help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.predict:
        predict(*args.predict, args.years)
        return
    if not args.old_dir:
        ap.error("--old-dir is required")

    matches = pd.read_csv(args.data, low_memory=False)
    league = matches[matches["tournament"].astype(str).str.startswith("League ")]
    if league.empty:
        sys.exit("No club matches in the data. Run fetch_data.py and check the club download.")
    last = int(str(matches["date"].max())[:4])
    years = args.years or [last - 2, last - 1, last]

    with tempfile.TemporaryDirectory() as tmp:
        old_data = os.path.join(tmp, "old_matches.csv")
        matches[matches["date"].astype(str) >= str(OLD_FIRST_YEAR)].to_csv(old_data, index=False)
        results = {}
        for name, code, data in (("old", args.old_dir, old_data), ("new", str(ROOT), args.data)):
            print(f"Testing the {name} model...", flush=True)
            out = os.path.join(tmp, f"{name}.csv")
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--predict", code, data, out,
                            "--years", *map(str, years)], check=True)
            results[name] = pd.read_csv(out)

    on = ["date", "home_team", "away_team", "y"]
    both = results["old"].merge(results["new"], on=on, suffixes=("_old", "_new"))
    names = league[["date", "home_team", "away_team", "tournament"]].copy()
    names["date"] = names["date"].astype(str).str[:10]
    both = both.merge(names.drop_duplicates(on[:3]), on=on[:3])     # keeps club matches only
    if both.empty:
        sys.exit("No club matches could be scored.")
    text = report(both[KEY + [c for c in both.columns if c.startswith("p")]])
    print("\n" + text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
