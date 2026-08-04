#!/usr/bin/env python3
"""
temporal_analysis.py — Temporal clustering and burst detection for fake reviews.

A spike of reviews for the same product in a short window — especially with
high fake-text scores — is one of the strongest real-world signals of review
fraud. This module detects:

  1. Review bursts   — unusual volume spikes per product per day/week
  2. Coordinated reviewers — multiple reviewers posting within minutes of each other
  3. Temporal anomaly score — per-review risk boost based on when it was posted

Usage (standalone):
    python src/temporal_analysis.py --csv data/reviews_sample.csv

Usage (from code):
    from temporal_analysis import TemporalAnalyzer
    analyzer = TemporalAnalyzer(df)
    report   = analyzer.product_report("B001234")
    df_flagged = analyzer.flagged_reviews(threshold=0.5)
"""

from __future__ import annotations

import argparse
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# Burst = more than this many reviews for one product within a window
BURST_WINDOW_HOURS = 24
BURST_THRESHOLD    = 3       # reviews in the window to count as a burst
COORDINATION_MINUTES = 30   # two reviewers within N minutes = coordinated


class TemporalAnalyzer:
    """
    Detects burst and coordination patterns across a review dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Required columns: text, label.
        Recommended: product_id, reviewer_id, date.
    """

    def __init__(self, df: pd.DataFrame):
        self._df = self._prepare(df.copy())
        self._burst_map        = {}  # product_id → list of burst windows
        self._coord_pairs      = []  # list of coordinated (reviewer_a, reviewer_b) pairs
        self._review_anomaly   = {}  # review index → temporal anomaly score (0-1)
        self._run()

    # ── data prep ─────────────────────────────────────────────────────────
    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        df.columns = [c.strip().lower() for c in df.columns]

        if "product_id" not in df.columns:
            # Assign synthetic product IDs (small set so we see patterns)
            rng = np.random.default_rng(42)
            df["product_id"] = rng.choice(
                [f"PROD_{i:03d}" for i in range(max(1, len(df) // 8))],
                size=len(df),
            )

        if "reviewer_id" not in df.columns:
            df["reviewer_id"] = (df.index // 3).astype(str).apply(lambda x: f"reviewer_{x}")

        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
        else:
            # Synthetic: most reviews spread normally, inject 2-3 burst clusters
            rng = np.random.default_rng(7)
            base = datetime(2024, 1, 1)
            dates = []
            products = df["product_id"].unique()
            date_lookup = {}
            for i, pid in enumerate(products):
                mask = df["product_id"] == pid
                count = mask.sum()
                # 30% chance of a burst cluster in this product
                if rng.random() < 0.3 and count >= 3:
                    burst_start = base + timedelta(days=int(rng.integers(5, 55)))
                    burst_count = min(rng.integers(3, 6), count)
                    burst_dates = [burst_start + timedelta(minutes=int(m))
                                   for m in rng.integers(0, 120, burst_count)]
                    normal_dates = [base + timedelta(days=int(d))
                                    for d in rng.integers(0, 60, count - burst_count)]
                    date_lookup[pid] = burst_dates + normal_dates
                else:
                    date_lookup[pid] = [base + timedelta(days=int(d))
                                        for d in rng.integers(0, 60, count)]
            for pid, mask in [(p, df["product_id"] == p) for p in products]:
                idx = df[mask].index.tolist()
                for j, i in enumerate(idx):
                    dates.append((i, date_lookup[pid][j]))
            dates.sort()
            df["date"] = [d for _, d in sorted(dates, key=lambda x: x[0])]

        if "rating" not in df.columns:
            label_map = {"FAKE": 1, "fake": 1, "REAL": 0, "real": 0, "1": 1, "0": 0, 1: 1, 0: 0}
            if "label" in df.columns:
                df["rating"] = df["label"].map(label_map).apply(
                    lambda x: 5 if x == 1 else np.random.choice([3, 4])
                )
            else:
                df["rating"] = 4

        if "fake_prob" not in df.columns:
            rng = np.random.default_rng(0)
            if "label" in df.columns:
                label_map = {"FAKE": 1, "fake": 1, "REAL": 0, "real": 0, "1": 1, "0": 0, 1: 1, 0: 0}
                labels = df["label"].map(label_map).fillna(0)
                df["fake_prob"] = (labels * 0.6 + rng.uniform(0, 0.35, len(df))).clip(0, 1)
            else:
                df["fake_prob"] = rng.uniform(0.1, 0.9, len(df))

        df = df.reset_index(drop=True)
        return df

    # ── analysis ──────────────────────────────────────────────────────────
    def _run(self) -> None:
        self._detect_bursts()
        self._detect_coordination()
        self._compute_anomaly_scores()

    def _detect_bursts(self) -> None:
        for pid, grp in self._df.groupby("product_id"):
            grp_sorted = grp.sort_values("date")
            dates      = grp_sorted["date"].dropna().tolist()
            if len(dates) < 2:
                continue
            bursts = []
            window_start = dates[0]
            window_count = 1
            window_indices = [grp_sorted.index[0]]
            for i in range(1, len(dates)):
                delta_h = (dates[i] - window_start).total_seconds() / 3600
                if delta_h <= BURST_WINDOW_HOURS:
                    window_count += 1
                    window_indices.append(grp_sorted.index[i])
                else:
                    if window_count >= BURST_THRESHOLD:
                        bursts.append({
                            "window_start": window_start,
                            "window_end":   dates[i - 1],
                            "count":        window_count,
                            "review_indices": window_indices[:],
                            "avg_fake_prob": float(
                                self._df.loc[window_indices, "fake_prob"].mean()
                            ),
                        })
                    window_start   = dates[i]
                    window_count   = 1
                    window_indices = [grp_sorted.index[i]]

            if window_count >= BURST_THRESHOLD:
                bursts.append({
                    "window_start": window_start,
                    "window_end":   dates[-1],
                    "count":        window_count,
                    "review_indices": window_indices,
                    "avg_fake_prob": float(
                        self._df.loc[window_indices, "fake_prob"].mean()
                    ),
                })
            if bursts:
                self._burst_map[pid] = bursts

    def _detect_coordination(self) -> None:
        for pid, grp in self._df.groupby("product_id"):
            grp_sorted = grp.sort_values("date").reset_index()
            for i in range(len(grp_sorted) - 1):
                for j in range(i + 1, len(grp_sorted)):
                    delta_m = (grp_sorted.loc[j, "date"] - grp_sorted.loc[i, "date"]).total_seconds() / 60
                    if delta_m > COORDINATION_MINUTES:
                        break
                    ra = grp_sorted.loc[i, "reviewer_id"]
                    rb = grp_sorted.loc[j, "reviewer_id"]
                    if ra != rb:
                        self._coord_pairs.append({
                            "product_id":  pid,
                            "reviewer_a":  ra,
                            "reviewer_b":  rb,
                            "delta_minutes": round(delta_m, 1),
                            "index_a":     int(grp_sorted.loc[i, "index"]),
                            "index_b":     int(grp_sorted.loc[j, "index"]),
                        })

    def _compute_anomaly_scores(self) -> None:
        # Mark reviews that are inside a burst window
        burst_indices = set()
        for bursts in self._burst_map.values():
            for b in bursts:
                burst_indices.update(b["review_indices"])

        coord_indices = set()
        for pair in self._coord_pairs:
            coord_indices.add(pair["index_a"])
            coord_indices.add(pair["index_b"])

        for idx in self._df.index:
            base_score = float(self._df.loc[idx, "fake_prob"]) * 0.5
            if idx in burst_indices:
                base_score += 0.30
            if idx in coord_indices:
                base_score += 0.20
            self._review_anomaly[idx] = min(base_score, 1.0)

        self._df["temporal_anomaly_score"] = [
            self._review_anomaly[i] for i in self._df.index
        ]

    # ── public API ───────────────────────────────────────────────────────
    def burst_summary(self) -> pd.DataFrame:
        rows = []
        for pid, bursts in self._burst_map.items():
            for b in bursts:
                rows.append({
                    "product_id":   pid,
                    "window_start": b["window_start"],
                    "window_end":   b["window_end"],
                    "review_count": b["count"],
                    "avg_fake_prob": round(b["avg_fake_prob"], 3),
                })
        return pd.DataFrame(rows) if rows else pd.DataFrame()

    def product_report(self, product_id: str) -> str:
        bursts = self._burst_map.get(product_id, [])
        revs   = self._df[self._df["product_id"] == product_id]
        lines  = [
            f"Product:       {product_id}",
            f"Total reviews: {len(revs)}",
            f"Burst windows: {len(bursts)}",
            "",
        ]
        if bursts:
            lines.append("Burst windows:")
            for b in bursts:
                lines.append(
                    f"  {b['window_start'].strftime('%Y-%m-%d %H:%M')} → "
                    f"{b['window_end'].strftime('%Y-%m-%d %H:%M')}  "
                    f"({b['count']} reviews, avg fake prob {b['avg_fake_prob']:.1%})"
                )
        else:
            lines.append("  No burst windows detected.")

        coord = [p for p in self._coord_pairs if p["product_id"] == product_id]
        lines += ["", f"Coordinated pairs: {len(coord)}"]
        for p in coord[:5]:
            lines.append(
                f"  {p['reviewer_a']} ↔ {p['reviewer_b']}  "
                f"(Δ {p['delta_minutes']} min)"
            )
        return "\n".join(lines)

    def flagged_reviews(self, threshold: float = 0.5) -> pd.DataFrame:
        return self._df[self._df["temporal_anomaly_score"] >= threshold].copy()

    def enriched_df(self) -> pd.DataFrame:
        return self._df.copy()

    def coordination_pairs(self) -> list[dict]:
        return self._coord_pairs

    def global_stats(self) -> dict:
        return {
            "total_reviews":          len(self._df),
            "products_with_bursts":   len(self._burst_map),
            "total_burst_windows":    sum(len(v) for v in self._burst_map.values()),
            "coordinated_pairs":      len(self._coord_pairs),
            "high_anomaly_reviews":   int((self._df["temporal_anomaly_score"] >= 0.5).sum()),
        }


# ── CLI ───────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description="Temporal burst and coordination analysis.")
    ap.add_argument("--csv",  default="data/reviews_sample.csv")
    ap.add_argument("--out",  default="outputs/temporal_flags.csv")
    args = ap.parse_args()

    df       = pd.read_csv(args.csv)
    analyzer = TemporalAnalyzer(df)
    stats    = analyzer.global_stats()

    print("Global stats:")
    for k, v in stats.items():
        print(f"  {k:<30} {v}")

    burst_df = analyzer.burst_summary()
    if not burst_df.empty:
        print(f"\nTop burst windows:\n{burst_df.head(10).to_string(index=False)}")

    flagged  = analyzer.flagged_reviews(threshold=0.5)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flagged.to_csv(out_path, index=False)
    print(f"\nFlagged reviews saved → {out_path}  ({len(flagged)} rows)")

    # Show a sample product report
    if analyzer.burst_summary().shape[0] > 0:
        sample_pid = analyzer.burst_summary().iloc[0]["product_id"]
        print("\n" + "─" * 50)
        print(analyzer.product_report(sample_pid))


if __name__ == "__main__":
    main()
