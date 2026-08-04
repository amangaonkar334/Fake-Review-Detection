#!/usr/bin/env python3
"""
reviewer_behavior.py — Reviewer-level behavioral signal extraction.

Text-only models like the base pipeline miss the biggest real-world signals:
patterns *across* a reviewer's history. This module computes reviewer-level
features that feed into an ensemble risk score alongside the text score.

Expected CSV columns (all optional except reviewer_id + text + label):
    reviewer_id, text, label, rating, date, verified_purchase

Usage (standalone):
    python src/reviewer_behavior.py --csv data/reviews_sample.csv

Usage (from code):
    from reviewer_behavior import ReviewerProfiler
    profiler = ReviewerProfiler(df)
    profile  = profiler.get_profile("reviewer_42")
    risk     = profiler.risk_score("reviewer_42")
    report   = profiler.full_report("reviewer_42")
"""

from __future__ import annotations

import argparse
import json
import warnings
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# Signal weights (tuned heuristically; replace with trained LR if you have
# labelled reviewer-level ground truth)
# ─────────────────────────────────────────────────────────────────────────────
SIGNAL_WEIGHTS = {
    "burst_ratio":             0.30,   # reviews clustered in short time window
    "five_star_ratio":         0.20,   # % reviews that are 5-star
    "avg_text_fake_prob":      0.25,   # mean text-model fake probability
    "extreme_rating_ratio":    0.10,   # % reviews that are 1 or 5 star only
    "review_freq_per_day":     0.10,   # normalised daily review rate
    "unverified_ratio":        0.05,   # % unverified purchases
}

# A reviewer with fewer reviews than this gets a dampened score
MIN_REVIEWS_FOR_CONFIDENCE = 3


class ReviewerProfiler:
    """
    Builds per-reviewer behavioral profiles from a DataFrame of reviews.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain at least: reviewer_id, text, label.
        Optional: rating (1-5), date (parseable string), verified_purchase (bool/0/1).
    text_pipe : optional sklearn Pipeline
        If provided, fake probabilities are computed per review.
        If None, a random-but-seeded mock probability is used (demo mode).
    """

    def __init__(self, df: pd.DataFrame, text_pipe=None):
        self.text_pipe = text_pipe
        self._df       = self._prepare(df.copy())
        self._profiles = {}
        self._build_all()

    # ── data preparation ────────────────────────────────────────────────────
    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        # Normalise column names
        df.columns = [c.strip().lower() for c in df.columns]

        if "reviewer_id" not in df.columns:
            # Fall back: assign a synthetic reviewer_id based on index buckets
            df["reviewer_id"] = (df.index // 3).astype(str).apply(lambda x: f"reviewer_{x}")

        # Date
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
        else:
            # Spread synthetic dates over 60 days for demo purposes
            rng = np.random.default_rng(42)
            base = datetime(2024, 1, 1)
            df["date"] = [base + timedelta(days=int(d)) for d in rng.integers(0, 60, len(df))]

        # Rating
        if "rating" not in df.columns:
            # Infer from label if available
            if "label" in df.columns:
                label_map = {"FAKE": 1, "fake": 1, "REAL": 0, "real": 0, "1": 1, "0": 0, 1: 1, 0: 0}
                df["rating"] = df["label"].map(label_map).apply(
                    lambda x: 5 if x == 1 else np.random.choice([3, 4], p=[0.4, 0.6])
                )
            else:
                df["rating"] = 4

        # Verified purchase
        if "verified_purchase" not in df.columns:
            df["verified_purchase"] = 1

        # Fake probability (text model or mock)
        if "fake_prob" not in df.columns:
            if self.text_pipe is not None:
                from clean_text import clean_text
                from features import extract_numeric_features
                rows = []
                for t in df["text"].astype(str):
                    cleaned = clean_text(t)
                    base_df = pd.DataFrame([{"text": t, "text_clean": cleaned}])
                    num_df  = extract_numeric_features([t])
                    X = pd.concat([base_df, num_df], axis=1)
                    rows.append(float(self.text_pipe.predict_proba(X)[0, 1]))
                df["fake_prob"] = rows
            else:
                # Demo mode: derive a plausible mock from label
                rng = np.random.default_rng(0)
                if "label" in df.columns:
                    label_map = {"FAKE": 1, "fake": 1, "REAL": 0, "real": 0, "1": 1, "0": 0, 1: 1, 0: 0}
                    labels = df["label"].map(label_map).fillna(0)
                    df["fake_prob"] = labels * 0.6 + rng.uniform(0, 0.35, len(df))
                else:
                    df["fake_prob"] = rng.uniform(0.1, 0.9, len(df))

        df["fake_prob"] = df["fake_prob"].clip(0, 1)
        return df

    # ── profile builder ─────────────────────────────────────────────────────
    def _build_all(self) -> None:
        for rid, grp in self._df.groupby("reviewer_id"):
            self._profiles[rid] = self._compute_profile(rid, grp)

    def _compute_profile(self, reviewer_id: str, grp: pd.DataFrame) -> dict:
        n = len(grp)
        grp_sorted = grp.sort_values("date")

        # ── burst ratio ─────────────────────────────────────────────────────
        # Fraction of reviews that arrived within a 24-hour burst window
        burst_ratio = 0.0
        if n >= 2:
            dates = grp_sorted["date"].dropna()
            if len(dates) >= 2:
                diffs = dates.diff().dt.total_seconds().dropna()
                burst_count = (diffs < 86400).sum()  # within 24 h of previous
                burst_ratio = burst_count / (len(dates) - 1)

        # ── star distribution ────────────────────────────────────────────────
        ratings          = grp["rating"].dropna()
        five_star_ratio  = float((ratings == 5).mean()) if len(ratings) else 0.5
        extreme_ratio    = float(((ratings == 1) | (ratings == 5)).mean()) if len(ratings) else 0.5

        # ── text-model signal ────────────────────────────────────────────────
        avg_fake_prob = float(grp["fake_prob"].mean())

        # ── review frequency ─────────────────────────────────────────────────
        review_freq = 0.0
        if n >= 2:
            dates = grp_sorted["date"].dropna()
            if len(dates) >= 2:
                span_days = max((dates.max() - dates.min()).days, 1)
                review_freq = min(n / span_days / 5, 1.0)  # normalised; cap at 1

        # ── unverified ratio ─────────────────────────────────────────────────
        unverified_ratio = 1.0 - float(grp["verified_purchase"].clip(0, 1).mean())

        # ── confidence (dampens score for reviewers with few reviews) ────────
        confidence = min(n / MIN_REVIEWS_FOR_CONFIDENCE, 1.0)

        signals = {
            "burst_ratio":          burst_ratio,
            "five_star_ratio":      five_star_ratio,
            "avg_text_fake_prob":   avg_fake_prob,
            "extreme_rating_ratio": extreme_ratio,
            "review_freq_per_day":  review_freq,
            "unverified_ratio":     unverified_ratio,
        }

        raw_score = sum(
            SIGNAL_WEIGHTS[k] * v for k, v in signals.items()
        )
        risk_score = float(np.clip(raw_score * confidence, 0, 1))

        return {
            "reviewer_id":    reviewer_id,
            "review_count":   n,
            "confidence":     round(confidence, 2),
            "signals":        {k: round(v, 3) for k, v in signals.items()},
            "risk_score":     round(risk_score, 3),
            "risk_label":     "HIGH" if risk_score >= 0.6 else ("MEDIUM" if risk_score >= 0.35 else "LOW"),
            "avg_rating":     round(float(grp["rating"].mean()), 2) if "rating" in grp else None,
            "date_range":     {
                "first": str(grp["date"].min().date()) if pd.notna(grp["date"].min()) else None,
                "last":  str(grp["date"].max().date()) if pd.notna(grp["date"].max()) else None,
            },
        }

    # ── public API ───────────────────────────────────────────────────────────
    def get_profile(self, reviewer_id: str) -> Optional[dict]:
        return self._profiles.get(reviewer_id)

    def risk_score(self, reviewer_id: str) -> float:
        p = self._profiles.get(reviewer_id)
        return p["risk_score"] if p else 0.0

    def all_profiles(self) -> list[dict]:
        return list(self._profiles.values())

    def high_risk_reviewers(self, threshold: float = 0.6) -> list[dict]:
        return [p for p in self._profiles.values() if p["risk_score"] >= threshold]

    def full_report(self, reviewer_id: str) -> str:
        p = self.get_profile(reviewer_id)
        if not p:
            return f"No profile found for '{reviewer_id}'."
        lines = [
            f"Reviewer:    {p['reviewer_id']}",
            f"Reviews:     {p['review_count']}  (confidence: {p['confidence']:.0%})",
            f"Risk score:  {p['risk_score']:.3f}  [{p['risk_label']}]",
            f"Date range:  {p['date_range']['first']} → {p['date_range']['last']}",
            "",
            "Signal breakdown:",
        ]
        for sig, val in p["signals"].items():
            bar   = "█" * int(val * 20) + "░" * (20 - int(val * 20))
            lines.append(f"  {sig:<28} {bar}  {val:.3f}")
        return "\n".join(lines)

    def summary_dataframe(self) -> pd.DataFrame:
        rows = []
        for p in self._profiles.values():
            row = {"reviewer_id": p["reviewer_id"], "risk_score": p["risk_score"],
                   "risk_label": p["risk_label"], "review_count": p["review_count"]}
            row.update(p["signals"])
            rows.append(row)
        return pd.DataFrame(rows).sort_values("risk_score", ascending=False)


# ── CLI ───────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description="Reviewer-level behavioral risk analysis.")
    ap.add_argument("--csv",      default="data/reviews_sample.csv")
    ap.add_argument("--model",    default="outputs/pipeline.joblib", help="Optional: path to trained pipeline.joblib")
    ap.add_argument("--out",      default="outputs/reviewer_risk.csv")
    ap.add_argument("--top",      type=int, default=10, help="Show top-N high-risk reviewers")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    pipe = None
    model_path = Path(args.model)
    if model_path.exists():
        import joblib
        pipe = joblib.load(model_path)
        print(f"Loaded text pipeline from {model_path}")
    else:
        print("No model found — running in demo mode (mock fake_prob).")

    profiler = ReviewerProfiler(df, text_pipe=pipe)
    summary  = profiler.summary_dataframe()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_path, index=False)
    print(f"\nReviewer risk scores saved → {out_path}")

    high_risk = profiler.high_risk_reviewers()
    print(f"\nHigh-risk reviewers (score ≥ 0.60): {len(high_risk)} / {len(profiler.all_profiles())}")
    print("\nTop reviewers by risk score:")
    for p in sorted(profiler.all_profiles(), key=lambda x: x["risk_score"], reverse=True)[:args.top]:
        print(f"  [{p['risk_label']:<6}] {p['reviewer_id']:<20} score={p['risk_score']:.3f}  reviews={p['review_count']}")

    print("\n" + "─" * 50)
    print("Sample full report:")
    sample_id = profiler.all_profiles()[0]["reviewer_id"]
    print(profiler.full_report(sample_id))


if __name__ == "__main__":
    main()
