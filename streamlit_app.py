#!/usr/bin/env python3
"""
streamlit_app.py — Upgraded Fake Review Detector with behavioral analysis.

Three tabs:
  1. Review Analyzer  — single-review analysis + feature contribution breakdown
  2. Reviewer Risk    — reviewer-level behavioral profile (upload CSV)
  3. Temporal Scan    — burst detection and coordination analysis (upload CSV)

Run:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import io
import json

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from clean_text import clean_text
from features import extract_numeric_features
from explain import explain_prediction
from reviewer_behavior import ReviewerProfiler
from temporal_analysis import TemporalAnalyzer

# ── page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fake Review Detector — Behavioral Analysis",
    page_icon="🕵️",
    layout="wide",
)

PIPE_PATH = Path(__file__).resolve().parent / "outputs" / "pipeline.joblib"

SAMPLE_REVIEWS = {
    "Fake sample — high signals": (
        "OMG this is the BEST PRODUCT EVER!! I got it for FREE as a discount for review "
        "and it is absolutely LIFE CHANGING!!! Five stars five stars highly recommend to "
        "everyone!! Best purchase of my life!!!"
    ),
    "Fake sample — fake phrases": (
        "Sponsored review! This product is AMAZING!!! I received a free sample and WOW "
        "just WOW. Highly recommend!! Best thing ever!! Five stars all the way!!"
    ),
    "Real sample — casual": (
        "Bought this last month. Build quality is decent for the price, though the lid "
        "doesn't close as snugly as I'd like. Does the job for storing dry goods. "
        "Shipping was fast. Would probably buy again if mine breaks."
    ),
    "Real sample — balanced": (
        "Used it for about three weeks now. It works fine for light tasks but the battery "
        "drains faster than expected under load. Customer support was helpful when I had "
        "a setup question. Overall a reasonable buy for the price range."
    ),
}


@st.cache_resource
def load_pipeline():
    if PIPE_PATH.exists():
        return joblib.load(PIPE_PATH)
    return None


pipe = load_pipeline()

# ── header ───────────────────────────────────────────────────────────────────
st.title(" Fake Review Detector — Behavioral Analysis")
st.caption(
    "TF-IDF + Logistic Regression · Feature-level explainability · "
    "Reviewer risk profiling · Temporal burst detection"
)
if pipe is None:
    st.warning(
        " Trained model not found at `outputs/pipeline.joblib`. "
        "Run `python src/train.py` first. Explainability tab requires the model.",
        icon="",
    )

tab1, tab2, tab3 = st.tabs([" Review Analyzer", " Reviewer Risk", " Temporal Scan"])


# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — Single Review + Explainability
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    col_in, col_out = st.columns([1, 1], gap="large")

    with col_in:
        st.subheader("Input")
        sample_key = st.selectbox("Load a sample review", ["(paste your own)"] + list(SAMPLE_REVIEWS))
        default_text = SAMPLE_REVIEWS.get(sample_key, "")
        review_text = st.text_area(
            "Review text",
            value=default_text,
            height=200,
            placeholder="Paste a product review here...",
        )
        threshold = st.slider("Decision threshold for FAKE", 0.10, 0.90, 0.50, 0.01)
        analyze_btn = st.button("Analyze review", type="primary", use_container_width=True)

    with col_out:
        st.subheader("Result")
        if analyze_btn:
            if not review_text.strip():
                st.warning("Please paste a review first.")
            elif pipe is None:
                st.error("Model not loaded. Train it first with `python src/train.py`.")
            else:
                result = explain_prediction(pipe, review_text.strip())
                fake_prob = result["fake_prob"]
                is_fake   = fake_prob >= threshold

                verdict_color = "#d03b3b" if is_fake else "#0ca30c"
                verdict_text  = "FAKE" if is_fake else "REAL"

                # Verdict banner
                st.markdown(
                    f"""<div style="background:{'#FCEBEB' if is_fake else '#EAF3DE'};
                        border:1px solid {'#F09595' if is_fake else '#97C459'};
                        border-radius:10px;padding:16px 20px;margin-bottom:12px">
                        <span style="font-size:26px;font-weight:600;color:{verdict_color}">{verdict_text}</span>
                        <span style="font-size:14px;color:#666;margin-left:12px">
                        Fake probability: {fake_prob:.1%} | Threshold: {threshold:.0%}</span>
                    </div>""",
                    unsafe_allow_html=True,
                )

                # Probability bar
                st.progress(fake_prob, text=f"Fake probability: {fake_prob:.1%}")

                st.divider()
                st.markdown("**Feature contributions** — what pushed this prediction")
                st.caption("▲ = pushed toward FAKE · ▼ = pushed toward REAL")

                top_f = result["top_features"][:10]
                names  = [f["name"] for f in top_f]
                contribs = [f["contribution"] for f in top_f]
                colors = ["#e24b4a" if c > 0 else "#1baf7a" for c in contribs]

                fig = go.Figure(go.Bar(
                    x=contribs,
                    y=names,
                    orientation="h",
                    marker_color=colors,
                    text=[f"{c:+.4f}" for c in contribs],
                    textposition="outside",
                ))
                fig.update_layout(
                    xaxis_title="Contribution to log-odds",
                    yaxis=dict(autorange="reversed"),
                    height=max(300, len(top_f) * 32),
                    margin=dict(l=0, r=60, t=10, b=30),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig, use_container_width=True)

                st.divider()
                st.markdown("**Numeric behavioral signals**")
                num_detail = result["numeric_detail"]
                cols = st.columns(3)
                for i, d in enumerate(num_detail):
                    with cols[i % 3]:
                        val_color = "inverse" if d["direction"] == "fake" else "normal"
                        st.metric(
                            label=d["name"],
                            value=f"{d['raw_value']:.3f}",
                            delta=f"{d['contribution']:+.4f}",
                            delta_color=val_color,
                        )

                # Radar chart of numeric signals
                radar_names  = [d["name"] for d in num_detail]
                raw_vals     = [d["raw_value"] for d in num_detail]
                max_vals     = [1.0, 10.0, 6.0, 5.0, 500.0, 1.0]
                radar_norm   = [min(v / m, 1.0) for v, m in zip(raw_vals, max_vals)]

                fig_r = go.Figure(go.Scatterpolar(
                    r=radar_norm + [radar_norm[0]],
                    theta=radar_names + [radar_names[0]],
                    fill="toself",
                    line_color="#e24b4a" if is_fake else "#1baf7a",
                    fillcolor="rgba(226,75,74,0.15)" if is_fake else "rgba(27,175,122,0.15)",
                ))
                fig_r.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                    showlegend=False,
                    height=300,
                    margin=dict(l=40, r=40, t=20, b=20),
                    paper_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_r, use_container_width=True)

        else:
            st.info("Select a sample or paste a review and click Analyze.", icon="👆")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — Reviewer Risk Profiler
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    st.subheader("Reviewer behavioral risk profiling")
    st.caption(
        "Upload a CSV with reviewer_id, text, label (and optionally: rating, date, "
        "verified_purchase). The profiler scores each reviewer on burst posting, "
        "rating distribution, text-model signals, and vocabulary diversity."
    )

    uploaded_rv = st.file_uploader(
        "Upload reviews CSV", type=["csv"], key="reviewer_upload",
        help="Must have columns: reviewer_id, text, label"
    )

    use_demo_rv = st.checkbox("Use built-in demo data (synthetic reviewers)", value=True)

    if st.button("Run reviewer analysis", type="primary"):
        with st.spinner("Building reviewer profiles..."):
            if uploaded_rv is not None:
                df_rv = pd.read_csv(uploaded_rv)
            elif use_demo_rv:
                # Build synthetic demo data with realistic patterns
                rng = np.random.default_rng(42)
                n = 80
                reviewers = [f"reviewer_{i:02d}" for i in range(12)]
                products  = [f"PROD_{i:02d}" for i in range(8)]
                from datetime import datetime, timedelta
                base_date = datetime(2024, 1, 1)

                rows = []
                fake_phrases = ["best product ever", "highly recommend", "life changing", "five stars"]
                real_phrases = [
                    "decent quality", "does the job", "reasonable price",
                    "works as expected", "good value", "battery life is okay"
                ]

                # Inject 2 high-risk reviewers with burst-posting behaviour
                for r_idx, rid in enumerate(reviewers):
                    is_high_risk = r_idx < 2
                    rev_count = rng.integers(8, 15) if is_high_risk else rng.integers(2, 7)
                    burst_start = base_date + timedelta(days=int(rng.integers(5, 20)))

                    for j in range(rev_count):
                        if is_high_risk:
                            dt = burst_start + timedelta(minutes=int(rng.integers(0, 90)) * j)
                            text = (
                                f"This is the {rng.choice(fake_phrases)}!!! "
                                f"FREE SAMPLE I got for review. "
                                f"{rng.choice(fake_phrases).upper()}!! Amazing!!!"
                            )
                            label = "FAKE"
                            rating = 5
                        else:
                            dt = base_date + timedelta(days=int(rng.integers(0, 60)))
                            text = (
                                f"Product {rng.choice(products)}: "
                                f"{rng.choice(real_phrases)}. "
                                f"Bought this for a project. {rng.choice(real_phrases)}."
                            )
                            label = rng.choice(["REAL", "REAL", "REAL", "FAKE"])
                            rating = int(rng.choice([3, 4, 5]))

                        rows.append({
                            "reviewer_id": rid,
                            "product_id":  rng.choice(products),
                            "text": text,
                            "label": label,
                            "rating": rating,
                            "date": dt.strftime("%Y-%m-%d %H:%M:%S"),
                            "verified_purchase": int(not is_high_risk),
                        })

                df_rv = pd.DataFrame(rows)
            else:
                st.warning("Please upload a CSV or enable demo data.")
                st.stop()

        profiler  = ReviewerProfiler(df_rv, text_pipe=pipe)
        summary   = profiler.summary_dataframe()

        st.success(f"Profiled {len(summary)} reviewers from {len(df_rv)} reviews.")

        # Stat row
        high   = (summary["risk_label"] == "HIGH").sum()
        medium = (summary["risk_label"] == "MEDIUM").sum()
        low    = (summary["risk_label"] == "LOW").sum()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total reviewers", len(summary))
        c2.metric("High risk", high,   delta=f"{high/len(summary):.0%}", delta_color="inverse")
        c3.metric("Medium risk", medium)
        c4.metric("Low risk", low,     delta=f"{low/len(summary):.0%}", delta_color="normal")

        st.divider()

        # Risk score distribution
        fig_hist = go.Figure(go.Histogram(
            x=summary["risk_score"],
            nbinsx=20,
            marker_color="#2a78d6",
            opacity=0.8,
        ))
        fig_hist.update_layout(
            title="Risk score distribution",
            xaxis_title="Risk score",
            yaxis_title="# reviewers",
            height=250,
            margin=dict(l=0, r=0, t=40, b=30),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_hist, use_container_width=True)

        # Full table
        st.markdown("**Reviewer risk table** (sorted by score)")
        display_cols = ["reviewer_id", "risk_label", "risk_score", "review_count",
                        "burst_ratio", "five_star_ratio", "avg_text_fake_prob",
                        "unverified_ratio"]
        display_cols = [c for c in display_cols if c in summary.columns]

        def color_risk(val):
            if val == "HIGH":   return "background-color:#FCEBEB;color:#A32D2D"
            if val == "MEDIUM": return "background-color:#FAEEDA;color:#854F0B"
            return "background-color:#EAF3DE;color:#3B6D11"

        styled = summary[display_cols].style.applymap(color_risk, subset=["risk_label"])
        st.dataframe(styled, use_container_width=True, height=400)

        # Signal breakdown radar for top-risk reviewer
        top_reviewer = summary.iloc[0]["reviewer_id"]
        profile      = profiler.get_profile(top_reviewer)

        st.divider()
        st.markdown(f"**Signal breakdown — top risk reviewer: `{top_reviewer}`**")
        sig_names = list(profile["signals"].keys())
        sig_vals  = list(profile["signals"].values())

        fig_rv = go.Figure(go.Scatterpolar(
            r=sig_vals + [sig_vals[0]],
            theta=sig_names + [sig_names[0]],
            fill="toself",
            line_color="#e24b4a",
            fillcolor="rgba(226,75,74,0.15)",
        ))
        fig_rv.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            showlegend=False, height=320,
            margin=dict(l=40, r=40, t=20, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_rv, use_container_width=True)

        # Download
        csv_bytes = summary.to_csv(index=False).encode()
        st.download_button(
            "Download reviewer risk scores (CSV)",
            data=csv_bytes,
            file_name="reviewer_risk.csv",
            mime="text/csv",
        )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — Temporal Analysis
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.subheader("Temporal burst and coordination detection")
    st.caption(
        "Detects unusual review spikes per product and coordinated posting "
        "(multiple reviewers posting within 30 minutes of each other). "
        "Upload a CSV or use demo data."
    )

    uploaded_tm = st.file_uploader(
        "Upload reviews CSV", type=["csv"], key="temporal_upload",
        help="Recommended columns: product_id, reviewer_id, text, label, date, rating"
    )
    use_demo_tm = st.checkbox("Use built-in demo data (synthetic bursts)", value=True)

    if st.button("Run temporal analysis", type="primary"):
        with st.spinner("Scanning for temporal patterns..."):
            if uploaded_tm is not None:
                df_tm = pd.read_csv(uploaded_tm)
            elif use_demo_tm:
                from datetime import datetime, timedelta
                rng2 = np.random.default_rng(99)
                n_tm = 100
                base_date = datetime(2024, 1, 1)
                rows_tm   = []
                products  = [f"PROD_{i:02d}" for i in range(10)]
                reviewers = [f"rv_{i:03d}" for i in range(40)]

                # Normal spread
                for _ in range(70):
                    rows_tm.append({
                        "product_id":  rng2.choice(products),
                        "reviewer_id": rng2.choice(reviewers),
                        "text": "Normal review text that is balanced.",
                        "label": rng2.choice(["REAL", "REAL", "FAKE"]),
                        "rating": int(rng2.choice([3, 4, 5])),
                        "date": (base_date + timedelta(days=int(rng2.integers(0, 60)))).isoformat(),
                        "verified_purchase": 1,
                    })

                # Inject 2 burst clusters on PROD_001
                burst_start = datetime(2024, 1, 15, 10, 0, 0)
                for i in range(8):
                    rows_tm.append({
                        "product_id":  "PROD_001",
                        "reviewer_id": f"burst_rv_{i:02d}",
                        "text": "AMAZING product best ever!!! FIVE STARS highly recommend!!",
                        "label": "FAKE",
                        "rating": 5,
                        "date": (burst_start + timedelta(minutes=i * 12)).isoformat(),
                        "verified_purchase": 0,
                    })

                # Second burst on PROD_005
                burst2 = datetime(2024, 2, 3, 14, 0, 0)
                for i in range(5):
                    rows_tm.append({
                        "product_id":  "PROD_005",
                        "reviewer_id": f"burst2_rv_{i:02d}",
                        "text": "Best product life changing!! Free sample discount for review!!",
                        "label": "FAKE",
                        "rating": 5,
                        "date": (burst2 + timedelta(minutes=i * 8)).isoformat(),
                        "verified_purchase": 0,
                    })

                df_tm = pd.DataFrame(rows_tm)
            else:
                st.warning("Please upload a CSV or enable demo data.")
                st.stop()

        analyzer = TemporalAnalyzer(df_tm)
        stats    = analyzer.global_stats()

        st.success(f"Scanned {stats['total_reviews']} reviews.")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Products with bursts",    stats["products_with_bursts"])
        c2.metric("Total burst windows",     stats["total_burst_windows"])
        c3.metric("Coordinated pairs",       stats["coordinated_pairs"])
        c4.metric("High-anomaly reviews",    stats["high_anomaly_reviews"],
                  delta=f"{stats['high_anomaly_reviews']/stats['total_reviews']:.0%}",
                  delta_color="inverse")

        st.divider()
        st.markdown("**Burst windows detected**")
        burst_df = analyzer.burst_summary()
        if burst_df.empty:
            st.info("No burst windows detected in this dataset.")
        else:
            st.dataframe(burst_df, use_container_width=True)

            # Bar chart: burst count per product
            burst_by_product = burst_df.groupby("product_id")["review_count"].sum().reset_index()
            fig_burst = go.Figure(go.Bar(
                x=burst_by_product["product_id"],
                y=burst_by_product["review_count"],
                marker_color="#e24b4a",
                text=burst_by_product["review_count"],
                textposition="outside",
            ))
            fig_burst.update_layout(
                title="Reviews inside burst windows per product",
                xaxis_title="Product ID",
                yaxis_title="Review count",
                height=280,
                margin=dict(l=0, r=0, t=40, b=30),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_burst, use_container_width=True)

        st.divider()
        st.markdown("**Coordinated reviewer pairs**")
        pairs = analyzer.coordination_pairs()
        if not pairs:
            st.info("No coordinated reviewer pairs detected.")
        else:
            pairs_df = pd.DataFrame(pairs)[["product_id", "reviewer_a", "reviewer_b", "delta_minutes"]]
            st.dataframe(pairs_df.head(30), use_container_width=True)

        st.divider()
        st.markdown("**Flagged reviews (temporal anomaly score ≥ 0.50)**")
        flagged = analyzer.flagged_reviews(threshold=0.50)
        if flagged.empty:
            st.success("No reviews flagged above threshold.")
        else:
            disp_cols = [c for c in ["product_id", "reviewer_id", "text", "label",
                                     "rating", "date", "temporal_anomaly_score"] if c in flagged.columns]
            st.dataframe(flagged[disp_cols], use_container_width=True, height=350)

            csv_flagged = flagged.to_csv(index=False).encode()
            st.download_button(
                "Download flagged reviews (CSV)",
                data=csv_flagged,
                file_name="temporal_flags.csv",
                mime="text/csv",
            )
