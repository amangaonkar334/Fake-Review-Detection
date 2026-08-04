# Behavioral Analysis Upgrade
### Extension for `Fake-Review-Detection` (SEM-6 mini project)

---

## What was added

| Module | File | What it does |
|---|---|---|
| Feature explainability | `src/explain.py` | Shows *why* each review was flagged — which words and signals pushed it toward FAKE or REAL |
| Reviewer profiling | `src/reviewer_behavior.py` | Scores each reviewer on burst posting, star distribution, vocabulary, and verified purchase ratio |
| Temporal analysis | `src/temporal_analysis.py` | Detects review spikes per product and coordinated posting (multiple reviewers within 30 minutes) |
| Upgraded UI | `streamlit_app.py` | 3-tab Streamlit app using all three modules with Plotly charts |

---

## How to add these files to your repo

```
Fake-Review-Detection/
├── src/
│   ├── clean_text.py        ← existing
│   ├── features.py          ← existing
│   ├── train.py             ← existing
│   ├── predict.py           ← existing
│   ├── explain.py           ← NEW
│   ├── reviewer_behavior.py ← NEW
│   └── temporal_analysis.py ← NEW
├── streamlit_app.py         ← REPLACE with upgraded version
└── outputs/
    └── pipeline.joblib      ← existing (train first)
```

---

## Module 1 — `explain.py`: Feature-level explainability

### What the problem was
The original app just showed `FAKE` or `REAL` with a probability bar. No user could tell *why* the model made that call — which makes it useless for a demo or a viva.

### How it works
Logistic Regression has an exact analytic solution for feature contributions:

```
contribution_i = coef_i × x_i
```

This is mathematically equivalent to SHAP values for linear models — no extra dependency needed. The contributions sum to the final log-odds, so they are additive and interpretable.

### What it produces
- Bar chart: top 10 features ranked by contribution magnitude (red = pushed FAKE, green = pushed REAL)
- Per-feature sign tells you which direction each word/signal pulled
- Numeric signal detail: raw value + contribution for each of the 6 behavioral features

### Standalone usage
```bash
python src/explain.py \
  --text "This is the BEST PRODUCT EVER!! FREE SAMPLE!!" \
  --model outputs/pipeline.joblib
```

---

## Module 2 — `reviewer_behavior.py`: Reviewer risk profiling

### What the problem was
Text-only models miss the biggest real-world fake review signals. A bot farm typically:
- Posts dozens of reviews in a single day (burst posting)
- Gives exclusively 5-star ratings
- Uses unverified purchase accounts
- Has low vocabulary diversity across all its reviews

None of this is detectable from a single review in isolation.

### Signals computed per reviewer

| Signal | Why it matters |
|---|---|
| `burst_ratio` | Fraction of reviews posted within 24h of the previous one. Bots post in batches. |
| `five_star_ratio` | Real reviewers give a mix of ratings. Fake accounts skew heavily 5-star. |
| `avg_text_fake_prob` | Mean of the text-model scores across all of the reviewer's reviews. |
| `extreme_rating_ratio` | Fraction of 1-star or 5-star reviews. Neutral reviewers are less suspicious. |
| `review_freq_per_day` | Normalised daily posting rate. Humans review occasionally; bots spam. |
| `unverified_ratio` | Fraction of reviews without a verified purchase. |

### Risk score formula
```
risk_score = Σ (weight_i × signal_i) × confidence_factor
```

`confidence_factor` dampens the score for reviewers with fewer than 3 reviews so low-sample reviewers don't get unfairly flagged.

### Standalone usage
```bash
python src/reviewer_behavior.py \
  --csv data/reviews_sample.csv \
  --model outputs/pipeline.joblib \
  --out outputs/reviewer_risk.csv
```

---

## Module 3 — `temporal_analysis.py`: Burst and coordination detection

### What the problem was
A flood of 5-star reviews on a single day is one of the clearest signals of purchased reviews. The original pipeline had no time-awareness at all.

### What it detects

**Burst windows:** Any product that receives ≥ 3 reviews within 24 hours is flagged as a burst. The burst is recorded with its time window, review count, and average fake probability from the text model.

**Coordinated pairs:** If two different reviewers post reviews for the same product within 30 minutes of each other, they are flagged as a potentially coordinated pair.

**Per-review anomaly score:**
```
anomaly_score = 0.5 × text_fake_prob
              + 0.30 if in a burst window
              + 0.20 if part of a coordinated pair
```

### Standalone usage
```bash
python src/temporal_analysis.py \
  --csv data/reviews_sample.csv \
  --out outputs/temporal_flags.csv
```

---

## Updated Streamlit app

Replace the original `streamlit_app.py` with the upgraded version. Install the new dependency:

```bash
pip install plotly
```

Then run:
```bash
streamlit run streamlit_app.py
```

### What each tab shows

**Tab 1 — Review Analyzer**
- Original prediction + threshold slider
- Feature contribution bar chart (top 10 words/signals)
- Numeric behavioral signal metrics with delta indicators
- Radar chart of the 6 behavioral signals

**Tab 2 — Reviewer Risk**
- Upload your CSV or use built-in demo data
- Risk score distribution histogram
- Full reviewer risk table with color-coded labels
- Radar chart for the top-risk reviewer
- CSV download of all scores

**Tab 3 — Temporal Scan**
- Burst window detection per product
- Bar chart of burst volume per product
- Coordinated reviewer pairs table
- Table of all reviews flagged with high temporal anomaly scores
- CSV download of flagged reviews

---

## How to present this at a viva / demo

1. Start with Tab 1 — paste the fake sample review. Point out the feature contribution chart: the model isn't a black box; you can see that words like "free sample" and "BEST" are literally pushing the score toward FAKE.

2. Switch to Tab 2 — show reviewer risk. Explain that a single review being flagged is weak evidence, but a reviewer who posted 12 reviews in 90 minutes and gave 5 stars every time is strong evidence. The risk score combines both.

3. Switch to Tab 3 — show temporal burst. Explain that real buyers spread their reviews over time. When you see 8 reviews for the same product within 2 hours, all 5-star, all from unverified accounts, that's a purchased review campaign.

**The key point:** the original model answers "is this review fake?" The behavioral layer answers "is this *reviewer* operating a fake review campaign?" — which is the actually useful question for a platform.

---

## Dependencies added

```
plotly>=5.0
```

All other dependencies (`textblob`, `scikit-learn`, `pandas`, `joblib`, `streamlit`) were already in the original project.
