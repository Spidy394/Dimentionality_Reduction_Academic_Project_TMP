# Dimensionality Reduction: Academic Profile Discovery

## Project Title

**Academic Profile Discovery via EDA, PCA, and t-SNE/UMAP Manifold Learning**

## Brief Problem Statement

Raw subject grades are high-dimensional and correlated, which makes it hard to see a student's overall academic pattern from a spreadsheet alone. This project compresses an 8-subject gradebook into interpretable latent dimensions to answer:

- Which subject blocks move together (STEM, Humanities, Electives)?
- Can we represent most student variation in fewer dimensions without losing much information?
- Do linear (PCA) and non-linear (t-SNE/UMAP) projections reveal the same student-group structure?
- What actionable academic archetypes emerge from the data?

The consolidated analysis is in `analysis.ipynb` (saved outputs preserved), built from the original EDA/PCA/t-SNE notebook workflow.

## Summary of Findings (Saved Outputs)

- **Dataset:** `student_grades.csv` — 100 students x 9 columns (`student_id` + 8 subjects: math, science, cs, band, english, history, spanish, physed). No missing values, no duplicate rows, no duplicate student IDs.
- **Scale/variance differences justify standardization:** subject means range from 52.75 (cs) to 70.04 (band); standard deviations range from 6.28 (band) to 18.41 (spanish). Raw variance is much larger for Spanish than Band (EDA variance plot / summary stats).
- **Correlation structure is block-like:** average intra-STEM correlation = 0.981; average intra-Humanities correlation = 0.975; average intra-Electives correlation = 0.901; average core-to-elective correlation = -0.019 (near-orthogonal).
- **PCA (standardized, 8 features):** PC1 = 65.20%, PC2 = 22.59%, PC3 = 8.21% (cumulative 96.00%). Eigenvalues: 5.269, 1.826, 0.664, 0.195, 0.041, 0.040, 0.027, 0.020. Reconstruction MSE at 3 components = 0.0400.
- **PCA interpretation (loadings):** PC1 is general core aptitude (positive loadings across math/science/cs/english/history/spanish; near-zero electives). PC2 is electives engagement (band +0.706, physed +0.702). PC3 contrasts STEM (+) vs Humanities (-).
- **KMeans (k=4, on standardized features; saved in PCA/t-SNE sections):** clusters/profile sizes = At-Risk Students (44), Humanities-Focused (25), Humanities & Electives Leaders (22), High-Achieving All-Rounders (9).
- **Manifold comparison (saved):** 2D silhouette scores — PCA (PC1 vs PC2) 0.4333, t-SNE (perplexity=20, lr="auto") 0.4852, UMAP (n_neighbors=15, min_dist=0.1) 0.5115. Trustworthiness (k=15) — PCA 0.9804, t-SNE 0.9775, UMAP 0.9672 (all "Exceptional" by the notebook threshold).

## Detailed Model/Analysis Findings

### Dataset Profile

| Item | Value |
| --- | --- |
| Source | `student_grades.csv` |
| Rows | 100 students |
| Columns | 9 (`student_id` + 8 subjects) |
| Missing values | 0 |
| Duplicate rows / duplicate student IDs | 0 / 0 |
| Subjects | `math`, `science`, `cs`, `band`, `english`, `history`, `spanish`, `physed` |

### Descriptive Statistics (saved EDA)

| Subject | Mean | Std | Min | 25% | Median | 75% | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| math | 53.05 | 13.91 | 21 | 45.00 | 51.5 | 58.00 | 93 |
| science | 53.22 | 14.00 | 22 | 44.75 | 52.0 | 59.25 | 94 |
| cs | 52.75 | 13.46 | 28 | 44.00 | 50.0 | 58.25 | 92 |
| english | 60.97 | 17.31 | 30 | 48.00 | 60.5 | 74.00 | 90 |
| history | 63.60 | 17.48 | 28 | 50.75 | 65.0 | 78.00 | 98 |
| spanish | 65.56 | 18.41 | 31 | 49.50 | 68.5 | 79.00 | 99 |
| band | 70.04 | 6.28 | 60 | 64.00 | 71.0 | 75.00 | 80 |
| physed | 67.61 | 8.07 | 51 | 62.75 | 67.0 | 74.25 | 84 |

### Correlation / Structure (saved)

| Metric | Value |
| --- | ---: |
| Average intra-STEM correlation (math/science/cs) | 0.981 |
| Average intra-Humanities correlation (english/history/spanish) | 0.975 |
| Average intra-Electives correlation (band/physed) | 0.901 |
| Average core-to-elective correlation | -0.019 |

Interpretation: performance is strongly domain-clustered (STEM and Humanities move internally), while electives are largely orthogonal to core academic performance.

### PCA Results (saved)

| Component | Eigenvalue | Variance Explained | Cumulative |
| --- | ---: | ---: | ---: |
| PC1 | 5.269 | 65.20% | 65.20% |
| PC2 | 1.826 | 22.59% | 87.79% |
| PC3 | 0.664 | 8.21% | 96.00% |
| PC4 | 0.195 | 2.42% | 98.42% |
| PC5 | 0.041 | 0.51% | 98.93% |
| PC6 | 0.040 | 0.49% | 99.42% |
| PC7 | 0.027 | 0.33% | 99.75% |
| PC8 | 0.020 | 0.25% | 100.00% |

- Reconstruction MSE (d=3): **0.0400** (96.0% variance retained).
- Key loadings (PC1/PC2/PC3): math (0.411, 0.010, 0.397), science (0.411, 0.029, 0.382), cs (0.405, 0.027, 0.437), band (-0.002, 0.706, -0.090), english (0.407, -0.052, -0.412), history (0.408, -0.052, -0.397), spanish (0.406, -0.040, -0.411), physed (0.047, 0.702, -0.031).

### KMeans Profile Summary (saved PCA output)

| Profile | Count | STEM Avg | Humanities Avg | Electives Avg | Overall Avg |
| --- | ---: | ---: | ---: | ---: | ---: |
| At-Risk Students | 44 | 42.6 | 46.7 | 68.4 | 50.6 |
| Humanities-Focused | 25 | 55.0 | 74.1 | 63.1 | 64.2 |
| Humanities & Electives Leaders | 22 | 58.0 | 73.4 | 76.3 | 68.3 |
| High-Achieving All-Rounders | 9 | 86.1 | 90.5 | 68.4 | 83.3 |

(Full per-subject means are in `analysis.ipynb`.)

### t-SNE / UMAP Tuning and Benchmark (saved)

**Perplexity sweep (t-SNE, lr="auto")**

| Perplexity | KL Divergence | 2D Silhouette |
| ---: | ---: | ---: |
| 5 | 0.3494 | 0.4886 |
| 15 | 0.3037 | 0.5088 |
| 20 | 0.2709 | 0.4852 |
| 30 | 0.1621 | 0.4879 |
| 45 | 0.0824 | 0.4813 |

**Learning-rate sweep (t-SNE, perplexity=20)**

| Learning rate | KL Divergence | 2D Silhouette |
| --- | ---: | ---: |
| 10 | 0.2416 | 0.4884 |
| 50 | 0.2636 | 0.4990 |
| 200 | 0.2415 | 0.4906 |
| auto | 0.2709 | 0.4852 |

**Projection benchmark**

| Method | 2D Silhouette | Trustworthiness (k=15) |
| --- | ---: | ---: |
| 2D PCA (PC1 vs PC2) | 0.4333 | 0.9804 |
| 2D t-SNE (Perplexity=20, LR="auto") | 0.4852 | 0.9775 |
| 2D UMAP (n_neighbors=15) | 0.5115 | 0.9672 |

## Validation Note / Caveats

- **Consolidation note:** `analysis.ipynb` is the single consolidated analysis notebook (code + saved outputs copied from the original EDA/PCA/t-SNE notebooks, with added narrative). The original notebooks remain in the folder for traceability.
- **Different segmentation methods:** the EDA "preliminary cohort" heuristic produced counts 31/21/20/19/9, while the later KMeans (k=4) on standardized features produced 44/25/22/9. These are not the same model and should not be compared as identical labels.
- **Small sample (n=100):** PCA/t-SNE/UMAP geometry and cluster metrics can change with sampling/seed/parameter choices; treat as exploratory structure, not causal or population inference.
- **No external ground truth:** silhouette/trustworthiness/reconstruction MSE evaluate internal geometry only.
- **UMAP dependency:** the saved run includes UMAP (`umap-learn`); rerunning that section requires `umap-learn` installed.
- **App/UI:** `app.py` is an interactive Streamlit dashboard (separate from the notebook analysis). It loads `student_grades.csv` and supports its own clustering/projection workflow.

## Repository Contents

- `analysis.ipynb` — consolidated, documented analysis notebook (EDA + PCA + t-SNE/UMAP) with saved outputs.
- `01_EDA.ipynb`, `02_PCA_Analysis.ipynb`, `03_tSNE_Analysis.ipynb` — original source notebooks (kept for traceability).
- `app.py` — Streamlit interactive dashboard.
- `student_grades.csv` — dataset (100 students, 8 subjects).
- `README.md` — project overview and saved-output findings.

## Run

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn plotly umap-learn streamlit
jupyter notebook analysis.ipynb
# optional dashboard:
streamlit run app.py
```

## Conclusion

The consolidated analysis shows a clean, interpretable grade structure: STEM and Humanities form strong internal blocks while electives behave nearly orthogonally to core academics. PCA compresses the 8 standardized subjects to 3 interpretable components retaining 96.00% variance (reconstruction MSE 0.0400), and KMeans (k=4) yields actionable archetypes (including a large At-Risk group with strong elective averages but weak core scores). Non-linear t-SNE/UMAP improves 2D cluster separation modestly (silhouette up to 0.5115 for UMAP) while PCA remains strongest on local trustworthiness (0.9804). Given n=100 and no external labels, these findings should be used as decision-support/exploration rather than definitive student classification.
