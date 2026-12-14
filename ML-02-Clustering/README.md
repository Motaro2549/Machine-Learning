# ML-02 Clustering: K-Means on EEG Signals

Worksheet 2 of my Machine Learning course. I use **K-Means** to see whether EEG data can be grouped without labels, and I test it on two different EEG datasets:

| | Dataset A: `eeg_dataset.csv` | Dataset B: `features_raw.csv` |
|---|---|---|
| What it is | Ready-made summary table, one row per recording | Raw 32-channel EEG signal over time |
| Size | 2,000 rows × 12 columns, no missing values | 8,064 time points × 32 channels |
| Labels | `stress`, `valence`, `arousal` (0 / 1 / 2) | none |
| Question | Do the clusters match the labels? | Does the brain signal move between distinct states? |

> **Short answer:** in A the clusters do **not** match the labels at all. In B the signal splits into two very clear states.

---

## Method

| Step | Dataset A | Dataset B |
|---|---|---|
| Features | `eeg_mean`, `eeg_std`, `eeg_max`, `eeg_min` | 11 features per window, averaged over the 32 channels: std, peak-to-peak, skewness, kurtosis, line length, zero crossings, relative band power (delta, theta, alpha, beta, gamma), log total power |
| Preprocessing | none | Butterworth low-pass 40 Hz, then 1 s windows with 50% overlap (125 windows) |
| Scaling | StandardScaler | StandardScaler |
| Algorithm | K-Means, `n_init=10`, `random_state=42` | same |
| Choosing k | Elbow + silhouette, k = 2–10 | Elbow + silhouette, k = 2–10 |
| Evaluation | Silhouette, Davies-Bouldin, ARI, NMI, purity vs. labels | Silhouette, Davies-Bouldin, Calinski-Harabasz, stability across seeds |
| Visualization | PCA to 2D (PC1 + PC2 = 57.6% of variance) | PCA to 2D (PC1 + PC2 = 73.0% of variance) + timeline |

Assumption for B: the file has no sampling rate, so I assumed **128 Hz** (8,064 points = 63 s × 128 Hz). The band powers depend on this assumption.

---

## Results: Dataset A (tabular, with labels)

Silhouette stays around 0.17–0.19 for every k, so there is no clear elbow and no natural number of groups.

K-Means with k = 3 (matching the 3 label levels):

| Compared with | Silhouette | Davies-Bouldin | ARI | NMI | Purity |
|---|---:|---:|---:|---:|---:|
| stress | 0.185 | 1.612 | -0.000 | 0.001 | 0.358 |
| valence | 0.185 | 1.612 | -0.000 | 0.001 | 0.348 |
| arousal | 0.185 | 1.612 | -0.000 | 0.001 | 0.348 |

ARI and NMI are about 0, which is the same as random labels (random ARI ≈ 0.000). Purity of about 0.35 is what you get by guessing, because the three classes are almost equal in size. I also tried k = 2 and k = 4 and got the same result.

<table>
  <tr>
    <td align="center"><img src="figures/2_A_pca_stress_vs_kmeans.png" alt="PCA of dataset A, true stress label vs K-Means"></td>
  </tr>
  <tr>
    <td align="center"><b>PCA: stress label vs K-Means (k = 3)</b><br/>The clusters are real shapes in the feature space, but the stress colours are completely mixed inside them.</td>
  </tr>
</table>

**Why:** the four amplitude features (`eeg_mean`, `eeg_std`, `eeg_max`, `eeg_min`) carry no information about the labels. `eeg_std` is almost constant (about 20.0 ± 0.24). Clustering finds structure in the features, but that structure is not the stress / valence / arousal state.

---

## Results: Dataset B (raw signal, no labels)

| k | Silhouette | Davies-Bouldin | Calinski-Harabasz | Stability (ARI, 4 seeds) | Cluster sizes |
|---|---:|---:|---:|---:|---|
| **2** | **0.493** | **0.802** | **107.8** | 1.00 | 101 / 24 |
| 3 | 0.308 | 1.177 | 94.8 | 1.00 | 49 / 23 / 53 |

k = 2 is clearly the best choice: silhouette drops sharply for k ≥ 3, and the result is identical for every random seed.

**What the two clusters look like** (mean of each standardised feature):

| Cluster | Windows | Amplitude (std) | Line length | Theta | Alpha | Beta | Gamma | Zero crossings |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 101 | -0.44 | -0.40 | -0.39 | +0.32 | +0.35 | +0.28 | +0.34 |
| 1 | 24 | **+1.86** | **+1.68** | **+1.64** | -1.33 | -1.48 | -1.19 | -1.44 |

Cluster 1 is a slow, high-amplitude state (more theta, much less alpha/beta/gamma). It appears in short bursts of 1–3 s spread across the 63 s recording, not as one long block.

<table>
  <tr>
    <td align="center"><img src="figures/4_B_pca_and_timeline.png" alt="PCA and timeline of dataset B clusters"></td>
  </tr>
  <tr>
    <td align="center"><b>PCA and timeline (k = 2)</b><br/>The two groups are separated along PC1. The small cluster appears in short bursts over time.</td>
  </tr>
</table>

**Caution:** high-amplitude, low-frequency bursts like this are also what eye blinks and movement artifacts look like, so I cannot say they are a real brain state. There are no labels in B to check this.

---

## Conclusions

1. K-Means works well when the features really contain the structure (B), and fails when they do not (A).
2. Choosing k by silhouette was useful: it gave a clear answer for B and a flat, "no clear k" answer for A, which agrees with the poor label match.
3. Limitations: B is a single 63 s recording, so there are only 125 overlapping windows. The sampling rate is assumed. Averaging over 32 channels hides which electrodes drive the difference.
4. Next steps: try per-channel features, compare with DBSCAN or hierarchical clustering, and remove artifacts before clustering B.

---

## Project Structure

```text
ML-02-Clustering/
├── k_cluster_run.py      # Runs everything for both datasets
├── requirements.txt      # Python packages
├── data/                 # eeg_dataset.csv, features_raw.csv
├── results/              # k scans, evaluation, cluster assignments, cluster profile (.csv)
└── figures/              # All output .png figures
```

## How to Run

```bash
pip install -r requirements.txt
python k_cluster_run.py
```

Put `eeg_dataset.csv` and `features_raw.csv` (unzipped) in `data/` first. All outputs go to `results/` and `figures/`.

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)
