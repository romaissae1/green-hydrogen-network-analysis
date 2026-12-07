# Green Hydrogen Distribution Network Analysis

> **Supporting code for the paper:**
> *"From Centrality to Control: Graph-Based Scenario Experiments and Machine Learning for Efficient Green Hydrogen Distribution Infrastructure"*
>
> Romaissae Karkouri, Anouar Riadsolh
> Department of Physics, Faculty of Sciences, Mohammed V University, Rabat, Morocco

---

## 📋 Overview

This repository contains the full Python implementation used to generate all results, figures, and analyses reported in the paper. The code builds a synthetic city-scale green hydrogen distribution network, computes five centrality measures, runs node-removal scenario experiments, and trains machine learning models to predict flow efficiency.

---

## 🗂️ Repository Contents

| File | Description |
|---|---|
| `hydrogen_network.py` | Main analysis script — runs all experiments and generates all figures |
| `README.md` | This file |

### Generated Outputs
Running the script produces the following figures:

| Figure | Description |
|---|---|
| `fig1_network_topology.png` | Directed graph of the hydrogen distribution network |
| `fig5_scenario_resilience.png` | Targeted vs. random node removal — network efficiency |
| `fig6_feature_importance.png` | ML feature importance (Random Forest & Gradient Boosting) |
| `fig7_predicted_vs_actual.png` | Predicted vs. actual flow efficiency scatter plots |
| `fig8_radar_top5.png` | Centrality radar chart for top-5 critical nodes |

---

## ⚙️ Requirements

### Python Version
Python 3.8 or higher

### Dependencies
Install all required libraries with:

```bash
pip install networkx pandas numpy matplotlib seaborn scikit-learn
```

| Library | Version tested | Purpose |
|---|---|---|
| `networkx` | 3.6+ | Graph construction and centrality computation |
| `pandas` | 2.0+ | Data management |
| `numpy` | 1.24+ | Numerical operations |
| `matplotlib` | 3.7+ | Figure generation |
| `seaborn` | 0.12+ | Statistical visualisations |
| `scikit-learn` | 1.2+ | Machine learning models |

---

## 🚀 How to Run

**1. Clone the repository:**
```bash
git clone https://github.com/romaissae1/green-hydrogen-network-analysis.git
cd green-hydrogen-network-analysis
```

**2. Install dependencies:**
```bash
pip install networkx pandas numpy matplotlib seaborn scikit-learn
```

**3. Run the main script:**
```bash
python hydrogen_network.py
```

**4. Output:**
All figures are saved as `.png` files in the same directory. Key results (network statistics, centrality rankings, scenario results, ML performance) are printed to the console.

Expected runtime: **1–3 minutes** on a standard laptop.

---

## 🔬 What the Code Does

The script executes the following pipeline:

```
1. Build Network
   └── 45 nodes (5 production + 8 storage + 10 hubs + 22 consumers)
   └── 95 directed edges with flow, capacity, weight, and loss attributes

2. Compute Centrality Measures
   └── Degree centrality
   └── Betweenness centrality
   └── Closeness centrality
   └── PageRank
   └── Eigenvector centrality
   └── Composite criticality index Φ(v)

3. Scenario Experiments
   └── Targeted node removal (by composite centrality ranking)
   └── Random node removal (50 independent trials)
   └── Global efficiency E(G) tracked at each step

4. Machine Learning
   └── Feature engineering (14 topological + hydraulic features)
   └── Random Forest Regressor (200 trees)
   └── Gradient Boosting Regressor (200 estimators)
   └── 5-fold cross-validation
   └── Feature importance analysis

5. Figure Generation
   └── 8 publication-quality figures saved as PNG
```

---

## 📊 Key Results

| Metric | Value |
|---|---|
| Network nodes | 45 |
| Network edges | 95 |
| Global efficiency (baseline) | 0.3729 |
| Efficiency drop after 10 targeted removals | 75.74% |
| Efficiency drop after 10 random removals | ~25% |
| Gradient Boosting R² | 0.357 |
| Most critical node | H5 (Φ = 0.813) |
| Top ML feature | Mean edge flow (0.303 / 0.473) |

---

## 📄 Citation

If you use this code in your research, please cite:

```bibtex
@article{karkouri2025hydrogen,
  title   = {From Centrality to Control: Graph-Based Scenario Experiments 
             and Machine Learning for Efficient Green Hydrogen 
             Distribution Infrastructure},
  author  = {Karkouri, Romaissae and Riadsolh, Anouar},
  year    = {2026}
}
```

---

## 📬 Contact

**Romaissae Karkouri** (Corresponding author)
Department of Physics, Faculty of Sciences
Mohammed V University, Rabat, Morocco
✉️ romaissaa.karkouri@um5r.ac.ma

---

## 📜 License

This code is made available for academic and research purposes.
© 2025 Romaissae Karkouri, Anouar Riadsolh — Mohammed V University, Rabat, Morocco.
