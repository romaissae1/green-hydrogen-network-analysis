# Critical Node Identification in Green Hydrogen Transmission Networks

Code and supplementary data for the revised manuscript:

> **Critical Node Identification in Green Hydrogen Transmission Networks: A Hydraulically Constrained Graph and Machine-Learning Framework**
> Romaissae Karkouri, Anouar Riadsolh and Hamid Ez-Zahraouy
> Faculty of Sciences, Mohammed V University, Rabat, Morocco
> Revised version of manuscript 263348822, *International Journal of Ambient Energy* (under review)

The study asks which nodes of a hydrogen pipeline network are critical, meaning that their failure leaves the most demand unserved, and whether graph centralities and machine learning can identify them. Criticality is computed with a steady-state, non-isothermal hydrogen flow model and a cascade of protection actions, applied to two real-world-derived gas transmission networks from the GasLib library (converted to hydrogen) and to 150 synthetic networks sized for hydraulic feasibility.

## Repository contents

| Folder | Content |
|---|---|
| `code/` | Full Python implementation of the revised study (solver, cascade model, centralities, synthetic generator, machine learning, figures) |
| `supplementary/` | Supplementary material: `supplementary.pdf` and the `data/` folder described below |
| `figures/` | The 12 figures of the revised manuscript |
| `original_submission/` | Code and README of the first submission, kept unchanged for reference |

### Supplementary data (`supplementary/data/`)

- `networks/<name>/nodes.csv`, `pipes.csv`, `active_elements.csv`, `adjacency.csv`: node attributes, pipe attributes, compressors and valves, and the full adjacency matrix of every network used (GasLib-134, GasLib-40 and the 150 synthetic networks).
- `networks/synthetic_ensemble_index.csv`: seed, size, entries, loops, mean pipe length and capacity of each synthetic network.
- `results/`: node-level results for every network, scenario and load level (all graph measures, features and the simulated failure impact), removal curves, the hydrogen capacity of GasLib-134 on each of 1,234 historical days, sensitivity runs, all machine-learning results and the solver verification.

Column definitions and units are given in Section S1 of `supplementary/supplementary.pdf`. Random seeds are listed in Section S6.

## Code modules

| File | Content |
|---|---|
| `gaslib.py` | Parser for GasLib `.net` and `.scn` files |
| `hydraulics.py` | Steady-state non-isothermal hydrogen flow solver: Newton-Raphson on squared pressures, exact nodal mass balance, Swamee-Jain friction, virial compressibility, soil heat exchange and Joule-Thomson effect, compressors and valves |
| `h2net.py` | Conversion of GasLib networks to hydrogen at equal energy, operating rules, feasibility check, capacity alpha* |
| `criticality.py` | Cascade model and failure impact; centralities defined on the directed supply graph |
| `analysis.py` | Node features and removal experiments |
| `synth.py` | Calibrated synthetic network generator with pipe sizing and feasibility repair |
| `ml.py` | Feature sets, models, grouped cross-validation, transfer test, permutation importance |
| `verify.py` | Verification of the solver against direct numerical integration and nodal mass balance |
| `run_*.py`, `ml_*.py` | Experiment scripts |
| `fig_*.py`, `export_supplementary.py` | Figures and supplementary data export |

## How to reproduce the results

**1. Install the dependencies (Python 3.11 or later):**

```bash
pip install -r requirements.txt
```

**2. Download the GasLib data** from https://gaslib.zib.de (GasLib-134 version 2 with nominations, and GasLib-40) and place the files as:

```
data/gl134/GasLib-134-v2-20211129.net
data/gl134/Nominations-134-v2-20211129/*.scn
data/gl40/GasLib-40-v1-20211130.net
data/gl40/GasLib-40-v1-20211130.scn
```

**3. Run the pipeline from the `code/` folder** (results are written to `results/` at the repository root):

```bash
cd code
python verify.py                 # solver verification
python run_capacity.py 2         # hydrogen capacity on 1,234 historical days
python run_stage2.py gl134       # failure impacts and removal curves, GasLib-134
python run_stage2.py gl40        # same, GasLib-40 (30 demand scenarios)
python run_stage2.py synth       # 150 synthetic networks
python run_sensitivity.py        # sensitivity analysis
python run_ml.py                 # grouped cross-validation, transfer test, baselines
python ml_within.py              # surrogate on held-out days, node-mean baseline
python ml_residual.py            # residual surrogate (supplementary)
python fig_stage1.py; python fig_stage2.py; python fig_networks_table.py
python fig_ml.py; python fig_ml_importance.py
python export_supplementary.py   # supplementary data folder
```

On two CPU cores the full pipeline takes about one hour. All random seeds are fixed, so the results in `supplementary/data/results/` are reproduced exactly.

## Main results

- Converted to hydrogen at equal energy, the GasLib-134 network delivers its historical demand within all pressure, velocity and entry limits on 99.0% of 1,234 days (median capacity 1.51 times the historical demand).
- At moderate load, failure impact equals the demand a node disconnects; near capacity, 8 to 21% of node failures trigger cascades.
- Classical centralities agree only weakly with the physical failure impact (Spearman 0.04 to 0.61 on the real networks), and a composite index does not improve on its best component. A demand-aware islanding measure reaches 0.81 to 1.00.
- A random-forest surrogate trained on simulated failures of the same network predicts impacts on unseen days with R² = 0.95; a surrogate trained on synthetic networks does not transfer to the real networks.

## Data source and licence

The GasLib network instances and nominations are published by the GasLib consortium under the Creative Commons Attribution 3.0 licence. If you use them, cite:

- Schmidt, M., et al. (2017). GasLib: A library of gas network instances. *Data*, 2(4), 40. https://doi.org/10.3390/data2040040
- Pfetsch, M. E., et al. (2015). Validation of nominations in gas network optimization: Models, methods, and solutions. *Optimization Methods and Software*, 30(1), 15-53. https://doi.org/10.1080/10556788.2014.888426

The network files in `supplementary/data/networks/GasLib-134` and `GasLib-40` are derived from these instances (short connections merged, hydrogen entry capacities added).

## Citation

The manuscript is under review. Until it is published, please cite this repository:

```bibtex
@misc{karkouri2026hydrogen,
  title  = {Critical Node Identification in Green Hydrogen Transmission Networks:
            A Hydraulically Constrained Graph and Machine-Learning Framework},
  author = {Karkouri, Romaissae and Riadsolh, Anouar and Ez-Zahraouy, Hamid},
  year   = {2026},
  note   = {Code and data, https://github.com/romaissae1/green-hydrogen-network-analysis}
}
```

## Contact

Romaissae Karkouri (corresponding author), Faculty of Sciences, Mohammed V University, Rabat, Morocco. romaissaa.karkouri@um5r.ac.ma

## Licence

The code is made available for academic and research purposes. © 2025–2026 Romaissae Karkouri, Anouar Riadsolh, Hamid Ez-Zahraouy, Mohammed V University, Rabat, Morocco.
