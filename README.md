# Reactor AI 02 — Nonisothermal PFR Simulation

Physics-based engineering portfolio project by Nicolás Forero Parra. Four thermal configurations of a hypothetical endothermic first-order reaction. Not a model of ketene production or a validated plant design.

| Configuration | Conversion (%) | Outlet K | Heat input kW |
|---|---:|---:|---:|
| Adiabatic | 19.0985 | 475.86 | 0 |
| Constant utility | 72.7729 | 614.16 | 2.43594 |
| Co-current | 60.5723 | 578.32 | 1.86019 |
| Countercurrent | 59.4958 | 597.80 | 1.92263 |

Recomputed with SciPy on 2026-12-09. Ideal gas, constant pressure and heat capacities, Arrhenius kinetics, coupled species and energy balances, IVP and BVP solvers. Checks include adiabatic analytical relation and independent utility energy conservation.

## Run
```bash
pip install -r requirements.txt
python src/reactor_model.py
python -m pytest
```
[Open in Colab](https://colab.research.google.com/github/foreronicolas2020-cyber/nonisothermal-pfr-simulation/blob/main/notebooks/Reactor_AI_02.ipynb)

## Scope
Illustrative inputs only. Potential application: conceptual thermal configuration comparison for benign endothermic processes. ML, economic optimization and industrial validation are future work; POLYMATH templates have not been executed.


## Version 2 — machine learning benchmark

An independently trained dimensionless synthetic benchmark is now available in [ml/](ml/README.md). 2,000 samples, 400 held out; conversion R² 0.99778, temperature R² 0.99303. This does not validate a surrogate for the four Version 1 configurations. [Open ML notebook in Colab](https://colab.research.google.com/github/foreronicolas2020-cyber/nonisothermal-pfr-simulation/blob/main/notebooks/Reactor_AI_02_ML.ipynb).
