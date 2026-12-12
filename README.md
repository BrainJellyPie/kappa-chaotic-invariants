# KAPPA

Code for the experiments of *Theoretically constrained joint estimation of chaotic attractor invariants from short noisy time series*.

KAPPA (Kaplan–Yorke and Pesin projected amortized estimation) estimates the correlation dimension, the Kaplan–Yorke dimension, the largest Lyapunov exponent and the Kolmogorov–Sinai entropy of a chaotic flow jointly from a short noisy scalar record. Gradient-boosted regression models map dynamical indicators, computed from the curves that classical estimators fit, to the four invariants, and a closed-form weighted projection onto the admissible set enforces the relations implied by the Kaplan–Yorke formula, Pesin's identity and the ordering of the generalized dimensions.

The repository contains only code. Trajectories, reference values, records and predictions are created by the scripts below in `data/` and `results/`.

## Installation

```bash
pip install -r requirements.txt
```

## Measured data

The two measured systems are public and are not redistributed here.

- Far-infrared NH3 laser: data set A of the Santa Fe time-series competition (10,093 samples), saved as `data/measured/santafe_laser.npy`.
- Electronic Rössler oscillators: Zenodo record 10.5281/zenodo.3521009, network R1 at the smallest coupling strength, repetitions 1 to 3, saved as `data/measured/erossler/ST_0_1.npy`, `ST_0_2.npy` and `ST_0_3.npy` (one column per oscillator).

## Reproducing the experiments

Run `bash run_all.sh` from the repository root. Each step is skipped when its output exists, and the log of every step is written to `logs/`. The steps are, in order:

| Step | Script | Output |
|---|---|---|
| 1 | `gen_trajectories.py` | long noise-free trajectories of the dysts flows |
| 2 | `extra_systems.py` | Lorenz-96 rings, Rössler rings and Lorenz chains with their Lyapunov spectra |
| 3 | `mackey_glass.py` | Mackey–Glass trajectories and spectra (test only) |
| 4 | `run_refs.py` (uses `lyap_ref.py`) | Lyapunov spectra of the dysts flows |
| 5 | `d2_ref.py`, `mg_d2_ref.py` | reference correlation dimensions |
| 6 | `curate.py` | library of included systems (`results/library.json`) |
| 7 | `build_windows.py <set>` (uses `evidence.py`) | short noisy records and their dynamical indicators for the sets `main`, `length`, `noise30`, `rate`, `mg`, `color` and `lowrate` |
| 8 | `cluster.py` | clusters of similar systems for leave-cluster-out cross-validation |
| 9 | `kantz.py <set>` | divergence curves of the Kantz estimator |
| 10 | `run_all_kappa_experiments.py kappa classical heavy` | KAPPA, tuned and bias-corrected classical estimators, open-source estimators |
| 11 | `ml_baselines.py minirocket`, `catch22`, `cnn` | learned estimators |
| 12 | `classical_heavy.py main`, `classical_heavy.py mg` | open-source estimators (nolds, scikit-dimension) |
| 13 | `extended_experiments.py factorial` | projection applied to the joint estimates of every method |
| 14 | `sweep_rossler.py build`, `build_windows.py sweep` | coupled Rössler pair across the coupling strengths |
| 15 | `measured.py`, `kantz.py measured` | records and full-record values of the measured systems |
| 16 | `extended_experiments.py lowrate colorext sweep measured` | libraries extended to coarse sampling and colored noise, coupled pair, measured systems |
| 17 | `run_all_kappa_experiments.py noiseaug lco phys analysis ablation curve` | library extended to σ = 0.30, leave-cluster-out cross-validation, variant with dimension and divergence indicators only, mechanism, ablations, library size |
| 18 | `lyap_convergence.py`, `d2_convergence.py` | convergence of the reference Lyapunov spectra and correlation dimensions |
| 19 | `extended_experiments.py nested`, `sensitivity.py` | selection of the settings of the regression models inside each fold, sensitivity to the embedding choices |
| 20 | `runtime_bench.py` | computation time per record |
| 21 | `collect_results.py` | metrics and paired comparisons (`results/experiment_data.json`) |

Each regression model averages tree models trained with different random seeds. Their number is set by the environment variable `KAPPA_SEEDS` (three when unset). `run_all.sh` uses three for the main evaluation, the colored-noise, low-rate, coupled-pair and measured experiments and the timing, and one for steps 17 and 19, as stated in the Supplementary Material.

## Modules

- `evidence.py`: dynamical indicators of a record (correlation sums and local slopes, Gaussian-kernel integrals, maximum-likelihood profiles, divergence curves, generic statistics).
- `kappa_model.py`: gradient-boosted regression models and the weighted projection onto the admissible set.
- `classical.py`, `kantz.py`: classical estimators computed from the same distance statistics.
- `protocol.py`: invariants, folds and metrics.
