# KAPPA

Code for the experiments of *Physically consistent joint estimation of chaotic attractor invariants from short noisy time series*.

KAPPA estimates the correlation dimension, the Kaplan–Yorke dimension, the largest Lyapunov exponent and the Kolmogorov–Sinai entropy of a chaotic flow jointly from a short noisy scalar record. Gradient-boosted heads map multiscale curves of classical estimators (the physics evidence) to the four invariants, and a closed-form weighted projection enforces the relations implied by the Kaplan–Yorke formula and Pesin's identity.

The repository contains only code. Trajectories, references, records and predictions are created by the scripts below in `data/` and `results/`.

## Installation

```bash
pip install -r requirements.txt
```

## Reproducing the experiments

Run the scripts from the repository root in the following order, or run `bash run_all.sh`.

| Step | Script | Output |
|---|---|---|
| 1 | `gen_trajectories.py` | long noise-free trajectories of the dysts flows (`data/traj60/`) |
| 2 | `extra_systems.py` | Lorenz-96 rings, Rössler rings and Lorenz chains with their Lyapunov spectra |
| 3 | `mackey_glass.py` | Mackey–Glass trajectories and spectra (test only) |
| 4 | `run_refs.py` (uses `lyap_ref.py`) | Lyapunov spectra of the dysts flows |
| 5 | `d2_ref.py`, `mg_d2_ref.py` | reference correlation dimensions |
| 6 | `curate.py` | library of included systems (`results/library.json`) |
| 7 | `build_windows.py <set>` (uses `evidence.py`) | short noisy records and their physics evidence for the sets `main`, `length`, `noise30`, `rate` and `mg` |
| 8 | `cluster.py` | clusters of similar systems for leave-cluster-out cross-validation |
| 9 | `classical_heavy.py main`, `classical_heavy.py mg` | open-source estimators (nolds, scikit-dimension) |
| 10 | `ml_baselines.py minirocket`, `catch22`, `cnn` | learned baselines |
| 11 | `run_all_kappa_experiments.py kappa classical heavy ablation curve lco analysis noiseaug phys` | KAPPA, tuned classical estimators, ablations and generalization experiments |
| 12 | `runtime_bench.py` | computation time per record |
| 13 | `collect_results.py` | metrics and paired comparisons (`results/experiment_data.json`) |

Shared modules: `evidence.py` (physics evidence), `kappa_model.py` (heads and projection), `classical.py` (classical estimators from the evidence), `protocol.py` (targets, folds and metrics).
