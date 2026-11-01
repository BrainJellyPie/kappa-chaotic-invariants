#!/bin/bash
# Runs every experiment in order. Outputs are written to data/ and results/.
set -e
cd "$(dirname "$0")"
mkdir -p data results

python3 gen_trajectories.py
python3 extra_systems.py
python3 mackey_glass.py
python3 run_refs.py
python3 d2_ref.py
python3 mg_d2_ref.py
python3 curate.py

python3 build_windows.py main
python3 cluster.py
for s in mg length noise30 rate; do python3 build_windows.py "$s"; done

python3 classical_heavy.py main
python3 classical_heavy.py mg
for m in catch22 minirocket cnn; do python3 ml_baselines.py "$m"; done

python3 run_all_kappa_experiments.py kappa classical heavy ablation curve lco analysis noiseaug phys
python3 runtime_bench.py
python3 collect_results.py
