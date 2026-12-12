#!/bin/bash
# Runs every experiment in order. Outputs are written to data/ and results/, logs to logs/.
# A step is skipped when its output exists, so the script can be restarted after an interruption.
cd "$(dirname "$0")"
export PYTHONPATH="$PWD"
mkdir -p data results logs
run() { local out="$1"; shift; if [ -e "$out" ]; then echo "skip $*"; else echo "start $* $(date +%T)"; "$@" > "logs/$(echo "$*" | tr ' /' '__').log" 2>&1 || { echo "FAILED $*"; exit 1; }; echo "done $* $(date +%T)"; fi; }

# trajectories, reference values, library and records
run data/.traj_done bash -c "python3 gen_trajectories.py && touch data/.traj_done"
run results/ref_lyap_extra.json python3 extra_systems.py
run results/ref_lyap_mg.json python3 mackey_glass.py
run data/.lyap_done bash -c "python3 run_refs.py && touch data/.lyap_done"
run results/ref_d2.json python3 d2_ref.py
run results/ref_d2_mg.json python3 mg_d2_ref.py
run results/library.json python3 curate.py
run data/windows_main.npz python3 build_windows.py main
run data/.cluster_done bash -c "python3 cluster.py && touch data/.cluster_done"
for s in mg length noise30 rate color lowrate; do run data/windows_$s.npz python3 build_windows.py $s; done
for s in main length noise30 rate mg color lowrate; do run data/kantz_$s.npz python3 kantz.py $s; done

# main evaluation (three tree models per regression model)
export KAPPA_SEEDS=3
run results/pred_kappa_r2.npz python3 run_all_kappa_experiments.py kappa
run results/pred_classical.npz python3 run_all_kappa_experiments.py classical
for m in catch22 minirocket cnn; do run results/pred_${m}_r0.npz python3 ml_baselines.py $m; done
run results/heavy_main.npz python3 classical_heavy.py main
run results/heavy_mg.npz python3 classical_heavy.py mg
run results/pred_heavy.npz python3 run_all_kappa_experiments.py heavy
run results/ext_factorial.json python3 extended_experiments.py factorial

# coupled Roessler pair, measured systems, coarse sampling and colored noise
run data/.sweep_done bash -c "python3 sweep_rossler.py build && touch data/.sweep_done"
run data/windows_sweep.npz python3 build_windows.py sweep
run data/windows_measured.npz python3 measured.py
run data/kantz_measured.npz python3 kantz.py measured
run results/ext_lowrate.npz python3 extended_experiments.py lowrate
run results/ext_colorext.npz python3 extended_experiments.py colorext
run results/ext_sweep.npz python3 extended_experiments.py sweep
run results/ext_measured.npz python3 extended_experiments.py measured
run results/runtime_bench.json python3 runtime_bench.py

# further analyses (one tree model per regression model)
export KAPPA_SEEDS=1
run results/pred_noiseaug.npz python3 run_all_kappa_experiments.py noiseaug
run results/pred_kappa_lco_r0.npz python3 run_all_kappa_experiments.py lco
run results/pred_kappa_phys_r0.npz python3 run_all_kappa_experiments.py phys
run results/analysis.json python3 run_all_kappa_experiments.py analysis
run results/pred_ablation_done bash -c "python3 run_all_kappa_experiments.py ablation && touch results/pred_ablation_done"
run results/learning_curve.json python3 run_all_kappa_experiments.py curve
run results/ext_nested.json python3 extended_experiments.py nested
run data/.sens_done bash -c "python3 sensitivity.py && touch data/.sens_done"

# convergence of the reference values
run data/.lyapconv_done bash -c "python3 lyap_convergence.py && touch data/.lyapconv_done"
run data/.d2conv_done bash -c "python3 d2_convergence.py && touch data/.d2conv_done"

python3 collect_results.py > logs/collect_results.log 2>&1
echo ALL_DONE
