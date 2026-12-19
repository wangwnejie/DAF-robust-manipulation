# Degradation-Aware Multimodal Fusion (DAF) for Robust Robotic Manipulation

Simulation code, trained estimator weights and per-episode results for the paper

> W. Wang, *Degradation-Aware Multimodal Fusion for Robust Robotic Manipulation Control under Visual Sensor Corruption*, submitted to *Actuators* (MDPI), 2026.

## Contents

| Path | Description |
|---|---|
| `src/sim.py` | Planar two-link arm (1 kHz), first-order actuator lag and saturation, compliant contact, 32×32 camera renderer, five visual corruptions × three severities, expert controller |
| `src/estimator.py` | Heteroscedastic CNN visual estimator: demonstration collection and training |
| `src/ctrl.py` | Fusion and reference generation for all methods (direct, fixed-gain, standard KF, IAKF, DAF and four ablations) and the evaluation metrics |
| `src/run_experiments.py` | Reproduces the main comparison and the supplementary IAKF / contact-time run |
| `src/analyze.py` | Summary statistics and Wilcoxon tests → `results/summary.json` |
| `src/make_figures.py` | Redraws Figures 3–5 from the result files |
| `models/est_seed{0,1,2}.pt` | The three trained visual estimators used in the paper |
| `results/eval_seed*.csv` | Per-episode results of the main comparison (34,560 episodes) |
| `results/eval2_seed*.csv` | Per-episode results of the supplementary run (IAKF, DAF, DAF without scheduling; with contact time) |
| `results/sensitivity_seed0.csv` | Sensitivity of DAF to σ0 and γ |
| `results/calib_seed*.npz` | Estimator errors and predicted log-variances on the validation frames |
| `figures/` | Figures 1–6 as in the manuscript |

Columns of the episode files: `method`, `task` (0 reach-and-press, 1 contact tracking, 2 uncertain surface), `ctype` (−1 clean, 0 blur, 1 noise, 2 occlusion, 3 low light, 4 dropout), `sev` (1–3), `success`, `pos_err_mm`, `peak_force` (N), `torque_rate` (N·m/s), `final_force` (N), `est_err_mm`, `rel_mean`, `accept_rate`, `contact_time` (s, supplementary run), `seed`.

## Reproducing

```bash
pip install -r requirements.txt
cd src
python run_experiments.py --quick              # smoke test (a few minutes)
python run_experiments.py --use-pretrained     # full study with the published estimators
python analyze.py && python make_figures.py
```

The full study takes about 1.5 h on two CPU cores; no GPU is needed.

## License

MIT (see `LICENSE`).
