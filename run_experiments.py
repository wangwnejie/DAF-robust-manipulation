"""Reproduces the closed-loop experiments of the paper.

Usage (from the src folder):
    python run_experiments.py              # full study (about 1.5 h on 2 CPU cores)
    python run_experiments.py --quick      # smoke test with 2 episodes per condition
    python run_experiments.py --use-pretrained   # skip estimator training, load ../models/est_seed*.pt
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import argparse, os
import numpy as np, pandas as pd, torch
import ctrl, estimator

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results'); MOD = os.path.join(HERE, '..', 'models')
os.makedirs(RES, exist_ok=True); os.makedirs(MOD, exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument('--quick', action='store_true'); ap.add_argument('--use-pretrained', action='store_true')
args = ap.parse_args()
n_ep = 2 if args.quick else 30
torch.set_num_threads(max(1, os.cpu_count() or 1))

print('collecting demonstrations ...', flush=True)
D = estimator.collect(n_per_task=60 if args.quick else 300, seed=1)
for seed in (0, 1, 2):
    path = os.path.join(MOD, f'est_seed{seed}.pt')
    if args.use_pretrained and os.path.exists(path):
        est = estimator.Est(); est.load_state_dict(torch.load(path)); est.eval()
    else:
        est = estimator.train_est(D, seed, epochs=1 if args.quick else 6)
        if not args.quick:
            torch.save(est.state_dict(), path)
    r0x, r0y, err, lv, ct = estimator.clean_variance(est, D)
    tag = '_quick' if args.quick else ''
    # main comparison: 8 methods
    out = ctrl.run_eval(est, r0x, r0y, seed=10000 + seed, n_ep=n_ep, methods=ctrl.METHODS)
    d = pd.DataFrame(out); d['seed'] = seed; d.to_csv(os.path.join(RES, f'eval_seed{seed}{tag}.csv'), index=False)
    # supplementary run: IAKF baseline and contact time
    out = ctrl.run_eval(est, r0x, r0y, seed=10000 + seed, n_ep=n_ep, methods=['iakf', 'daf', 'daf_noSched'])
    d = pd.DataFrame(out); d['seed'] = seed; d.to_csv(os.path.join(RES, f'eval2_seed{seed}{tag}.csv'), index=False)
    print('seed', seed, 'done', flush=True)
