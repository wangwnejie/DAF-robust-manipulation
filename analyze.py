import os, json, glob, numpy as np, pandas as pd
from scipy.stats import wilcoxon
W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
files = sorted(glob.glob(W + "/results/eval_seed*.csv"))
d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
d['clean'] = d.ctype == -1
seeds = sorted(d.seed.unique())
NAMES = {'direct': 'Direct visual', 'fixed': 'Fixed-gain fusion', 'kf': 'Standard KF', 'daf': 'DAF (proposed)',
         'daf_noAR': 'DAF w/o adaptive R', 'daf_noGate': 'DAF w/o gating', 'daf_noSched': 'DAF w/o scheduling', 'daf_noF': 'DAF w/o force'}
CT = ['Blur', 'Noise', 'Occlusion', 'Low light', 'Dropout']
order = list(NAMES)

def seedstat(sub, col, fn='mean'):
    s = sub.groupby(['method', 'seed'])[col].agg(fn).unstack()
    return s.mean(1), s.std(1, ddof=1)

res = {}
cor = d[~d.clean]; cln = d[d.clean]
tab = {}
for col, src, fn in [('success', cln, 'mean'), ('success', cor, 'mean'), ('pos_err_mm', cor, 'median'),
                     ('est_err_mm', cor, 'median'), ('peak_force', cor, 'mean'), ('torque_rate', cor, 'mean'),
                     ('peak_force', cln, 'mean'), ('torque_rate', cln, 'mean')]:
    m, s = seedstat(src, col, fn)
    key = f"{col}_{'clean' if src is cln else 'cor'}_{fn}"
    tab[key] = {k: (float(m[k]), float(s[k])) for k in order}
# per corruption type and severity success (mean over seeds)
ts = cor.groupby(['method', 'seed', 'ctype', 'sev']).success.mean().reset_index()
ts_m = ts.groupby(['method', 'ctype', 'sev']).success.agg(['mean', 'std']).reset_index()
ts_m.to_csv(W + "/results/success_by_type_sev.csv", index=False)
# per task
tk = cor.groupby(['method', 'seed', 'task']).success.mean().groupby(['method', 'task']).agg(['mean', 'std']).reset_index()
# paired Wilcoxon over cells (task x ctype x sev x seed)
cell = cor.groupby(['method', 'seed', 'task', 'ctype', 'sev']).agg(success=('success', 'mean'), peak=('peak_force', 'mean'), tr=('torque_rate', 'mean')).reset_index()
piv = {c: cell.pivot_table(index=['seed', 'task', 'ctype', 'sev'], columns='method', values=c) for c in ['success', 'peak', 'tr']}
tests = {}
for a, b, c in [('daf', 'kf', 'success'), ('daf', 'fixed', 'success'), ('daf', 'direct', 'success'), ('daf', 'daf_noAR', 'success'),
                ('daf', 'daf_noGate', 'success'), ('daf', 'daf_noSched', 'success'), ('daf', 'daf_noF', 'success'),
                ('daf', 'daf_noSched', 'peak'), ('daf', 'kf', 'peak'), ('daf', 'daf_noSched', 'tr'), ('daf', 'kf', 'tr')]:
    x = piv[c][a]; y = piv[c][b]; diff = x - y
    st = wilcoxon(x, y, zero_method='wilcox')
    tests[f"{a}_vs_{b}_{c}"] = dict(n=int(len(diff)), mean_diff=float(diff.mean()), median_diff=float(diff.median()),
                                   p=float(st.pvalue), wins=int((diff > 0).sum()), losses=int((diff < 0).sum()))
# clean-only peak force/torque, and peak force over 15 N fraction
over = cor.assign(o=cor.peak_force > 15).groupby(['method', 'seed']).o.mean().groupby('method').agg(['mean', 'std'])
# calibration
cal = []
for f in sorted(glob.glob(W + "/results/calib_seed*.npz")):
    c = np.load(f); e = np.abs(c['err'][:, 0]) / 5 * 1000; s = np.exp(0.5 * c['lv'][:, 0]) / 5 * 1000
    cal.append(pd.DataFrame(dict(seed=int(f[-5]), abs_err=e, sigma=s, ct=c['ct'], sv=c['sv'])))
cal = pd.concat(cal)
from scipy.stats import spearmanr
rho = spearmanr(cal.sigma, cal.abs_err).statistic
cov = float((cal.abs_err < 2 * cal.sigma).mean())
sig_by = cal.groupby(['ct', 'sv']).agg(err_med=('abs_err', 'median'), sig_med=('sigma', 'median')).reset_index()
out = dict(seeds=[int(s) for s in seeds], n_episodes=int(len(d)), tab=tab, tests=tests,
           over15={k: (float(over.loc[k, 'mean']), float(over.loc[k, 'std'])) for k in order},
           task={f"{r.method}|{int(r.task)}": (float(r['mean']), float(r['std'])) for _, r in tk.iterrows()},
           type_sev={f"{r.method}|{int(r.ctype)}|{int(r.sev)}": (float(r['mean']), float(r['std'])) for _, r in ts_m.iterrows()},
           calib=dict(spearman=float(rho), coverage_2sigma=cov,
                      by=[dict(ct=int(r.ct), sv=int(r.sv), err=float(r.err_med), sig=float(r.sig_med)) for _, r in sig_by.iterrows()]))
json.dump(out, open(W + "/results/summary.json", "w"), indent=1)
