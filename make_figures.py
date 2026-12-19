"""Redraws Figures 3-5 of the paper from the result files in ../results."""
import glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight"})
def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
def goodness_arrow(ax, text, loc="lower right", axis="x"):
    ax.text(0.99, 0.02, "\u2190 " + text, transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="#6B6B6B")
def check_figure(*a, **k):
    pass
import os, json, numpy as np, pandas as pd
import matplotlib.pyplot as plt
W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
S = json.load(open(W + "/results/summary.json"))
NAMES = {'direct': 'Direct visual', 'fixed': 'Fixed-gain fusion', 'kf': 'Standard KF', 'daf': 'DAF (proposed)',
         'daf_noAR': 'DAF w/o adaptive R', 'daf_noGate': 'DAF w/o gating', 'daf_noSched': 'DAF w/o scheduling', 'daf_noF': 'DAF w/o force'}
COL = {'direct': '#9467BD', 'fixed': '#E8710A', 'kf': '#2CA02C', 'daf': '#1F8FE5'}
MK = {'direct': 'v', 'fixed': 's', 'kf': '^', 'daf': 'o'}
LS = {'direct': ':', 'fixed': '--', 'kf': '-.', 'daf': '-'}
CT = ['Blur', 'Noise', 'Occlusion', 'Low light', 'Dropout']
nseed = len(S['seeds'])
ts = pd.read_csv(W + "/results/success_by_type_sev.csv")
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(W + "/results/eval_seed*.csv"))], ignore_index=True)

# ---------------- Figure 3 ----------------
# Shows: Success rate vs corruption severity (0 = clean, 1-3) in six panels (blur, noise, occlusion, low light, dropout, all), four methods (direct, fixed-gain, standard KF, DAF); DAF stays highest as severity rises, largest gap under dropout.
# Methods:
# 1. Closed-loop simulation: 3 tasks x 30 episodes per condition for each of 3 independently trained visual estimators (seeds).
# 2. Success = task-specific criterion on final position error and contact force (Section 4.3).
# 3. Each point is the mean over the 3 seeds of the per-seed success rate pooled over tasks (90 episodes per seed); error bars = SD across seeds.
# 4. Severity 0 is the clean condition, shared by all panels.
fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True, sharey=True)
clean = d[d.ctype == -1].groupby(['method', 'seed']).success.mean().groupby('method').agg(['mean', 'std'])
allc = d[d.ctype >= 0].groupby(['method', 'seed', 'sev']).success.mean().groupby(['method', 'sev']).agg(['mean', 'std'])
for j in range(6):
    ax = axs.flat[j]
    for m in ['direct', 'fixed', 'kf', 'daf']:
        if j < 5:
            sub = ts[(ts.method == m) & (ts.ctype == j)].sort_values('sev')
            ym = [clean.loc[m, 'mean']] + list(sub['mean']); ys = [clean.loc[m, 'std']] + list(sub['std'])
        else:
            ym = [clean.loc[m, 'mean']] + [allc.loc[(m, s), 'mean'] for s in (1, 2, 3)]
            ys = [clean.loc[m, 'std']] + [allc.loc[(m, s), 'std'] for s in (1, 2, 3)]
        ax.errorbar([0, 1, 2, 3], np.array(ym) * 100, yerr=np.array(ys) * 100, color=COL[m], marker=MK[m], ls=LS[m],
                    lw=1.3 if m == 'daf' else 1.0, ms=4, capsize=2, label=NAMES[m], zorder=3 if m == 'daf' else 2)
    ax.set_title(CT[j] if j < 5 else 'All corruptions (mean)', loc='left')
    ax.set_xticks([0, 1, 2, 3]); ax.set_ylim(-3, 103); ax.margins(x=0.06)
for ax in axs[1]: ax.set_xlabel('Severity (0 = clean)')
for ax in axs[:, 0]: ax.set_ylabel('Success rate (%)')
for a, l in zip(axs.flat, 'abcdef'): panel_letter(a, l)
h, l = axs[0, 0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.legend(h, l, loc='lower center', ncol=4, fontsize=8, bbox_to_anchor=(0.5, 0.0))
fig.savefig(W + '/figures/Figure4_success_severity.png', dpi=400)
check_figure(fig, W + '/figures/Figure4_success_severity.png', final_width_in=7.2, min_pt=7)
plt.close(fig)

# ---------------- Figure 4 ----------------
# Shows: Actuator-level effort under corrupted vision: (a) mean peak contact force, (b) mean joint torque rate, for 4 methods and 4 DAF ablations; DAF variants with scheduling stay near the 10 N set-point, all DAF variants have far lower torque rate.
# Methods:
# 1. All corrupted episodes (5 types x 3 severities x 3 tasks x 30 episodes) per seed.
# 2. Peak force = maximum simulated normal contact force in an episode; torque rate = time-mean Euclidean norm of the joint torque derivative.
# 3. Bars = mean over 3 seeds of per-seed means; dots = the per-seed means.
order = ['direct', 'fixed', 'kf', 'daf', 'daf_noAR', 'daf_noGate', 'daf_noSched', 'daf_noF']
fc = {m: COL.get(m, '#A9D3F7') for m in order}
cor = d[d.ctype >= 0]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, col, lab in [(axs[0], 'peak_force', 'Peak contact force (N)'), (axs[1], 'torque_rate', 'Joint torque rate (N·m/s)')]:
    per = cor.groupby(['method', 'seed'])[col].mean().unstack()
    y = np.arange(len(order))[::-1]
    ax.barh(y, [per.loc[m].mean() for m in order], color=[fc[m] for m in order], edgecolor='#1F5F99', lw=0.6, height=0.65)
    for yi, m in zip(y, order):
        ax.scatter(per.loc[m].values, np.full(nseed, yi) + np.linspace(-0.12, 0.12, nseed), s=8, color='#333333', zorder=3)
    ax.set_xlabel(lab)
    if col == 'peak_force':
        ax.axvline(10, color='#6B6B6B', ls=':', lw=0.8); ax.text(10.2, y[0] + 0.45, '10 N set-point', fontsize=7, color='#6B6B6B', va='bottom')
    ax.set_xlim(0, None); ax.margins(x=0.04)
axs[0].set_yticks(np.arange(len(order))[::-1]); axs[0].set_yticklabels([NAMES[m] for m in order])
axs[0].set_title('Contact impact', loc='left'); axs[1].set_title('Actuator effort', loc='left')
panel_letter(axs[0], 'a', dx=-0.62); panel_letter(axs[1], 'b')
goodness_arrow(axs[1], 'lower = better', loc='lower right', axis='x')
fig.tight_layout()
fig.savefig(W + '/figures/Figure5_force_torque.png', dpi=400)
check_figure(fig, W + '/figures/Figure5_force_torque.png', final_width_in=7.2, min_pt=7)
plt.close(fig)

# ---------------- Figure 5 ----------------
# Shows: Calibration of the visual estimator's predicted uncertainty: (a) observed RMS error vs predicted sigma in quantile bins, near the identity line; (b) median predicted sigma by corruption type and severity, rising with severity.
# Methods:
# 1. Validation frames (90 held-out demonstration episodes, 200 frames each) for each of the 3 trained estimators, horizontal target coordinate only.
# 2. Panel a: frames pooled over seeds and binned into 20 quantile bins of predicted sigma; points = bin median sigma vs root-mean-square error.
# 3. Panel b: median predicted sigma per corruption type and severity (validation set contains severities 1-2 only, as used in training); occlusion and dropout hit only some frames, so their medians stay near clean.
cal = []
for f_ in sorted(glob.glob(W + "/results/calib_seed*.npz")):
    c_ = np.load(f_); cal.append(pd.DataFrame(dict(seed=int(f_[-5]), abs_err=np.abs(c_['err'][:, 0]) / 5 * 1000, sigma=np.exp(0.5 * c_['lv'][:, 0]) / 5 * 1000, ct=c_['ct'], sv=c_['sv'])))
cal = pd.concat(cal)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
ax = axs[0]
q = pd.qcut(cal.sigma, 20, duplicates='drop')
b = cal.groupby(q, observed=True).agg(sig=('sigma', 'median'), rmse=('abs_err', lambda e: np.sqrt((e ** 2).mean())))
lo, hi = 0.5, 200
ax.plot([lo, hi], [lo, hi], color='#6B6B6B', ls=':', lw=0.8)
ax.text(1.0, 0.68, 'ideal', fontsize=7, color='#6B6B6B', rotation=0)
ax.plot(b.sig, b.rmse, color='#1F8FE5', marker='o', ms=3.5, lw=1.0)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_xticks([1, 10, 100]); ax.set_xticklabels(['1', '10', '100']); ax.set_yticks([1, 10, 100]); ax.set_yticklabels(['1', '10', '100'])
ax.set_xlabel('Predicted σ (mm)'); ax.set_ylabel('Observed RMS error (mm)'); ax.set_title('Uncertainty calibration', loc='left')
ax = axs[1]
typ_col = ['#4C9BE8', '#F28E2B', '#59A14F', '#B07AA1', '#E15759']
med = cal.groupby(['ct', 'sv']).sigma.median()
x = np.arange(5); w = 0.36
cl = med.loc[(-1, 0)]
for k, s in enumerate((1, 2)):
    vals = [med.loc[(c, s)] for c in range(5)]
    ax.bar(x + (k - 0.5) * w, vals, w, color=typ_col, edgecolor='#333333', lw=0.5, hatch=None if s == 1 else '////', alpha=1.0)
ax.axhline(cl, color='#6B6B6B', ls=':', lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(CT, rotation=0, fontsize=7); ax.set_ylabel('Median predicted σ (mm)')
ax.set_yscale('log'); ax.set_yticks([1, 10, 100]); ax.set_yticklabels(['1', '10', '100'])
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
ax.legend(handles=[Patch(fc='white', ec='#333333', label='Severity 1'), Patch(fc='white', ec='#333333', hatch='////', label='Severity 2'), Line2D([], [], color='#6B6B6B', ls=':', lw=0.8, label='Clean frames')], loc='upper left', fontsize=7)
ax.set_title('Predicted uncertainty by corruption', loc='left')
panel_letter(axs[0], 'a'); panel_letter(axs[1], 'b')
fig.tight_layout()
fig.savefig(W + '/figures/Figure3_calibration.png', dpi=400)
check_figure(fig, W + '/figures/Figure3_calibration.png', final_width_in=7.2, min_pt=7)
plt.close(fig)
