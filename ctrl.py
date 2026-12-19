import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, torch
import sim

METHODS = ['direct', 'fixed', 'kf', 'daf', 'daf_noAR', 'daf_noGate', 'daf_noSched', 'daf_noF']
K_NOM = sim.KC[1] * 5000.0 / (sim.KC[1] + 5000.0)   # nominal effective stiffness (N/m)
SIG0 = 0.005                                         # reliability scale (m)


def tile_batch(base, k):
    """Repeat every episode parameter of a Batch k times (one block per method)."""
    b = base
    for name in ['task', 'ctype', 'sev', 'ys', 'ks', 'cs', 'v', 'x0', 'q', 'qd', 'tau', 'ref',
                 'Fn', 'Ft', 'tau_prev', 'occ_pos', 'occ_v']:
        a = getattr(b, name)
        setattr(b, name, np.concatenate([a] * k, 0).copy())
    b.texture = np.concatenate([b.texture] * k, 0)
    b.n = len(b.task)
    return b


def run_eval(est, R0x, R0y, seed=12345, n_ep=50, conds=None, methods=METHODS, record=False):
    conds = conds or [(-1, 0)] + [(c, s) for c in range(5) for s in (1, 2, 3)]
    task = []; ct = []; sv = []
    for k in range(3):
        for (c, s) in conds:
            task += [k] * n_ep; ct += [c] * n_ep; sv += [s] * n_ep
    nb = len(task)
    b = sim.Batch(np.array(task), np.array(ct), np.array(sv), seed)
    M = len(methods)
    b = tile_batch(b, M)
    n = b.n; T = sim.T_STEPS; dt = sim.DTC
    meth = np.repeat(np.arange(M), nb)
    is_ = {m: (meth == i) for i, m in enumerate(methods)}
    adaptiveR = np.isin(meth, [methods.index(m) for m in methods if m in ('daf', 'daf_noGate', 'daf_noSched', 'daf_noF')])
    gate = np.isin(meth, [methods.index(m) for m in methods if m in ('daf', 'daf_noAR', 'daf_noSched', 'daf_noF')])
    sched = np.isin(meth, [methods.index(m) for m in methods if m in ('daf', 'daf_noAR', 'daf_noGate', 'daf_noF')])
    useF = ~np.isin(meth, [methods.index(m) for m in methods if m in ('direct', 'daf_noF')])
    kfm = np.isin(meth, [methods.index(m) for m in methods if m.startswith('daf') or m in ('kf', 'iakf')])
    iak = meth == methods.index('iakf') if 'iakf' in methods else np.zeros(n, bool)
    direct = meth == methods.index('direct') if 'direct' in methods else np.zeros(n, bool)
    fixed = meth == methods.index('fixed') if 'fixed' in methods else np.zeros(n, bool)

    xh = np.zeros(n); vh = np.zeros(n); P = np.zeros((n, 2, 2)); yh = np.zeros(n); Py = np.zeros(n)
    contact = np.zeros(n, bool)
    Cx = np.full(n, R0x); Cy = np.full(n, R0y)   # innovation-covariance estimates for the IAKF baseline
    X = np.zeros((T, n)); TX = np.zeros((T, n)); FN = np.zeros((T, n)); TAU = np.zeros((T, n, 2))
    XH = np.zeros((T, n)); REL = np.zeros((T, n)); ACC = np.zeros((T, n))
    q_acc = 0.5 ** 2   # process noise on target acceleration (m/s^2)^2
    Fmat = np.array([[1, dt], [0, 1]]); Qm = q_acc * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
    est.eval()
    for t in range(T):
        img = b.render()
        with torch.no_grad():
            mu, lv = est(torch.from_numpy(img[:, None]))
        mu = mu.numpy().astype(float); lv = lv.numpy().astype(float)
        zx = mu[:, 0] / 5 + 0.55; zy = mu[:, 1] / 20 - 0.30
        s2x = np.exp(lv[:, 0]) / 25.0; s2y = np.exp(lv[:, 1]) / 400.0
        Rx = np.where(adaptiveR, s2x, R0x); Ry = np.where(adaptiveR, s2y, R0y)
        prop, force = b.sensors(); Fm = force[:, 0] * 10.0
        p = b.ee()
        if t == 0:
            xh = zx.copy(); yh = zy.copy(); vh[:] = 0
            P[:, 0, 0] = Rx; P[:, 1, 1] = 0.1 ** 2; Py = Ry.copy()
        else:
            # --- predict (KF-type methods) ---
            xh_p = xh + vh * dt
            P = np.einsum('ij,njk,lk->nil', Fmat, P, Fmat) + Qm
            # IAKF: R from the innovation covariance (Mehra; Mohamed & Schwarz), EMA with weight 0.1
            Rx = np.where(iak, np.maximum(Cx - P[:, 0, 0], 0.25 * R0x), Rx); Ry = np.where(iak, np.maximum(Cy - Py, 0.25 * R0y), Ry)
            S = P[:, 0, 0] + Rx; innov = zx - xh_p
            Cx = np.where(iak, 0.9 * Cx + 0.1 * innov ** 2, Cx)
            nis = innov ** 2 / S
            accept = np.where(gate, nis < 9.0, True)
            Kx = np.where(accept, P[:, 0, 0] / S, 0.0); Kv = np.where(accept, P[:, 1, 0] / S, 0.0)
            xk = xh_p + Kx * innov; vk = vh + Kv * innov
            Pk = P.copy()
            Pk[:, 0, 0] = P[:, 0, 0] - Kx * P[:, 0, 0]; Pk[:, 0, 1] = P[:, 0, 1] - Kx * P[:, 0, 1]
            Pk[:, 1, 0] = P[:, 1, 0] - Kv * P[:, 0, 0]; Pk[:, 1, 1] = P[:, 1, 1] - Kv * P[:, 0, 1]
            Sy = Py + Ry; iny = zy - yh; Cy = np.where(iak, 0.9 * Cy + 0.1 * iny ** 2, Cy); acy = np.where(gate, iny ** 2 / Sy < 9.0, True)
            Ky = np.where(acy, Py / Sy, 0.0); yk = yh + Ky * iny; Pyk = (1 - Ky) * Py + 1e-8
            # fixed-gain alpha-beta filter
            xa = xh_p + 0.3 * (zx - xh_p); va = vh + 0.05 / dt * (zx - xh_p); ya = yh + 0.1 * (zy - yh)
            xh = np.where(kfm, xk, np.where(fixed, xa, zx))
            vh = np.where(kfm, vk, np.where(fixed, va, 0.0))
            yh = np.where(kfm, yk, np.where(fixed, ya, zy))
            P = np.where(kfm[:, None, None], Pk, P); Py = np.where(kfm, Pyk, Py)
            ACC[t] = accept
        rel = np.where(kfm, SIG0 ** 2 / (SIG0 ** 2 + P[:, 0, 0]), 1.0)
        # --- action (task-space reference increments) ---
        dx = np.clip(xh + vh * dt - b.ref[:, 0], -sim.A_MAX, sim.A_MAX)
        contact = np.where(useF, Fm > 1.0, False)
        near = np.abs(p[:, 0] - xh) < 0.015
        margin = np.where(sched, np.minimum(2 * np.sqrt(Py), 0.02), 0.0)
        hover = np.clip((yh + 0.06 + margin) - b.ref[:, 1], -sim.A_MAX, sim.A_MAX)
        # descent speed: nominal 4 mm/step; scheduled = scaled by reliability and slowed near estimated surface
        dist = p[:, 1] - yh
        v_s = np.where(sched, 0.004 * np.clip(rel, 0.5, 1.0) * np.clip(dist / (0.02 + margin), 0.4, 1.0), 0.004)
        ok_desc = near
        force_dy = np.clip(-0.0005 * (sim.F_STAR - Fm), -0.003, 0.003)
        # position-only methods: descend to the depth that gives F* on the nominal surface, then hold
        y_goal = yh - sim.F_STAR / K_NOM
        pos_dy = np.clip(y_goal - b.ref[:, 1], -v_s, v_s)
        dy = np.where(useF,
                      np.where(contact, force_dy, np.where(ok_desc, -v_s, hover)),
                      np.where(ok_desc, pos_dy, hover))
        b.step(np.stack([dx, dy], 1))
        X[t] = b.ee()[:, 0]; TX[t] = b.target(); FN[t] = b.Fn; TAU[t] = b.tau; XH[t] = xh; REL[t] = rel
    # ---- metrics ----
    task = b.task
    succ = np.zeros(n, bool); perr = np.zeros(n)
    for k in range(3):
        m = task == k
        if k != 1:
            ex = np.abs(X[-25:, m] - TX[-25:, m]).mean(0); ef = np.abs(FN[-25:, m].mean(0) - sim.F_STAR); s_ = (ex < 0.01) & (ef < 2)
        else:
            ex = np.sqrt(((X[100:, m] - TX[100:, m]) ** 2).mean(0)); fr = (np.abs(FN[100:, m] - sim.F_STAR) < 3).mean(0); s_ = (ex < 0.015) & (fr >= 0.8)
        succ[m] = s_; perr[m] = ex
    peak = FN.max(0)
    trate = np.sqrt(((np.diff(TAU, axis=0) / dt) ** 2).sum(-1)).mean(0)
    fin_force = FN[-25:].mean(0)
    est_err = np.abs(XH[-25:] - TX[-25:]).mean(0)
    hit = FN > 1.0
    t_contact = np.where(hit.any(0), hit.argmax(0) * dt, np.nan)
    out = dict(method=np.array(methods)[meth], task=task, ctype=b.ctype, sev=b.sev, success=succ,
               pos_err_mm=perr * 1000, peak_force=peak, torque_rate=trate, final_force=fin_force,
               est_err_mm=est_err * 1000, rel_mean=REL.mean(0), accept_rate=ACC[1:].mean(0), contact_time=t_contact)
    if record:
        return out, dict(X=X, TX=TX, FN=FN, XH=XH, REL=REL, TAU=TAU, meth=meth, task=task, ct=b.ctype, sv=b.sev)
    return out
