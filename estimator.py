"""Heteroscedastic CNN visual estimator: demonstration collection and training."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn as nn
import sim


class Est(nn.Module):
    """Maps a 32x32 image to (mean, log-variance) of the normalised target x and surface height."""
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, 16, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(16, 32, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(32, 32, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Flatten(), nn.Linear(512, 64), nn.ReLU(), nn.Linear(64, 4))

    def forward(self, x):
        o = self.f(x)
        return o[:, :2], o[:, 2:].clamp(-12, 3)


def collect(n_per_task=300, seed=1, noise=0.0015):
    """Expert demonstrations; 40% clean episodes, 60% corrupted at severity 1 or 2 (severity 3 is never seen)."""
    rng = np.random.default_rng(seed)
    task = np.repeat([0, 1, 2], n_per_task); n = len(task)
    clean = rng.random(n) < 0.4
    ctype = np.where(clean, -1, rng.integers(0, 5, n)); sev = np.where(clean, 0, rng.integers(1, 3, n))
    b = sim.Batch(task, ctype, sev, seed)
    T = sim.T_STEPS
    D = {'img': np.zeros((n, T, 32, 32), np.uint8), 'tgt': np.zeros((n, T, 2), np.float32)}
    for t in range(T):
        img = b.render(); a = b.expert()
        D['img'][:, t] = (img * 255).round().astype(np.uint8)
        D['tgt'][:, t] = np.stack([(b.target() - 0.55) * 5, (b.ys + 0.30) * 20], 1)
        b.step(a + rng.normal(0, noise, a.shape))
    D['task'] = task; D['ctype'] = ctype; D['sev'] = sev
    return D


def split(D):
    """Hold out the last 30 episodes of each task for validation (90 episodes)."""
    n = len(D['task']); per = n // 3
    val_ep = np.zeros(n, bool)
    for k in range(3):
        val_ep[(k + 1) * per - 30:(k + 1) * per] = True
    ep_id = np.repeat(np.arange(n), D['img'].shape[1])
    return np.where(~val_ep[ep_id])[0], np.where(val_ep[ep_id])[0]


def train_est(D, seed, epochs=6, bs=256):
    imgs = D['img'].reshape(-1, 1, 32, 32); tg = D['tgt'].reshape(-1, 2)
    tr_idx, _ = split(D)
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = Est(); opt = torch.optim.Adam(net.parameters(), 2e-3)
    nb = len(tr_idx) // bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * nb)
    for ep in range(epochs):
        perm = rng.permutation(tr_idx)
        for i in range(nb):
            idx = np.sort(perm[i * bs:(i + 1) * bs])
            x = torch.from_numpy(imgs[idx]).float() / 255.; y = torch.from_numpy(tg[idx])
            mu, lv = net(x); mse = (mu - y) ** 2
            # first epoch: MSE warm-up; then Gaussian negative log-likelihood
            L = mse.mean() if ep == 0 else (0.5 * (lv + mse / torch.exp(lv))).mean()
            opt.zero_grad(); L.backward(); opt.step(); sched.step()
    return net


def predict(net, x, bs=4096):
    net.eval(); M = []; V = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            mu, lv = net(torch.from_numpy(x[i:i + bs]).float() / 255.)
            M.append(mu.numpy()); V.append(lv.numpy())
    return np.concatenate(M), np.concatenate(V)


def clean_variance(net, D):
    """Fixed measurement variances (m^2) used by the standard KF: mean squared error on clean validation frames."""
    _, va = split(D)
    imgs = D['img'].reshape(-1, 1, 32, 32); tg = D['tgt'].reshape(-1, 2)
    mu, lv = predict(net, imgs[va]); err = mu - tg[va]
    ct = np.repeat(D['ctype'], D['img'].shape[1])[va]
    cl = ct == -1
    return float(((err[cl, 0] / 5) ** 2).mean()), float(((err[cl, 1] / 20) ** 2).mean()), err, lv, ct
