"""PyTorch MLP, with architecture and training settings tuned by Bayesian optimization (Optuna TPE).

Tuning uses an inner 85/15 split of the TRAINING set; the validation set is touched once at the end.
"""
import sys
import time

import numpy as np
import optuna
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "src")
from common import RES, save  # noqa: E402
from data import load_features  # noqa: E402

torch.set_num_threads(2)
N_TRIALS = int(sys.argv[1]) if len(sys.argv) > 1 else 15
Xtr, Xva, ytr, yva, Xte, _, _ = load_features("extended")
sc = StandardScaler().fit(Xtr)
Xtr_s, Xva_s, Xte_s = (sc.transform(a).astype(np.float32) for a in (Xtr, Xva, Xte))
ymu, ysd = ytr.mean(), ytr.std()


def make_net(d_in, width, depth, dropout):
    layers, d = [], d_in
    for i in range(depth):
        w = max(32, width // (2 ** i))  # tapering widths, e.g. 512-256-128
        layers += [nn.Linear(d, w), nn.BatchNorm1d(w), nn.SiLU(), nn.Dropout(dropout)]
        d = w
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)


def train(Xa, ya, Xb, yb, width, depth, dropout, lr, wd, batch=512, max_epochs=150, patience=15, seed=0):
    torch.manual_seed(seed)
    net = make_net(Xa.shape[1], width, depth, dropout)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
    Xa_t, Xb_t = torch.from_numpy(Xa), torch.from_numpy(Xb)
    ya_t = torch.from_numpy(((ya - ymu) / ysd).astype(np.float32))[:, None]
    best, best_state, bad = np.inf, None, 0
    for ep in range(max_epochs):
        net.train()
        perm = torch.randperm(len(Xa_t))
        for i in range(0, len(perm), batch):
            j = perm[i:i + batch]
            if len(j) < 2:
                continue
            opt.zero_grad()
            loss = nn.functional.smooth_l1_loss(net(Xa_t[j]), ya_t[j], beta=0.5)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pb = net(Xb_t).numpy().ravel() * ysd + ymu
        mae = np.abs(pb - yb).mean()
        sched.step(mae)
        if mae < best - 1e-4:
            best, bad = mae, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, best, ep + 1


def predict(net, X):
    with torch.no_grad():
        return net(torch.from_numpy(X)).numpy().ravel() * ysd + ymu


Xa, Xb, ya, yb = train_test_split(Xtr_s, ytr, test_size=0.15, random_state=0)


def objective(trial):
    net, mae, ep = train(Xa, ya, Xb, yb,
                         width=trial.suggest_categorical("width", [128, 256, 512]),
                         depth=trial.suggest_int("depth", 2, 4),
                         dropout=trial.suggest_float("dropout", 0.0, 0.3),
                         lr=trial.suggest_float("lr", 3e-4, 3e-3, log=True),
                         wd=trial.suggest_float("wd", 1e-6, 1e-2, log=True),
                         max_epochs=80, patience=10)
    trial.set_user_attr("epochs", ep)
    return mae


t = time.time()
optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=N_TRIALS, callbacks=[lambda s, tr: print(
    f"  trial {tr.number:2d} inner_mae={tr.value:.4f} best={s.best_value:.4f} {tr.params}", flush=True)])
bp = study.best_params
# final model: longer training, early stopping on the same inner holdout
net, inner_mae, ep = train(Xa, ya, Xb, yb, **bp, max_epochs=300, patience=25)
n_params = sum(p.numel() for p in net.parameters())
save("pytorch_mlp", yva, predict(net, Xva_s),
     {"inner_mae": float(inner_mae), "epochs": ep, "n_params": n_params, "params": bp, "n_trials": N_TRIALS,
      "search_s": time.time() - t}, predict(net, Xte_s))
torch.save(net.state_dict(), RES / "pytorch_mlp.pt")
