"""federated.py - linear + MLP models, FedAvg, centralized baselines."""
import copy
import numpy as np
import torch
import torch.nn as nn
from data import SCALE


# ---------------------------------------------------------------- linear
def local_train_linear(w, X, y, epochs=2, lr=0.01, batch=256):
    w = w.copy()
    for _ in range(epochs):
        idx = np.random.permutation(len(X))
        for s in range(0, len(X), batch):
            b = idx[s:s + batch]
            grad = 2 * X[b].T @ (X[b] @ w - y[b]) / len(b)
            norm = np.linalg.norm(grad)
            if norm > 5:                      # gradient clipping
                grad = grad * 5 / norm
            w -= lr * grad
    return w


def mae_linear(w, X, y):
    return SCALE * np.mean(np.abs(X @ w - y))


def fedavg_linear(clients, rounds=20, epochs=2, seed=42, verbose=True):
    np.random.seed(seed)
    n_params = clients[0][0].shape[1]
    X_te = np.vstack([c[2] for c in clients])
    y_te = np.concatenate([c[3] for c in clients])
    w_global = np.zeros(n_params)
    total_bytes = 0
    for r in range(1, rounds + 1):
        local_ws, sizes = [], []
        for Xtr, ytr, _, _ in clients:
            local_ws.append(local_train_linear(w_global, Xtr, ytr, epochs=epochs,
                                               lr=0.01 * (0.9 ** (r - 1))))
            sizes.append(len(Xtr))
        w_global = np.average(local_ws, axis=0, weights=sizes)
        total_bytes += len(clients) * 2 * n_params * 8      # float64, up + down
        if verbose and (r == 1 or r % 5 == 0):
            print(f"Round {r:2d} | Federated MAE: {mae_linear(w_global, X_te, y_te):.3f}")
    return w_global, total_bytes


def centralized_linear(clients):
    from sklearn.linear_model import LinearRegression
    X = np.vstack([c[0] for c in clients])
    y = np.concatenate([c[1] for c in clients])
    w = LinearRegression(fit_intercept=False).fit(X, y).coef_
    return w, X.size * 8                                    # bytes of raw data upload


# ------------------------------------------------------------------- MLP
def make_model(n_features):
    return nn.Sequential(nn.Linear(n_features, 64), nn.ReLU(),
                         nn.Linear(64, 32), nn.ReLU(),
                         nn.Linear(32, 1))


def to_tensors(clients):
    t = lambda a: torch.tensor(a, dtype=torch.float32)
    return [(t(a), t(b).unsqueeze(1), t(c), t(d).unsqueeze(1)) for a, b, c, d in clients]


def mlp_local_train(model, X, y, epochs=2, lr=1e-3, batch=256):
    model = copy.deepcopy(model)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.L1Loss()                                   # L1 loss = MAE
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        for s in range(0, len(X), batch):
            b = perm[s:s + batch]
            opt.zero_grad()
            loss_fn(model(X[b]), y[b]).backward()
            opt.step()
    return model


def mlp_mae(model, X, y):
    model.eval()
    with torch.no_grad():
        return SCALE * (model(X) - y).abs().mean().item()


def pooled_test(tclients):
    return torch.cat([c[2] for c in tclients]), torch.cat([c[3] for c in tclients])


def fedavg_mlp(tclients, rounds=10, local_epochs=2, lr=1e-3, half=False,
               seed=42, verbose=True):
    """FedAvg for the MLP. half=True simulates float16 download AND upload.
    Returns (global_model, history) where history = [(cumulative_KB, MAE), ...]."""
    torch.manual_seed(seed)
    n_features = tclients[0][0].shape[1]
    X_te, y_te = pooled_test(tclients)
    gm = make_model(n_features)
    n_w = sum(p.numel() for p in gm.parameters())
    up_bytes = 2 if half else 4
    down_bytes = 2 if half else 4
    sent, history = 0, []
    for r in range(1, rounds + 1):
        # what the clients receive (float16 if half=True)
        start = copy.deepcopy(gm)
        if half:
            start.load_state_dict({k: v.half().float() for k, v in gm.state_dict().items()})

        states, sizes = [], []
        for Xtr, ytr, _, _ in tclients:
            local = mlp_local_train(start, Xtr, ytr, epochs=local_epochs, lr=lr)
            st = local.state_dict()
            if half:
                st = {k: v.half().float() for k, v in st.items()}
            states.append(st)
            sizes.append(len(Xtr))
        total = sum(sizes)
        avg = {k: sum(st[k] * (sz / total) for st, sz in zip(states, sizes))
               for k in states[0]}
        gm.load_state_dict(avg)
        sent += len(tclients) * n_w * (down_bytes + up_bytes)   # download + upload
        mae = mlp_mae(gm, X_te, y_te)
        history.append((sent / 1024, mae))
        if verbose:
            print(f"MLP Round {r:2d} | Federated MAE: {mae:.3f}")
    return gm, history


def centralized_mlp(tclients, epochs=20, lr=1e-3, seed=42):
    torch.manual_seed(seed)
    n_features = tclients[0][0].shape[1]
    X = torch.cat([c[0] for c in tclients])
    y = torch.cat([c[1] for c in tclients])
    return mlp_local_train(make_model(n_features), X, y, epochs=epochs, lr=lr)
