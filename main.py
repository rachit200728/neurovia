"""main.py - full pipeline: data -> FedAvg (linear + MLP) -> centralized -> results.

Run:  python main.py
Also saves everything the dashboard needs in results/ (results.json, predictions.npz).
"""
import json
import os
import numpy as np
import torch

from data import load_df, get_clients, naive_mae, SCALE, WINDOW, SENSORS_PER_CLIENT
from federated import (fedavg_linear, centralized_linear, mae_linear,
                       to_tensors, fedavg_mlp, centralized_mlp, mlp_mae, pooled_test)

os.makedirs("results", exist_ok=True)

df = load_df()
clients = get_clients(df)
naive = naive_mae(clients)
X_te = np.vstack([c[2] for c in clients])
y_te = np.concatenate([c[3] for c in clients])

# ---------------- Linear: Federated vs Centralized ----------------
print("\n=== Linear model (30 min ahead) ===")
w_fed, fed_bytes = fedavg_linear(clients, rounds=20)
w_cen, cen_bytes = centralized_linear(clients)
lin_fed_mae = mae_linear(w_fed, X_te, y_te)
lin_cen_mae = mae_linear(w_cen, X_te, y_te)
print("Naive MAE:       ", round(naive, 3))
print("Centralized MAE: ", round(lin_cen_mae, 3))
print("Federated MAE:   ", round(lin_fed_mae, 3))
print("Federated communication:", round(fed_bytes / 1024, 1), "KB")
print("Centralized (raw data upload):", round(cen_bytes / 1024 / 1024, 1), "MB")

# ---------------- MLP: Federated vs Centralized ----------------
print("\n=== MLP (L1 loss, 30 min ahead) ===")
tclients = to_tensors(clients)
X_t, y_t = pooled_test(tclients)
rounds, local_epochs = 10, 2
gm, hist = fedavg_mlp(tclients, rounds=rounds, local_epochs=local_epochs)
cm = centralized_mlp(tclients, epochs=rounds * local_epochs)

mlp_fed_mae = mlp_mae(gm, X_t, y_t)
mlp_cen_mae = mlp_mae(cm, X_t, y_t)
print("\nNaive MAE:           ", round(naive, 3))
print("Centralized MLP MAE: ", round(mlp_cen_mae, 3))
print("Federated MLP MAE:   ", round(mlp_fed_mae, 3))
print("Federated MLP communication:", round(hist[-1][0], 1), "KB")

print("\n--- Per-client MLP MAE ---")
per_client = []
for k, (_, _, Xk, yk) in enumerate(tclients):
    f, c = mlp_mae(gm, Xk, yk), mlp_mae(cm, Xk, yk)
    per_client.append({"client": k + 1,
                       "naive": SCALE * float(yk.abs().mean()),
                       "federated": f, "centralized": c})
    print(f"Client {k+1} | Federated: {f:.3f} | Centralized: {c:.3f}")

# ---------------- Save for the dashboard ----------------
results = {
    "horizon_min": 30,
    "naive_mae": float(naive),
    "linear": {"federated_mae": float(lin_fed_mae), "centralized_mae": float(lin_cen_mae),
               "federated_kb": fed_bytes / 1024},
    "mlp": {"federated_mae": float(mlp_fed_mae), "centralized_mae": float(mlp_cen_mae),
            "federated_kb": float(hist[-1][0]), "rounds": rounds,
            "local_epochs": local_epochs},
    "raw_data_upload_kb": cen_bytes / 1024,
    "mlp_history": [[float(a), float(b)] for a, b in hist],
    "per_client": per_client,
}
with open("results/results.json", "w") as f:
    json.dump(results, f, indent=2)


def mlp_predict(model, X):
    model.eval()
    with torch.no_grad():
        return model(X).numpy().ravel()


# Actual vs predicted readings for location 1 (first 7 days of the test period)
n = 2016
Xk, yk = clients[0][2][:n], clients[0][3][:n]
level_idx = (WINDOW - 1) * SENSORS_PER_CLIENT          # position of the "level" feature
last = Xk[:, level_idx] * SCALE + 60                   # last known reading
Xk_t = tclients[0][2][:n]
np.savez("results/predictions.npz",
         actual=last + SCALE * yk,
         naive=last,
         federated=last + SCALE * mlp_predict(gm, Xk_t),
         centralized=last + SCALE * mlp_predict(cm, Xk_t))
print("\nSaved results/results.json and results/predictions.npz")
