"""main.py - full pipeline: data -> FedAvg (linear + MLP) -> centralized -> results.

Run:  python main.py
"""
import numpy as np

from data import load_df, get_clients, naive_mae
from federated import (fedavg_linear, centralized_linear, mae_linear,
                       to_tensors, fedavg_mlp, centralized_mlp, mlp_mae, pooled_test)

df = load_df()
clients = get_clients(df)
naive = naive_mae(clients)
X_te = np.vstack([c[2] for c in clients])
y_te = np.concatenate([c[3] for c in clients])

# ---------------- Linear: Federated vs Centralized ----------------
print("\n=== Linear model (30 min ahead) ===")
w_fed, fed_bytes = fedavg_linear(clients, rounds=20)
w_cen, cen_bytes = centralized_linear(clients)
print("Naive MAE:       ", round(naive, 3))
print("Centralized MAE: ", round(mae_linear(w_cen, X_te, y_te), 3))
print("Federated MAE:   ", round(mae_linear(w_fed, X_te, y_te), 3))
print("Federated communication:", round(fed_bytes / 1024, 1), "KB")
print("Centralized (raw data upload):", round(cen_bytes / 1024 / 1024, 1), "MB")

# ---------------- MLP: Federated vs Centralized ----------------
print("\n=== MLP (L1 loss, 30 min ahead) ===")
tclients = to_tensors(clients)
X_t, y_t = pooled_test(tclients)
rounds, local_epochs = 10, 2
gm, hist = fedavg_mlp(tclients, rounds=rounds, local_epochs=local_epochs)
cm = centralized_mlp(tclients, epochs=rounds * local_epochs)

print("\nNaive MAE:           ", round(naive, 3))
print("Centralized MLP MAE: ", round(mlp_mae(cm, X_t, y_t), 3))
print("Federated MLP MAE:   ", round(mlp_mae(gm, X_t, y_t), 3))
print("Federated MLP communication:", round(hist[-1][0], 1), "KB")

print("\n--- Per-client MLP MAE ---")
for k, (_, _, Xk, yk) in enumerate(tclients):
    print(f"Client {k+1} | Federated: {mlp_mae(gm, Xk, yk):.3f} | "
          f"Centralized: {mlp_mae(cm, Xk, yk):.3f}")
