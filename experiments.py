"""experiments.py - communication-cost experiments (teammate's file).

Run on its own:   python experiments.py
Graphs are saved in the results/ folder (no windows to close).
"""
import json
import os
import numpy as np
import matplotlib.pyplot as plt

from data import load_df, get_clients, naive_mae
from federated import (to_tensors, fedavg_mlp, centralized_mlp, mlp_mae, pooled_test)

os.makedirs("results", exist_ok=True)


def compare_precision(tclients, rounds=20):
    """float32 vs float16 uploads: accuracy vs cumulative communication."""
    results = {}
    for name, half in [("float32 upload", False), ("float16 upload", True)]:
        _, hist = fedavg_mlp(tclients, rounds=rounds, half=half, verbose=False)
        results[name] = hist
        kb, mae = hist[-1]
        print(f"{name} | {rounds} rounds | MAE {mae:.3f} | {kb:.0f} KB")

    plt.figure(figsize=(8, 5))
    for name, h in results.items():
        plt.plot([a for a, _ in h], [b for _, b in h], label=name)
    plt.xlabel("Cumulative communication (KB)")
    plt.ylabel("MAE")
    plt.title("Federated MLP: accuracy vs communication")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/comm_precision.png", dpi=150)
    plt.close()
    return results


def seeds_experiment(tclients, seeds=(0, 1, 2), rounds=10, local_epochs=2):
    """Repeat Federated vs Centralized MLP over several seeds (mean +- std)."""
    X_te, y_te = pooled_test(tclients)
    fed, cen = [], []
    for s in seeds:
        gm, _ = fedavg_mlp(tclients, rounds=rounds, local_epochs=local_epochs,
                           seed=s, verbose=False)
        cm = centralized_mlp(tclients, epochs=rounds * local_epochs, seed=s)
        fed.append(mlp_mae(gm, X_te, y_te))
        cen.append(mlp_mae(cm, X_te, y_te))
        print(f"seed {s} | Federated {fed[-1]:.3f} | Centralized {cen[-1]:.3f}")
    print(f"Federated   MAE: {np.mean(fed):.3f} +- {np.std(fed):.3f}")
    print(f"Centralized MAE: {np.mean(cen):.3f} +- {np.std(cen):.3f}")
    return fed, cen


def local_epochs_experiment(tclients, epochs_list=(1, 2, 5), rounds=10):
    """More local epochs per round: accuracy vs communication."""
    print("local_epochs | final MAE | total KB")
    out = {}
    for e in epochs_list:
        _, hist = fedavg_mlp(tclients, rounds=rounds, local_epochs=e, verbose=False)
        kb, mae = hist[-1]
        out[e] = hist
        print(f"{e:>12} | {mae:9.3f} | {kb:8.0f}")

    plt.figure(figsize=(8, 5))
    for e, h in out.items():
        plt.plot(range(1, len(h) + 1), [b for _, b in h], label=f"{e} local epochs")
    plt.xlabel("Round")
    plt.ylabel("MAE")
    plt.title("Effect of local epochs")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/local_epochs.png", dpi=150)
    plt.close()
    return out


if __name__ == "__main__":
    df = load_df()
    clients = get_clients(df)
    tclients = to_tensors(clients)
    print("Naive MAE:", round(naive_mae(clients), 3))

    print("\n=== 1. float32 vs float16 ===")
    prec = compare_precision(tclients, rounds=20)

    print("\n=== 2. Seeds ===")
    fed, cen = seeds_experiment(tclients)

    print("\n=== 3. Local epochs ===")
    loc = local_epochs_experiment(tclients)

    # saved for the dashboard
    out = {
        "precision": {name.split()[0]: {"mae": h[-1][1], "kb": h[-1][0]}
                      for name, h in prec.items()},
        "seeds": {"federated_mean": float(np.mean(fed)), "federated_std": float(np.std(fed)),
                  "centralized_mean": float(np.mean(cen)), "centralized_std": float(np.std(cen))},
        "local_epochs": {str(e): {"mae": h[-1][1], "kb": h[-1][0]} for e, h in loc.items()},
    }
    with open("results/experiments.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/experiments.json")
