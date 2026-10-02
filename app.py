"""app.py - Neurovia dashboard.   Run:  streamlit run app.py

Needs results/results.json (created by `python main.py`).
Optional: results/predictions.npz, results/experiments.json,
          results/comm_precision.png, results/local_epochs.png  (teammate's experiments)
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

RES = Path("results")

st.set_page_config(page_title="Neurovia - Federated Traffic Prediction", layout="wide")

# Numbers from the experiments already run; replaced automatically when
# results/experiments.json exists (python experiments.py creates it).
DEFAULT_EXPERIMENTS = {
    "precision": {"float32": {"mae": 2.443, "kb": 4440}, "float16": {"mae": 2.424, "kb": 2220}},
    "seeds": {"federated_mean": 2.398, "federated_std": 0.019,
              "centralized_mean": 2.185, "centralized_std": 0.026},
    "local_epochs": {"1": {"mae": 2.405, "kb": 2220}, "2": {"mae": 2.433, "kb": 2220},
                     "5": {"mae": 2.499, "kb": 2220}},
}


@st.cache_data
def load_json(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def load_predictions(path):
    p = Path(path)
    if not p.exists():
        return None
    d = np.load(p)
    return {k: d[k] for k in d.files}


R = load_json(RES / "results.json")
if R is None:
    st.error("results/results.json nahi mili. Pehle terminal me `python main.py` chalao, phir dashboard dobara kholo.")
    st.stop()

EXP_FILE = load_json(RES / "experiments.json")
EXP = EXP_FILE or DEFAULT_EXPERIMENTS

naive = R["naive_mae"]
mlp_f, mlp_c = R["mlp"]["federated_mae"], R["mlp"]["centralized_mae"]
fed_kb = R["mlp"]["federated_kb"]
raw_kb = R["raw_data_upload_kb"]

st.title("Neurovia: Federated Traffic-Flow Prediction")
st.caption("PS-003 | PEMS-BAY | 3 locations as clients | predicting traffic 30 minutes ahead | raw data never leaves a location")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Overview", "Predictions", "Communication", "Per location", "About / Limits"])

# ------------------------------------------------------------------ Overview
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Naive MAE", f"{naive:.3f}", help="Predict 'next reading = last reading'")
    c2.metric("Federated MLP MAE", f"{mlp_f:.3f}", f"{(mlp_f - naive) / naive * 100:.1f}% vs Naive",
              delta_color="inverse")
    c3.metric("Centralized MLP MAE", f"{mlp_c:.3f}", f"{(mlp_c - naive) / naive * 100:.1f}% vs Naive",
              delta_color="inverse")
    c4.metric("Data sent vs raw upload", f"{raw_kb / fed_kb:.0f}x less",
              f"{fed_kb / 1024:.1f} MB vs {raw_kb / 1024:.1f} MB", delta_color="off")

    labels = ["Naive", "Linear\nFederated", "Linear\nCentralized", "MLP\nFederated", "MLP\nCentralized"]
    vals = [naive, R["linear"]["federated_mae"], R["linear"]["centralized_mae"], mlp_f, mlp_c]
    colors = ["#9aa0a6", "#a8c7fa", "#a8c7fa", "#1a73e8", "#0b8043"]
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(labels, vals, color=colors)
    ax.axhline(naive, ls="--", color="gray", lw=1)
    ax.bar_label(bars, fmt="%.3f")
    ax.set_ylabel("MAE (lower is better)")
    ax.set_ylim(min(vals) * 0.85, max(vals) * 1.05)
    ax.set_title("Prediction error, 30 min ahead (all 3 locations)")
    st.pyplot(fig)

    st.info("Linear models are not better than Naive. The MLP (small neural network) is, "
            "because traffic patterns are non-linear.")

    st.subheader("Federated MLP training")
    h = np.array(R["mlp_history"])
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(range(1, len(h) + 1), h[:, 1], marker="o", label="Federated MLP")
    ax.axhline(naive, ls="--", color="gray", label="Naive")
    ax.axhline(mlp_c, ls="--", color="green", label="Centralized MLP")
    ax.set_xlabel("Round")
    ax.set_ylabel("MAE")
    ax.legend()
    st.pyplot(fig)

# --------------------------------------------------------------- Predictions
with tab2:
    P = load_predictions(RES / "predictions.npz")
    if P is None:
        st.warning("results/predictions.npz nahi mili. `python main.py` dobara chalao.")
    else:
        st.subheader("Actual vs predicted traffic reading (Location 1, test period)")
        total = len(P["actual"])
        hours = st.slider("Hours to show", 6, 48, 24)
        n_show = hours * 12                                   # 12 readings per hour
        max_start = max(total - n_show, 0)
        start = st.slider("Start point (hours into test period)", 0, max_start // 12, 0) * 12
        sl = slice(start, start + n_show)
        x = np.arange(n_show) * 5 / 60
        show = st.multiselect("Lines", ["Actual", "Naive", "Federated MLP", "Centralized MLP"],
                              default=["Actual", "Federated MLP"])
        fig, ax = plt.subplots(figsize=(10, 4.5))
        if "Actual" in show:
            ax.plot(x, P["actual"][sl], color="black", lw=2, label="Actual")
        if "Naive" in show:
            ax.plot(x, P["naive"][sl], color="gray", ls=":", label="Naive")
        if "Federated MLP" in show:
            ax.plot(x, P["federated"][sl], color="#1a73e8", label="Federated MLP")
        if "Centralized MLP" in show:
            ax.plot(x, P["centralized"][sl], color="#0b8043", label="Centralized MLP")
        ax.set_xlabel("Hours")
        ax.set_ylabel("Traffic reading")
        ax.legend()
        st.pyplot(fig)
        st.caption("Each prediction is made 30 minutes ahead from the previous 60 minutes of data.")

# ------------------------------------------------------------- Communication
with tab3:
    st.subheader("How much data is sent?")
    names = ["Raw data upload\n(centralized)", "Federated MLP\n(float32)", "Federated linear"]
    kbs = [raw_kb, fed_kb, R["linear"]["federated_kb"]]
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(names, kbs, color=["#d93025", "#1a73e8", "#a8c7fa"])
    ax.set_yscale("log")
    ax.set_ylabel("KB (log scale)")
    ax.bar_label(bars, labels=[f"{k / 1024:.1f} MB" if k > 2048 else f"{k:.0f} KB" for k in kbs])
    st.pyplot(fig)
    st.success(f"Federated MLP sends about {raw_kb / fed_kb:.0f}x less data than uploading the raw data, "
               f"and is {(naive - mlp_f) / naive * 100:.1f}% better than Naive.")

    st.subheader("Compression and training settings")
    if EXP_FILE is None:
        st.caption("Numbers from experiments already run. They update automatically after `python experiments.py`.")
    p = EXP["precision"]
    sd = EXP["seeds"]
    colA, colB = st.columns(2)
    with colA:
        st.markdown("**float32 vs float16 (20 rounds)**")
        st.table({"Setting": ["float32", "float16"],
                  "MAE": [f"{p['float32']['mae']:.3f}", f"{p['float16']['mae']:.3f}"],
                  "Communication (KB)": [f"{p['float32']['kb']:.0f}", f"{p['float16']['kb']:.0f}"]})
        saved = (1 - p["float16"]["kb"] / p["float32"]["kb"]) * 100
        st.caption(f"float16 saves about {saved:.0f}% communication. The MAE difference is within "
                   f"seed noise (±{sd['federated_std']:.3f}).")
    with colB:
        st.markdown("**Local epochs per round (10 rounds)**")
        le = EXP["local_epochs"]
        st.table({"Local epochs": list(le.keys()),
                  "MAE": [f"{v['mae']:.3f}" for v in le.values()],
                  "Communication (KB)": [f"{v['kb']:.0f}" for v in le.values()]})
        st.caption("More local epochs made accuracy worse: locations have different traffic patterns.")

    st.markdown("**Repeated with 3 seeds**")
    st.write(f"Federated MLP: **{sd['federated_mean']:.3f} ± {sd['federated_std']:.3f}**  |  "
             f"Centralized MLP: **{sd['centralized_mean']:.3f} ± {sd['centralized_std']:.3f}**")

    g1, g2 = RES / "comm_precision.png", RES / "local_epochs.png"
    ca, cb = st.columns(2)
    if g1.exists():
        ca.image(str(g1), caption="Accuracy vs communication")
    else:
        ca.info("Graph results/comm_precision.png abhi nahi hai (python experiments.py se banega).")
    if g2.exists():
        cb.image(str(g2), caption="Effect of local epochs")
    else:
        cb.info("Graph results/local_epochs.png abhi nahi hai (python experiments.py se banega).")

# -------------------------------------------------------------- Per location
with tab4:
    st.subheader("Error per location (MLP)")
    pc = R["per_client"]
    labels = [f"Location {d['client']}" for d in pc]
    xs = np.arange(len(pc))
    w = 0.27
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(xs - w, [d["naive"] for d in pc], w, label="Naive", color="#9aa0a6")
    ax.bar(xs, [d["federated"] for d in pc], w, label="Federated MLP", color="#1a73e8")
    ax.bar(xs + w, [d["centralized"] for d in pc], w, label="Centralized MLP", color="#0b8043")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("MAE")
    ax.legend()
    st.pyplot(fig)
    st.table({"Location": labels,
              "Naive": [f"{d['naive']:.3f}" for d in pc],
              "Federated": [f"{d['federated']:.3f}" for d in pc],
              "Centralized": [f"{d['centralized']:.3f}" for d in pc]})
    st.caption("The federated model beats Naive at every location.")

# ----------------------------------------------------------------- About
with tab5:
    st.subheader("What we built")
    st.markdown(
        "- **Data:** PEMS-BAY, 325 sensors, 5-minute readings. The sensors are split into 3 virtual locations (clients).\n"
        "- **Task:** predict a sensor's reading 30 minutes ahead from the previous 60 minutes, other sensors and time of day.\n"
        "- **Federated learning:** each location trains locally; only model weights are sent; the server averages them (FedAvg).\n"
        "- **Evaluation:** time-ordered 70:30 split (no shuffling, no leakage), MAE, and communication cost in KB.")
    st.subheader("Honest limitations")
    st.markdown(
        f"- Federated MLP is about {(mlp_f - mlp_c) / mlp_c * 100:.0f}% worse than Centralized MLP "
        "(locations have different traffic patterns, so the averaged model fits none of them perfectly).\n"
        "- The linear models do not beat the Naive baseline; only the MLP does.\n"
        "- Accuracy stops improving after about 10 rounds; more rounds only add communication.\n"
        "- The 3 locations are a simulated split of one dataset, not 3 real separate networks.\n"
        "- Communication is estimated from the number of weights sent (no real network).")
