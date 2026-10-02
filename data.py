"""data.py - dataset loading, cleaning, windows, per-client split."""
import numpy as np
import pandas as pd

CSV_PATH = "data/raw/PEMS-BAY.csv"
TIME_COL = "Unnamed: 0"
WINDOW = 12              # 12 past readings = 60 min
HORIZON = 6              # predict 30 min ahead
SCALE = 10.0             # scaling factor used for features/targets
N_CLIENTS = 3
SENSORS_PER_CLIENT = 10


def load_df(path=CSV_PATH):
    df = pd.read_csv(path)
    try:
        df[TIME_COL] = pd.to_datetime(df[TIME_COL], format="%d-%m-%Y %H:%M")
    except ValueError:
        df[TIME_COL] = pd.to_datetime(df[TIME_COL], format="mixed", dayfirst=True)

    sensor_cols = [c for c in df.columns if c != TIME_COL]
    zeros = int((df[sensor_cols] == 0).sum().sum())
    # zero = missing reading -> fill from neighbours in time
    df[sensor_cols] = df[sensor_cols].replace(0, np.nan).ffill().bfill()
    print(f"Loaded {df.shape[0]} rows, {len(sensor_cols)} sensors, {zeros} zero readings fixed")
    return df


def make_client_data(df, cols, window=WINDOW, horizon=HORIZON):
    """Build (X_train, y_train, X_test, y_test) for one client (chronological 70:30)."""
    cols = list(cols)[:SENSORS_PER_CLIENT]
    vals = df[cols].to_numpy(dtype=float)
    t_idx = df[TIME_COL]
    hour_float = (t_idx.dt.hour + t_idx.dt.minute / 60).to_numpy()

    X, y = [], []
    for i in range(len(vals) - window - horizon + 1):
        t = i + window + horizon - 1
        past = vals[i:i + window]                          # (12, 10)
        last = past[-1]                                    # last reading of each sensor
        delta = ((past[:-1] - last) / SCALE).flatten()     # how each sensor changed
        level = [(last[0] - 60) / SCALE]                   # target sensor level
        tf = [np.sin(2 * np.pi * hour_float[t] / 24),
              np.cos(2 * np.pi * hour_float[t] / 24)]
        X.append(np.concatenate([delta, level, tf, [1.0]]))
        y.append((vals[t, 0] - last[0]) / SCALE)           # change from last reading
    X, y = np.array(X), np.array(y)
    split = int(len(X) * 0.7)                              # no shuffling (no leakage)
    return X[:split], y[:split], X[split:], y[split:]


def get_clients(df, n_clients=N_CLIENTS):
    sensor_cols = [c for c in df.columns if c != TIME_COL]
    groups = np.array_split(sensor_cols, n_clients)        # 3 virtual locations
    return [make_client_data(df, g) for g in groups]


def naive_mae(clients):
    """Naive baseline: 'next reading = last reading' (predict zero change)."""
    y_all = np.concatenate([c[3] for c in clients])
    return SCALE * np.mean(np.abs(y_all))
