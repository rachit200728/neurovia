
import pandas as pd
import matplotlib.pyplot as plt

# Load traffic dataset
file_path = "data/raw/PEMS-BAY.csv"
df = pd.read_csv(file_path)

# Display first 5 rows
print(df.head())

# Display dataset information
print("Dataset shape:", df.shape)
print("Number of sensors:", len(df.columns) - 1)

# Check missing values
print("Missing values:")
print(df.isnull().sum().sum())

# Check data types
print("\nData types:")
print(df.dtypes)

# Display number of rows and columns
print("\nTotal rows:", df.shape[0])
print("Total columns:", df.shape[1])

print("First column values:")
print(df.iloc[:5, 0])

print("\nColumn names:")
print(df.columns[:5].tolist())

# Remove the timestamp column from sensor data
sensor_data = df.drop(columns=["Unnamed: 0"])

# Divide 325 sensors into 3 virtual clients
client_A = sensor_data.iloc[:, :109]
client_B = sensor_data.iloc[:, 109:217]
client_C = sensor_data.iloc[:, 217:]

print("Location A:", client_A.shape)
print("Location B:", client_B.shape)
print("Location C:", client_C.shape)

# Convert timestamp column into datetime
df["Unnamed: 0"] = pd.to_datetime(df["Unnamed: 0"], format="%d-%m-%Y %H:%M")
print(df["Unnamed: 0"].iloc[[0, 1, -1]])
print("5-min gaps:", (df["Unnamed: 0"].diff().dropna() == pd.Timedelta(minutes=5)).mean())
# Select one traffic sensor
sensor = "400001"

# Plot traffic readings for the first 200 time records
plt.figure(figsize=(12, 5))
plt.plot(df["Unnamed: 0"].iloc[:200], df[sensor].iloc[:200])

plt.xlabel("Time")
plt.ylabel("Traffic reading")
plt.title("Traffic Data - Sensor 400001")
plt.xticks(rotation=45)
plt.tight_layout()
#plt.show()


import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Select one sensor
sensor = "400001"
data = df[sensor].to_numpy(dtype=float)

# Use previous 12 readings to predict the next reading
window = 12
X = []
y = []

for i in range(len(data) - window):
    X.append(data[i:i + window])
    y.append(data[i + window])

X = np.array(X)
y = np.array(y)

# Chronological 70:30 train-test split
split_index = int(len(X) * 0.7)

X_train = X[:split_index]
X_test = X[split_index:]
y_train = y[:split_index]
y_test = y[split_index:]

# Train centralized AI model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict traffic readings
predictions = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("MAE:", mae)
print("RMSE:", rmse)
print("Actual readings:", y_test[:5])
print("Predicted readings:", predictions[:5])

# Naive baseline: next reading = last reading in the window
naive_pred = X_test[:, -1]

naive_mae = mean_absolute_error(y_test, naive_pred)
naive_rmse = np.sqrt(mean_squared_error(y_test, naive_pred))

print("Naive MAE:", naive_mae)
print("Naive RMSE:", naive_rmse)

# Compare Naive vs LinearRegression for different prediction horizons
# horizon 1 = 5 min, 3 = 15 min, 6 = 30 min, 12 = 60 min ahead
window = 12

for horizon in [1, 3, 6, 12]:
    X_h, y_h = [], []
    for i in range(len(data) - window - horizon + 1):
        X_h.append(data[i:i + window])
        y_h.append(data[i + window + horizon - 1])

    X_h = np.array(X_h)
    y_h = np.array(y_h)

    split = int(len(X_h) * 0.7)
    Xtr, Xte = X_h[:split], X_h[split:]
    ytr, yte = y_h[:split], y_h[split:]

    m = LinearRegression().fit(Xtr, ytr)
    lr_pred = m.predict(Xte)
    naive = Xte[:, -1]

    print(f"{horizon * 5} min ahead | "
          f"Naive MAE: {mean_absolute_error(yte, naive):.3f} | "
          f"LR MAE: {mean_absolute_error(yte, lr_pred):.3f}")

# Multi-sensor + time-of-day model, predicting sensor 400001 (30 min ahead)
sensor_cols = [c for c in df.columns if c != "Unnamed: 0"]
cols = ["400001"] + [c for c in sensor_cols if c != "400001"][:9]   # 10 sensors total

vals = df[cols].to_numpy(dtype=float)
time_index = pd.to_datetime(df["Unnamed: 0"])
hour_float = (time_index.dt.hour + time_index.dt.minute / 60).to_numpy()

window = 12
horizon = 6   # 30 min ahead

X_m, y_m = [], []
for i in range(len(vals) - window - horizon + 1):
    t = i + window + horizon - 1
    past = vals[i:i + window].flatten()
    time_feat = [np.sin(2 * np.pi * hour_float[t] / 24),
                 np.cos(2 * np.pi * hour_float[t] / 24)]
    X_m.append(np.concatenate([past, time_feat]))
    y_m.append(vals[t, 0])

X_m = np.array(X_m)
y_m = np.array(y_m)

split = int(len(X_m) * 0.7)
Xtr, Xte = X_m[:split], X_m[split:]
ytr, yte = y_m[:split], y_m[split:]

m = LinearRegression().fit(Xtr, ytr)
pred = m.predict(Xte)

# Naive: last reading of sensor 400001 in the window (index of last time step, sensor 0)
naive = Xte[:, (window - 1) * len(cols)]

print("30 min ahead | Multi-sensor + time")
print("Naive MAE:", round(mean_absolute_error(yte, naive), 3))
print("LR MAE:   ", round(mean_absolute_error(yte, pred), 3))

# ===== Federated Learning (FedAvg) vs Centralized =====
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

np.random.seed(42)

all_sensor_cols = [c for c in df.columns if c != "Unnamed: 0"]
print("Zero readings:", (df[all_sensor_cols] == 0).sum().sum())
df[all_sensor_cols] = df[all_sensor_cols].replace(0, np.nan).ffill().bfill()
groups = np.array_split(all_sensor_cols, 3)   # 3 clients / locations
window, horizon = 12, 6                        # 12 past readings, 30 min ahead

time_index = pd.to_datetime(df["Unnamed: 0"])
hour_float = (time_index.dt.hour + time_index.dt.minute / 60).to_numpy()

def make_client_data(cols):
    cols = list(cols)[:10]
    vals = df[cols].to_numpy(dtype=float)
    X, y = [], []
    for i in range(len(vals) - window - horizon + 1):
        t = i + window + horizon - 1
        past = vals[i:i + window]                    # (12, 10)
        last = past[-1]                              # last reading of each sensor
        delta = ((past[:-1] - last) / 10).flatten()  # how each sensor changed
        level = [(last[0] - 60) / 10]                # target sensor's current level
        tf = [np.sin(2 * np.pi * hour_float[t] / 24),
              np.cos(2 * np.pi * hour_float[t] / 24)]
        X.append(np.concatenate([delta, level, tf, [1.0]]))
        y.append((vals[t, 0] - last[0]) / 10)        # change from last reading
    X, y = np.array(X), np.array(y)
    split = int(len(X) * 0.7)
    return X[:split], y[:split], X[split:], y[split:]

clients = [make_client_data(g) for g in groups]
n_params = clients[0][0].shape[1]

def local_train(w, X, y, epochs=3, lr=0.01, batch=256):
    w = w.copy()
    for _ in range(epochs):
        idx = np.random.permutation(len(X))
        for s in range(0, len(X), batch):
            b = idx[s:s + batch]
            grad = 2 * X[b].T @ (X[b] @ w - y[b]) / len(b)
            norm = np.linalg.norm(grad)
            if norm > 5:                 # gradient clipping: bade jumps rok deta hai
                grad = grad * 5 / norm
            w -= lr * grad
    return w

Xte_all = np.vstack([c[2] for c in clients])
yte_all = np.concatenate([c[3] for c in clients])

def mae_units(w):
    return 10 * np.mean(np.abs(Xte_all @ w - yte_all))   # back to original units

naive_mae = 10 * np.mean(np.abs(yte_all))                # naive = predict "no change"

# --- FedAvg ---
rounds = 20
w_global = np.zeros(n_params)
total_bytes = 0

for r in range(1, rounds + 1):
    local_ws, sizes = [], []
    for (Xtr, ytr, _, _) in clients:
        local_ws.append(local_train(w_global, Xtr, ytr, epochs=2, lr=0.01 * (0.9 ** (r - 1))))
        sizes.append(len(Xtr))
    w_global = np.average(local_ws, axis=0, weights=sizes)

    # download + upload of weights for every client (float64 = 8 bytes)
    total_bytes += 3 * 2 * n_params * 8
    if r % 5 == 0 or r == 1:
        print(f"Round {r:2d} | Federated MAE: {mae_units(w_global):.3f}")

# --- Centralized (same data pooled in one place) ---
Xtr_all = np.vstack([c[0] for c in clients])
ytr_all = np.concatenate([c[1] for c in clients])
w_central = LinearRegression(fit_intercept=False).fit(Xtr_all, ytr_all).coef_
central_bytes = Xtr_all.size * 8   # sending raw training data to a server

print("\n--- Results (30 min ahead, all 3 locations) ---")
print("\n--- Per-client MAE ---")
for k, (_, _, Xte_k, yte_k) in enumerate(clients):
    print(f"Client {k+1} | Naive: {10*np.mean(np.abs(yte_k)):.3f} | "
          f"Federated: {10*np.mean(np.abs(Xte_k @ w_global - yte_k)):.3f} | "
          f"Centralized: {10*np.mean(np.abs(Xte_k @ w_central - yte_k)):.3f}")
print("Naive MAE:       ", round(naive_mae, 3))
print("Centralized MAE: ", round(mae_units(w_central), 3))
print("Federated MAE:   ", round(mae_units(w_global), 3))
print("Federated communication:", round(total_bytes / 1024, 1), "KB")
print("Centralized (raw data upload):", round(central_bytes / 1024 / 1024, 1), "MB")

# ===== MLP: Federated vs Centralized (L1 loss) =====
import torch
import torch.nn as nn
import copy

torch.manual_seed(42)

def make_model():
    return nn.Sequential(nn.Linear(n_params, 64), nn.ReLU(),
                         nn.Linear(64, 32), nn.ReLU(),
                         nn.Linear(32, 1))

def to_t(a):
    return torch.tensor(a, dtype=torch.float32)

tclients = [(to_t(a), to_t(b).unsqueeze(1), to_t(c), to_t(d).unsqueeze(1))
            for a, b, c, d in clients]
Xte_t = torch.cat([c[2] for c in tclients])
yte_t = torch.cat([c[3] for c in tclients])

def mlp_local_train(model, X, y, epochs=2, lr=1e-3, batch=256):
    model = copy.deepcopy(model)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.L1Loss()
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        for s in range(0, len(X), batch):
            b = perm[s:s + batch]
            opt.zero_grad()
            loss = loss_fn(model(X[b]), y[b])
            loss.backward()
            opt.step()
    return model

def mlp_mae(model, X, y):
    model.eval()
    with torch.no_grad():
        return 10 * (model(X) - y).abs().mean().item()

# --- Federated MLP ---
global_model = make_model()
n_weights = sum(p.numel() for p in global_model.parameters())
mlp_rounds = 10
mlp_bytes = 0

for r in range(1, mlp_rounds + 1):
    states, sizes = [], []
    for Xtr, ytr, _, _ in tclients:
        local = mlp_local_train(global_model, Xtr, ytr)
        states.append(local.state_dict())
        sizes.append(len(Xtr))
    total = sum(sizes)
    avg = {k: sum(st[k] * (sz / total) for st, sz in zip(states, sizes))
           for k in states[0]}
    global_model.load_state_dict(avg)
    mlp_bytes += 3 * 2 * n_weights * 4          # float32 = 4 bytes
    print(f"MLP Round {r:2d} | Federated MAE: {mlp_mae(global_model, Xte_t, yte_t):.3f}")

# --- Centralized MLP (same total epochs) ---
Xtr_all_t = torch.cat([c[0] for c in tclients])
ytr_all_t = torch.cat([c[1] for c in tclients])
central_mlp = mlp_local_train(make_model(), Xtr_all_t, ytr_all_t, epochs=mlp_rounds * 2)

print("\n--- MLP Results (30 min ahead) ---")
print("Naive MAE:           ", round(naive_mae, 3))
print("Centralized MLP MAE: ", round(mlp_mae(central_mlp, Xte_t, yte_t), 3))
print("Federated MLP MAE:   ", round(mlp_mae(global_model, Xte_t, yte_t), 3))
print("Federated MLP communication:", round(mlp_bytes / 1024, 1), "KB")

print("\n--- Per-client MLP MAE ---")
for k, (_, _, Xk, yk) in enumerate(tclients):
    print(f"Client {k+1} | Federated: {mlp_mae(global_model, Xk, yk):.3f} | "
          f"Centralized: {mlp_mae(central_mlp, Xk, yk):.3f}")