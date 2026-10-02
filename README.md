# Neurovia - Federated Traffic-Flow Prediction (AIORI-3, PS-003)

Files:
- data.py         dataset load/clean, windows, 3 virtual clients
- federated.py    linear + MLP models, FedAvg, centralized baselines
- experiments.py  communication experiments (float16, seeds, local epochs)
- main.py         full pipeline

Setup:  pip install pandas numpy scikit-learn matplotlib torch
Data:   put PEMS-BAY.csv in data/raw/   (not in git)
Run:    python main.py        |   python experiments.py
