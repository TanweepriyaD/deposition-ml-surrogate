"""
predict.py

Minimal example of using the trained surrogate for a single prediction, with the
equivalent simulation call shown alongside for comparison.

Usage:
    python predict.py
"""

import time
import numpy as np
import pandas as pd
import joblib
from physics_sim import simulate_deposition

MODEL_PATH = "../models/surrogate_hgb.joblib"


def predict_efficiency(model, radius_nm, salt_mM, zeta_p_mV, zeta_w_mV):
    X = pd.DataFrame([{
        "log_radius_nm": np.log10(radius_nm),
        "log_salt_mM": np.log10(salt_mM),
        "zeta_p_mV": zeta_p_mV,
        "zeta_w_mV": zeta_w_mV,
    }])
    return float(np.clip(model.predict(X)[0], 0, 1))


if __name__ == "__main__":
    model = joblib.load(MODEL_PATH)

    params = dict(radius_nm=250, salt_mM=50, zeta_p_mV=-15, zeta_w_mV=-30)
    print(f"Parameters: {params}\n")

    predict_efficiency(model, **params)  # warm-up call (excludes one-off JIT/setup cost)
    t0 = time.time()
    pred = predict_efficiency(model, **params)
    t_surrogate = time.time() - t0
    print(f"Surrogate prediction:  {pred:.4f}   ({t_surrogate*1e6:.0f} us)")

    t0 = time.time()
    sim = simulate_deposition(
        r=params["radius_nm"] * 1e-9,
        salt_M=params["salt_mM"] / 1000,
        zeta_p=params["zeta_p_mV"] / 1000,
        zeta_w=params["zeta_w_mV"] / 1000,
        n_particles=3000,
        seed=123,
    )
    t_sim = time.time() - t0
    print(f"Simulated efficiency:  {sim:.4f}   ({t_sim*1000:.1f} ms)")
    print(f"\nSpeedup this call: {t_sim/t_surrogate:,.0f}x")
