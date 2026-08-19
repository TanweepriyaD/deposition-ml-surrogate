"""
analyse_noise_floor.py

How much of the surrogate's error is real, and how much is just the simulation
being noisy?

The simulation is stochastic: each run launches a finite number of independent
Brownian particles and reports the fraction that deposit. That fraction is a
binomial estimate, so it carries an irreducible standard error of

    sigma = sqrt(p (1 - p) / N)

for N particles at true deposition probability p. No surrogate -- however good
-- can predict the *labels* more accurately than the labels themselves are
determined. This script measures that floor empirically by re-running the same
physical parameters under many different random seeds, checks the measurement
against the binomial prediction, and compares both to the trained surrogate's
actual test-set error.

The point of the exercise: an MAE number means nothing on its own. It only
means something relative to the noise in the data it was fit to.

Run from src/:
    python analyse_noise_floor.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

from physics_sim import simulate_deposition

# ---- palette (validated categorical slots — see project README / dataviz notes) ----
BLUE = "#2a78d6"
ORANGE = "#eb6834"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
SURFACE = "#fcfcfb"

DATA_PATH = "../data/deposition_dataset.csv"
MODEL_PATH = "../models/surrogate_hgb.joblib"
FIG_PATH = "../figures/noise_floor.png"

N_PARTICLES = 3000     # must match generate_dataset.py
N_REPEATS = 12         # independent seeds per parameter set
N_CASES = 10           # parameter sets sampled across the efficiency range


def surrogate_test_mae(df):
    """Reproduce the exact train/test split from train_surrogate.py and score it."""
    X = pd.DataFrame({
        "log_radius_nm": np.log10(df.radius_nm),
        "log_salt_mM": np.log10(df.salt_mM),
        "zeta_p_mV": df.zeta_p_mV,
        "zeta_w_mV": df.zeta_w_mV,
    })
    y = df.deposition_efficiency
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=7)
    model = joblib.load(MODEL_PATH)
    pred = np.clip(model.predict(X_test), 0, 1)
    return mean_absolute_error(y_test, pred)


def pick_cases(df, n_cases):
    """
    Sample parameter sets spanning the full efficiency range rather than the
    typical case -- binomial noise depends strongly on p, so a floor measured
    only near p=0 would flatter the model.
    """
    ranked = df.sort_values("deposition_efficiency").reset_index(drop=True)
    idx = np.linspace(0, len(ranked) - 1, n_cases).astype(int)
    return ranked.iloc[idx]


def main():
    df = pd.read_csv(DATA_PATH)
    cases = pick_cases(df, N_CASES)

    rows = []
    print(f"Re-running {N_CASES} parameter sets x {N_REPEATS} seeds "
          f"({N_CASES * N_REPEATS} simulations)...\n")
    for i, case in cases.iterrows():
        effs = np.array([
            simulate_deposition(
                r=case.radius_nm * 1e-9,
                salt_M=case.salt_mM / 1000,
                zeta_p=case.zeta_p_mV / 1000,
                zeta_w=case.zeta_w_mV / 1000,
                n_particles=N_PARTICLES,
                seed=10_000 + 97 * i + k,
            )
            for k in range(N_REPEATS)
        ])
        p = effs.mean()
        rows.append({
            "mean_efficiency": p,
            "empirical_std": effs.std(ddof=1),
            "binomial_std": np.sqrt(max(p * (1 - p), 0.0) / N_PARTICLES),
        })
        print(f"  p={p:6.4f}   measured sigma={rows[-1]['empirical_std']:.5f}   "
              f"binomial sigma={rows[-1]['binomial_std']:.5f}")

    res = pd.DataFrame(rows)
    mae = surrogate_test_mae(df)

    mean_emp = res.empirical_std.mean()
    mean_bin = res.binomial_std.mean()
    print("\n" + "=" * 66)
    print(f"Mean measured noise (std over seeds):   {mean_emp:.4f}")
    print(f"Mean binomial prediction:               {mean_bin:.4f}")
    print(f"Ratio measured/predicted:               {mean_emp/mean_bin:.2f}")
    print(f"Surrogate test-set MAE:                 {mae:.4f}")
    print(f"Surrogate error / noise floor:          {mae/mean_emp:.1f}x")
    print("=" * 66)
    if mae > 3 * mean_emp:
        print("\nSurrogate error sits well above the noise floor: the residual is\n"
              "genuine model error, not an artefact of noisy labels. There is real\n"
              "headroom left -- more data or a better model would still help.")
    else:
        print("\nSurrogate error is approaching the noise floor: the labels themselves\n"
              "are the limiting factor, and more model capacity would mostly fit noise.")

    # ---- figure ----
    fig, ax = plt.subplots(figsize=(6.4, 4.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)

    grid = np.linspace(0, 1, 400)
    ax.plot(grid, np.sqrt(grid * (1 - grid) / N_PARTICLES), color=INK_SECONDARY,
            linewidth=1.4, linestyle="--", zorder=1,
            label=f"Binomial prediction, N={N_PARTICLES:,}")
    ax.scatter(res.mean_efficiency, res.empirical_std, s=52, color=BLUE,
               zorder=3, edgecolors="none",
               label=f"Measured across {N_REPEATS} seeds")
    ax.axhline(mae, color=ORANGE, linewidth=1.8, zorder=2,
               label=f"Surrogate test MAE = {mae:.3f}")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, max(mae * 1.35, res.empirical_std.max() * 1.35))
    ax.set_xlabel("Deposition efficiency", color=INK, fontsize=11)
    ax.set_ylabel("Standard deviation", color=INK, fontsize=11)
    ax.set_title("Surrogate error vs. the simulation's own noise floor",
                 color=INK, fontsize=11.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#d8d6ce")
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_PATH, dpi=150)
    plt.close(fig)
    print(f"\nFigure saved to {FIG_PATH}")

    return res, mae


if __name__ == "__main__":
    main()
