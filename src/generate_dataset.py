"""
generate_dataset.py

Runs the Brownian-dynamics physics simulation (physics_sim.py) over a random sample of
physical parameter combinations to build a labelled dataset:

    inputs:  particle radius, electrolyte concentration, particle zeta potential, wall zeta potential
    output:  deposition efficiency (fraction of particles that adsorb)

This dataset is what the ML surrogate (train_surrogate.py) is trained on. Parameters are
sampled log-uniformly (radius, salt) or uniformly (zeta potentials) across ranges
representative of the thesis's experimental space, rather than a rigid grid, so the
surrogate sees a broad, non-repeating spread of the parameter space.
"""

import time
import numpy as np
import pandas as pd
from physics_sim import simulate_deposition

N_SAMPLES = 900
N_PARTICLES_PER_SIM = 3000
SEED = 42

R_RANGE_NM = (50, 1000)          # particle radius, nm
SALT_RANGE_M = (1e-3, 1.0)        # electrolyte concentration, mol/L
ZETA_P_RANGE_MV = (-60, 30)       # particle zeta potential, mV
ZETA_W_RANGE_MV = (-60, -10)      # wall zeta potential, mV (glass/silica-like wall, taken as negative)


def sample_parameters(n, seed):
    rng = np.random.default_rng(seed)
    log_r = rng.uniform(np.log10(R_RANGE_NM[0]), np.log10(R_RANGE_NM[1]), n)
    r_nm = 10 ** log_r

    log_salt = rng.uniform(np.log10(SALT_RANGE_M[0]), np.log10(SALT_RANGE_M[1]), n)
    salt_M = 10 ** log_salt

    zeta_p_mV = rng.uniform(*ZETA_P_RANGE_MV, n)
    zeta_w_mV = rng.uniform(*ZETA_W_RANGE_MV, n)

    return pd.DataFrame({
        "radius_nm": r_nm,
        "salt_mM": salt_M * 1000,
        "zeta_p_mV": zeta_p_mV,
        "zeta_w_mV": zeta_w_mV,
    })


def main():
    params = sample_parameters(N_SAMPLES, SEED)
    efficiencies = np.zeros(len(params))
    sim_times = np.zeros(len(params))

    t_start = time.time()
    for i, row in params.iterrows():
        t0 = time.time()
        eff = simulate_deposition(
            r=row.radius_nm * 1e-9,
            salt_M=row.salt_mM / 1000,
            zeta_p=row.zeta_p_mV / 1000,
            zeta_w=row.zeta_w_mV / 1000,
            n_particles=N_PARTICLES_PER_SIM,
            seed=SEED + i,
        )
        sim_times[i] = time.time() - t0
        efficiencies[i] = eff
        if (i + 1) % 100 == 0:
            elapsed = time.time() - t_start
            print(f"  {i+1}/{len(params)} simulations done ({elapsed:.0f}s elapsed)")

    params["deposition_efficiency"] = efficiencies
    params["sim_time_s"] = sim_times

    out_path = "../data/deposition_dataset.csv"
    params.to_csv(out_path, index=False)

    total_time = time.time() - t_start
    print(f"\nDone. {len(params)} simulations in {total_time:.1f}s "
          f"({total_time/len(params)*1000:.1f} ms/sim average).")
    print(f"Deposition efficiency: min={efficiencies.min():.3f}, "
          f"median={np.median(efficiencies):.3f}, max={efficiencies.max():.3f}")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
