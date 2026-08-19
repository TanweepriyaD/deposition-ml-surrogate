"""
validate_against_thesis.py

A sanity check, not a claim of quantitative agreement: does this simplified
reimplementation reproduce the *direction* of two real experimental findings
from my PhD thesis (Das, "Deposition Behaviour of Coated Particles and
Capsules", University of Melbourne, 2023)?

Check 1 — Chapter 8 (Resonance Imaging Microscopy experiments on
silica-polydopamine composite particles): at fixed particle size, deposition
was higher in 10 mM electrolyte than in 5 mM, in both the RIM experiments and
the full 3D thesis simulation, because the higher ionic strength screens the
electrostatic repulsion barrier more effectively (shorter Debye length).
Zeta potentials below are the values actually measured in the thesis
(Chapter 8, Appendix 8.4, and Chapter 6, Appendix 6.4 for the glass wall,
log-interpolated at 5 mM since it wasn't tabulated exactly there).

Check 2 — Chapter 9 (conclusions, titania-silica composite particle study):
in the barrier-dominated ("unfavourable") regime, deposition efficiency
*increases* with particle radius (a bigger particle's stronger van der Waals
attraction helps it cross the repulsive barrier); in the barrier-free
("favourable") regime, deposition *decreases* with particle radius, because
diffusion — which drives deposition once there's no barrier — is faster for
smaller particles. This is a general DLVO argument, not specific to one
material system, so it's checked here against the existing 900-row synthetic
dataset rather than re-running new simulations.

Neither check asks for the exact surface-coverage numbers the thesis reports
— the thesis itself notes its full 3D model over-predicts coverage relative
to the RIM experiments, for reasons (gravity, polydispersity, channel entry
effects) that this reduced 1D reimplementation doesn't attempt to capture.
The bar here is lower and specific: same qualitative direction, same
mechanism.
"""

import numpy as np
import pandas as pd
from physics_sim import simulate_deposition

DATA_PATH = "../data/deposition_dataset.csv"


def check_1_ionic_strength_direction():
    print("=" * 70)
    print("Check 1: ionic strength direction (thesis Chapter 8, RIM experiments)")
    print("=" * 70)

    r = 1.0e-6  # 2 um diameter composite particle, as used in the RIM experiments

    # Particle zeta potentials: measured by DLS, thesis Chapter 8 Appendix 8.4.
    zeta_p_10mM = -35.9e-3
    zeta_p_5mM = -45.3e-3

    # Glass wall zeta potentials: thesis Chapter 6 Appendix 6.4 gives measured
    # silica-surface values of -28 mV @ 10 mM and -60.4 mV @ 1 mM; 5 mM wasn't
    # tabulated there, so it's log-interpolated between those two measured
    # points (zeta vs. log[salt] is close to linear over this range in the
    # thesis's own data) rather than re-measured.
    zeta_w_10mM = -28.0e-3
    zeta_w_1mM = -60.4e-3
    log_salt_1, log_salt_10 = np.log10(1.0), np.log10(10.0)
    frac = (np.log10(5.0) - log_salt_1) / (log_salt_10 - log_salt_1)
    zeta_w_5mM = zeta_w_1mM + frac * (zeta_w_10mM - zeta_w_1mM)
    print(f"  (log-interpolated glass wall zeta at 5 mM: {zeta_w_5mM*1000:.1f} mV)")

    eff_10mM = simulate_deposition(r=r, salt_M=0.010, zeta_p=zeta_p_10mM,
                                    zeta_w=zeta_w_10mM, n_particles=6000, seed=1)
    eff_5mM = simulate_deposition(r=r, salt_M=0.005, zeta_p=zeta_p_5mM,
                                   zeta_w=zeta_w_5mM, n_particles=6000, seed=1)

    print(f"\n  Simulated deposition efficiency @ 10 mM: {eff_10mM:.4f}")
    print(f"  Simulated deposition efficiency @  5 mM: {eff_5mM:.4f}")
    direction_ok = eff_10mM > eff_5mM
    print(f"\n  Thesis (RIM experiment + full 3D sim): 10 mM deposits MORE than 5 mM.")
    print(f"  This reimplementation agrees on direction: {direction_ok}")
    return direction_ok


def check_2_size_dependence_regime_flip():
    print("\n" + "=" * 70)
    print("Check 2: particle-size / regime interaction (thesis Chapter 9, conclusions)")
    print("=" * 70)

    df = pd.read_csv(DATA_PATH)
    like_charged = df[df.zeta_p_mV < 0]  # matches the "like-charged" systems discussed

    low_salt = like_charged[like_charged.salt_mM < 20]     # barrier-dominated / 'unfavourable'-leaning
    high_salt = like_charged[like_charged.salt_mM > 300]   # heavily screened / 'favourable'-leaning

    corr_low = low_salt.radius_nm.corr(low_salt.deposition_efficiency, method="spearman")
    corr_high = high_salt.radius_nm.corr(high_salt.deposition_efficiency, method="spearman")

    print(f"\n  Low-salt subset (<20 mM, n={len(low_salt)}): "
          f"radius vs. efficiency Spearman r = {corr_low:.3f}")
    print(f"  High-salt subset (>300 mM, n={len(high_salt)}): "
          f"radius vs. efficiency Spearman r = {corr_high:.3f}")
    print(f"\n  Thesis: in the unfavourable (barrier-dominated) regime, bigger particles")
    print(f"  deposit MORE (positive correlation expected); in the favourable")
    print(f"  (diffusion-dominated) regime, bigger particles deposit LESS (negative).")
    ok = (corr_low > 0) and (corr_high < 0)
    print(f"\n  This reimplementation reproduces both signs: {ok}")
    return ok


if __name__ == "__main__":
    ok1 = check_1_ionic_strength_direction()
    ok2 = check_2_size_dependence_regime_flip()
    print("\n" + "=" * 70)
    print(f"Both qualitative checks passed: {ok1 and ok2}")
    print("=" * 70)
