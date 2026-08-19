"""
physics_sim.py

A from-scratch, simplified reimplementation (in Python/NumPy) of the physics behind
the Brownian-dynamics particle-deposition model in my PhD thesis
("Deposition Behaviour of Coated Particles and Capsules", University of Melbourne, 2023) —
see github.com/TanweepriyaD/retarded-vdw-deposition-model for the original MATLAB code.

WHAT THIS IS: a reduced, single-coordinate (wall-normal) Langevin model of a colloidal
particle approaching a surface under the combined DLVO force (retarded van der Waals
attraction + screened electrostatic repulsion) and hindered (near-wall) diffusion, run
many times over a grid of physical parameters to build a labelled dataset of deposition
efficiency. That dataset is then used (see train_surrogate.py) to train a fast ML
surrogate that predicts deposition efficiency directly from the physical parameters,
without running the stochastic simulation at all.

WHAT THIS IS NOT: a reproduction of the full 3D thesis model. The thesis model tracks
each particle's position in all three channel dimensions (streamwise advection + two
transverse diffusion directions) using numerically tabulated Lifshitz retarded-Hamaker
functions. This reimplementation collapses that to the wall-normal coordinate only
(the coordinate that actually decides deposition) and replaces the tabulated Lifshitz
calculation with a standard closed-form retardation approximation (Gregory, 1981), so
that a large training dataset can be generated quickly and reproducibly from a clean
Python implementation rather than by copying the thesis's numerical lookup tables.
This is a deliberate, documented scoping choice for a portfolio/demo project — not a
claim of scientific equivalence to the original 3D model.

Physics used (all standard, published DLVO/hydrodynamics results — not proprietary):
  - Electrostatic double-layer force: linearised (Debye-Huckel) constant-potential form.
  - Van der Waals force: Gregory (1981) closed-form approximation to the retarded
    (Lifshitz) Hamaker interaction, which is the same physical effect (attraction
    weakening at separations beyond ~5-10 nm) that motivated the thesis's Lifshitz
    calculation, via a different (analytic, not tabulated) route.
  - Hindered diffusion near a wall: the classical lubrication-theory asymptotic
    corrections (Goldman, Cox & Brenner, 1967; Brenner, 1961).
"""

import numpy as np

# ---- Physical constants ----
KB = 1.380649e-23        # Boltzmann constant, J/K
T = 293.15                # Temperature, K
MU = 1.002e-3              # water viscosity, Pa.s
EPS_R = 70.0               # relative permittivity of water (as used in the thesis)
EPS_0 = 8.854e-12          # vacuum permittivity, F/m
E_CHARGE = 1.602e-19       # elementary charge, C
N_A = 6.022e23             # Avogadro's number, 1/mol

# ---- Fixed system parameters (representative of the thesis's microfluidic channel) ----
CHANNEL_HEIGHT = 10e-6     # m
CHANNEL_LENGTH = 4e-4      # m
MEAN_VELOCITY = 1e-2       # m/s (representative flow speed used to set a residence-time budget)

A_HAMAKER = 4.0e-21        # J, representative non-retarded Hamaker constant (silica-water-silica order of magnitude)
RETARDATION_WAVELENGTH = 100e-9  # m, characteristic wavelength for Gregory's retardation correction
CONTACT_DISTANCE = 0.5e-9  # m, Born-repulsion cutoff -> "deposited" if separation falls below this


def debye_length(salt_M):
    """Debye screening length (m) for a 1:1 electrolyte at concentration salt_M (mol/L)."""
    c = salt_M * 1000.0  # mol/L -> mol/m^3
    return np.sqrt((EPS_R * EPS_0 * KB * T) / (2 * N_A * c * E_CHARGE**2))


def hindered_mobility_normal(h, r):
    """
    Normal (wall-perpendicular) hindered-diffusion correction factor beta_z(h) in [0, 1],
    from lubrication theory (Brenner 1961). h, r in metres. Returns D_normal/D_bulk.
    """
    x = h / r
    return (6 * x**2 + 2 * x) / (6 * x**2 + 9 * x + 2)


def dlvo_force(h, r, salt_M, zeta_p, zeta_w):
    """
    Total DLVO force (N) at separation h (m) between a sphere of radius r and a flat wall.
    Positive = repulsive, negative = attractive. zeta_p, zeta_w in volts.
    """
    lam_d = debye_length(salt_M)

    # Electrostatic double-layer force (linearised, constant potential)
    C = 4 * np.pi * EPS_0 * EPS_R * zeta_p * zeta_w * r / lam_d
    f_edl = C * np.exp(-h / lam_d)

    # Retarded van der Waals force (Gregory 1981 closed-form retardation correction)
    f_vdw = -(A_HAMAKER * r) / (6 * h**2) * (1.0 / (1.0 + h / RETARDATION_WAVELENGTH))

    return f_vdw + f_edl


def simulate_deposition(r, salt_M, zeta_p, zeta_w, n_particles=2000, seed=None,
                         max_iters=4000, dt_frac=0.05):
    """
    Run a vectorised 1D (wall-normal) Langevin simulation for n_particles independent
    particles and return the fraction that deposit within their residence-time budget.

    r: particle radius (m)
    salt_M: electrolyte concentration (mol/L)
    zeta_p, zeta_w: particle / wall zeta potentials (V)
    dt_frac: step size as a fraction of the local diffusion time across the particle's
             own current separation from the wall.

    Uses a per-particle ADAPTIVE time step (fine steps near the wall where the DLVO
    force varies over nanometres, coarse steps far away where transport is force-free
    diffusion) rather than one fixed dt for the whole run — a standard technique for
    near-wall Brownian dynamics, needed here because the relevant length scales span
    nanometres (Debye length, contact distance) to microns (channel geometry).
    """
    rng = np.random.default_rng(seed)

    D0 = KB * T / (6 * np.pi * MU * r)  # bulk Stokes-Einstein diffusion coefficient
    residence_time = CHANNEL_LENGTH / MEAN_VELOCITY

    # Particles starting more than a handful of diffusion lengths from the wall have
    # ~zero chance of reaching it within the residence-time budget regardless of the
    # surface force balance (pure-diffusion transport time dominates). To keep compute
    # focused on the near-wall region where DLVO forces actually decide the outcome —
    # rather than spending steps on particles that can never arrive — the starting
    # band is capped at a fraction of the diffusion length, not the full channel
    # half-height. This is a deliberate simplification of the full 3D thesis model
    # (see module docstring), not a claim that transverse transport is unimportant.
    diffusion_length = np.sqrt(2 * D0 * residence_time)
    h_max = min(CHANNEL_HEIGHT / 2.0, 0.9 * diffusion_length)
    h_max = max(h_max, 5 * CONTACT_DISTANCE)

    h = rng.uniform(CONTACT_DISTANCE, h_max, size=n_particles)
    t_elapsed = np.zeros(n_particles)
    deposited = np.zeros(n_particles, dtype=bool)
    active = np.ones(n_particles, dtype=bool)

    dt_min, dt_cap = 1e-10, 0.02 * residence_time

    for _ in range(max_iters):
        if not active.any():
            break
        idx = np.where(active)[0]
        h_idx = h[idx]

        beta = hindered_mobility_normal(h_idx, r)
        D_local = D0 * beta
        F = dlvo_force(h_idx, r, salt_M, zeta_p, zeta_w)

        # step size ~ local diffusion time across the current gap, clipped to
        # [dt_min, dt_cap] and to whatever residence-time budget remains
        dt_i = dt_frac * (h_idx**2) / (2 * D0)
        dt_i = np.clip(dt_i, dt_min, dt_cap)
        dt_i = np.minimum(dt_i, residence_time - t_elapsed[idx])

        drift = (D_local / (KB * T)) * F * dt_i
        noise = np.sqrt(2 * D_local * dt_i) * rng.standard_normal(idx.size)
        h_new = h_idx + drift + noise
        h_new = np.where(h_new > h_max, 2 * h_max - h_new, h_new)  # reflect at outer edge

        t_elapsed[idx] += dt_i
        dep_now = h_new <= CONTACT_DISTANCE
        h[idx] = np.clip(h_new, CONTACT_DISTANCE * 0.5, h_max)

        deposited[idx[dep_now]] = True
        active[idx[dep_now]] = False
        active[idx[t_elapsed[idx] >= residence_time]] = False

    return float(deposited.mean())
