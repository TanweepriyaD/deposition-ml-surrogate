"""
test_physics.py

Unit tests for the physics in physics_sim.py.

These check things that are true by theory rather than whatever the code
happened to produce when it was written: analytic scaling laws, asymptotic
limits, sign conventions, and qualitative behaviour that DLVO theory requires.
If a future change breaks the physics, these should fail even if the code still
runs without error.

Run either way -- no test framework required:

    pytest -v                       # if pytest is installed
    python tests/test_physics.py    # plain python, no dependencies
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from physics_sim import (  # noqa: E402
    A_HAMAKER,
    CONTACT_DISTANCE,
    debye_length,
    dlvo_force,
    hindered_mobility_normal,
    simulate_deposition,
)


def assert_close(actual, expected, rel=None, tol=None, msg=""):
    """Minimal stand-in for pytest.approx so these tests need no dependencies."""
    if rel is not None:
        ok = abs(actual - expected) <= rel * abs(expected)
    else:
        ok = abs(actual - expected) <= tol
    assert ok, f"{msg} got {actual!r}, expected ~{expected!r}"


# ----------------------------------------------------------------------------
# Debye screening length
# ----------------------------------------------------------------------------

def test_debye_length_magnitude_at_1mM():
    """
    For a 1:1 electrolyte in water at room temperature the Debye length at 1 mM
    is ~9 nm. A standard textbook value, and a hard check on the constants and
    the formula together rather than either in isolation.
    """
    lam = debye_length(1e-3)
    assert 8.5e-9 < lam < 9.5e-9, f"Debye length at 1 mM was {lam*1e9:.2f} nm"


def test_debye_length_scales_as_inverse_sqrt_concentration():
    """lambda_D ~ 1/sqrt(c) exactly: 100x the salt must give exactly 1/10 the length."""
    ratio = debye_length(1e-3) / debye_length(1e-1)
    assert_close(ratio, 10.0, rel=1e-9, msg="Debye scaling")


def test_debye_length_decreases_monotonically_with_salt():
    lengths = np.array([debye_length(c) for c in (1e-3, 1e-2, 1e-1, 1.0)])
    assert np.all(np.diff(lengths) < 0)


# ----------------------------------------------------------------------------
# Hindered (near-wall) diffusion
# ----------------------------------------------------------------------------

def test_hindered_mobility_approaches_bulk_far_from_wall():
    """Far from the wall the correction factor must tend to 1 (bulk diffusion)."""
    r = 500e-9
    assert_close(hindered_mobility_normal(1e4 * r, r), 1.0, tol=1e-3,
                 msg="far-field mobility")


def test_hindered_mobility_vanishes_at_contact():
    """
    As separation goes to zero, lubrication theory requires the normal mobility
    to go to zero -- the fluid cannot be squeezed out infinitely fast.
    """
    r = 500e-9
    assert_close(hindered_mobility_normal(1e-6 * r, r), 0.0, tol=1e-5,
                 msg="contact mobility")


def test_hindered_mobility_bounded_and_monotonic():
    r = 500e-9
    beta = hindered_mobility_normal(np.logspace(-3, 3, 50) * r, r)
    assert np.all(beta >= 0.0) and np.all(beta <= 1.0)
    assert np.all(np.diff(beta) > 0), "mobility must increase with separation"


# ----------------------------------------------------------------------------
# DLVO force sign conventions  (positive = repulsive)
# ----------------------------------------------------------------------------

def test_like_charged_surfaces_repel_at_moderate_separation():
    f = dlvo_force(h=5e-9, r=500e-9, salt_M=1e-3, zeta_p=-40e-3, zeta_w=-40e-3)
    assert f > 0, f"like-charged surfaces gave {f:.3e} N (should be repulsive)"


def test_oppositely_charged_surfaces_attract():
    """
    Opposite charges make the double-layer force attractive, which adds to the
    always-attractive van der Waals term, so the total must be negative.
    """
    f = dlvo_force(h=5e-9, r=500e-9, salt_M=1e-3, zeta_p=+40e-3, zeta_w=-40e-3)
    assert f < 0, f"opposite charges gave {f:.3e} N (should be attractive)"


def test_van_der_waals_dominates_at_contact():
    """
    The vdW term diverges as 1/h^2 while the double-layer term saturates, so at
    very small separation the net force is attractive regardless of charge sign.
    """
    f = dlvo_force(h=0.3e-9, r=500e-9, salt_M=1e-3, zeta_p=-40e-3, zeta_w=-40e-3)
    assert f < 0, f"near-contact force was {f:.3e} N (should be attractive)"


def test_added_salt_screens_the_repulsive_barrier():
    """Raising ionic strength compresses the double layer and weakens repulsion."""
    kw = dict(h=5e-9, r=500e-9, zeta_p=-40e-3, zeta_w=-40e-3)
    assert dlvo_force(salt_M=1.0, **kw) < dlvo_force(salt_M=1e-3, **kw)


def test_retardation_weakens_van_der_waals_attraction():
    """
    Gregory's retardation correction must reduce the attraction relative to the
    unretarded 1/h^2 form. Zero zeta potentials isolate the vdW term.
    """
    r = 500e-9
    for h in (10e-9, 50e-9, 100e-9):
        retarded = abs(dlvo_force(h=h, r=r, salt_M=1e-3, zeta_p=0.0, zeta_w=0.0))
        unretarded = (A_HAMAKER * r) / (6 * h**2)
        assert retarded < unretarded, f"no retardation effect at h={h*1e9:.0f} nm"


# ----------------------------------------------------------------------------
# Simulation behaviour
# ----------------------------------------------------------------------------

def test_efficiency_is_a_valid_fraction():
    eff = simulate_deposition(r=250e-9, salt_M=1e-2, zeta_p=-20e-3, zeta_w=-30e-3,
                              n_particles=500, seed=0)
    assert np.isfinite(eff) and 0.0 <= eff <= 1.0


def test_simulation_is_deterministic_under_seed():
    kw = dict(r=250e-9, salt_M=1e-2, zeta_p=-20e-3, zeta_w=-30e-3,
              n_particles=500, seed=42)
    assert simulate_deposition(**kw) == simulate_deposition(**kw)


def test_high_salt_deposits_more_than_low_salt_for_like_charges():
    """
    The central qualitative result: screening the repulsive barrier moves the
    system from 'unfavourable' to 'favourable' deposition. Same direction as
    measured experimentally in Chapter 8 of the thesis.

    Note on the choice of zeta potential: at -20 mV the energy barrier falls
    from ~160 kT at 1 mM to effectively zero at 1 M, so the transition is fully
    contained in the salt range tested. At strongly charged surfaces (say
    -40 mV) the barrier is still ~53 kT at 1 M -- far above thermal energy --
    so deposition is negligible at *every* salt concentration and there is no
    transition to detect. That is correct DLVO behaviour, not a defect, but it
    makes such parameters useless as a test.
    """
    kw = dict(r=250e-9, zeta_p=-20e-3, zeta_w=-20e-3, n_particles=4000, seed=7)
    low = simulate_deposition(salt_M=1e-3, **kw)
    high = simulate_deposition(salt_M=1.0, **kw)
    assert low < 0.05, f"low-salt case should be barrier-dominated, got {low:.4f}"
    assert high > 0.10, f"high-salt case should be barrier-free, got {high:.4f}"
    assert high > 10 * low, f"low salt {low:.4f}, high salt {high:.4f}"


def test_energy_barrier_decreases_with_added_salt():
    """
    Directly checks the mechanism behind the test above, independent of the
    stochastic simulation: integrating the coded force gives the interaction
    energy, and the repulsive barrier must fall monotonically as salt screens
    the double layer.
    """
    r, zp, zw = 250e-9, -20e-3, -20e-3
    barriers = []
    for salt in (1e-3, 1e-2, 1e-1, 1.0):
        h = np.logspace(np.log10(CONTACT_DISTANCE), np.log10(1e-6), 20000)
        F = dlvo_force(h, r, salt, zp, zw)
        # V(h) = integral of F from h to infinity  (F = -dV/dh)
        tail = np.concatenate([[0.0], np.cumsum((F[:-1] + F[1:]) / 2 * np.diff(h))])
        V = tail[-1] - tail
        barriers.append(V.max())
    assert np.all(np.diff(barriers) < 0), f"barriers did not fall with salt: {barriers}"


def test_attractive_double_layer_deposits_more_than_repulsive():
    """Flipping the particle charge makes the double layer attractive."""
    kw = dict(r=250e-9, salt_M=1e-2, zeta_w=-40e-3, n_particles=4000, seed=11)
    rep = simulate_deposition(zeta_p=-40e-3, **kw)
    att = simulate_deposition(zeta_p=+40e-3, **kw)
    assert att > rep, f"repulsive {rep:.4f}, attractive {att:.4f}"


def test_strongly_favourable_case_stays_within_bounds():
    """A strongly attractive system should saturate towards 1, never exceed it."""
    eff = simulate_deposition(r=800e-9, salt_M=1.0, zeta_p=+60e-3, zeta_w=-60e-3,
                              n_particles=800, seed=3)
    assert np.isfinite(eff) and 0.0 <= eff <= 1.0


# ----------------------------------------------------------------------------

def _main():
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failures = []
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except AssertionError as exc:
            failures.append((name, exc))
            print(f"  FAIL  {name}: {exc}")
    print(f"\n{len(tests) - len(failures)}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_main())
