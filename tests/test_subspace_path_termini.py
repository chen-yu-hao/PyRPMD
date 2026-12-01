"""Path termini in front of pre- and post-reaction complexes (issue #191).

An ion--molecule reaction such as H2 + NH2- -> NH3 + H- has a submerged
barrier between two complexes.  Steepest descent from the barrier ends in
those complexes; the old follower kept climbing out along the incoming
tangent, wandered for thousands of steps and reported
``asymptote_not_approached``.  A minimum is now a recorded terminus: accepted
on the product side once it is deep enough below the barrier to commit
products, never on the reactant side, whose normalization needs the free
reactant channel.
"""

import numpy as np
import pytest

from pyrpmd.analysis.subspace_correction import validity_gates
from pyrpmd.analysis.subspace_model import (
    SubspaceModel,
    assemble_reaction_path,
    project_path_subspace,
    relaxed_path,
)
from pyrpmd.analysis.subspace_pipeline import _product_cap
from pyrpmd.analysis.subspace_quantum import exact_quantum_rate

# Reaction profile along x: free reactants (V -> 0) at x -> -inf, a
# pre-reaction complex at x = -2, a submerged barrier at x = 0, a deep
# post-reaction complex at x = 2 and the separated products (V -> 0 again)
# beyond it.  The valley bends (y = 0.1 sin x) and is harmonic across.
WELLS = ((-4e-3, -2.0, 1.0), (2e-3, 0.0, 0.4), (-2.4e-2, 2.0, 0.8))


def profile(x):
    return sum(a * np.exp(-(x - c) ** 2 / w) for a, c, w in WELLS)


def profile_slope(x):
    return sum(-2.0 * a * (x - c) / w * np.exp(-(x - c) ** 2 / w) for a, c, w in WELLS)


def potential(q):
    x, y = q
    return profile(x) + 0.1 * (y - 0.1 * np.sin(x)) ** 2


def gradient(q):
    x, y = q
    d = y - 0.1 * np.sin(x)
    return np.array([profile_slope(x) - 0.02 * d * np.cos(x), 0.2 * d])


CORE = np.column_stack([np.linspace(-0.8, 0.8, 9), 0.1 * np.sin(np.linspace(-0.8, 0.8, 9))])
OPTIONS = dict(step=0.25, rigid_body=False)


def test_descent_into_a_complex_stops_at_its_minimum():
    points, info = relaxed_path(potential, gradient, CORE[-1], CORE[-1] - CORE[-2], [1.0, 1.0],
                                return_info=True, **OPTIONS)
    assert info["status"] == "minimum_reached" and not info["converged"]
    assert points[-1][0] == pytest.approx(2.0, abs=0.02)
    assert info["end_energy"] == pytest.approx(potential([2.0, 0.1 * np.sin(2.0)]), abs=1e-6)
    assert info["gradient_norm"] < 1e-3
    # It ends where the valley ends instead of wandering: few steps, no climb.
    assert info["steps"] < 40 and np.all(points[:, 0] <= 2.0 + 0.02)


def test_a_deep_product_well_is_an_accepted_terminus_and_a_reactant_complex_is_not():
    path, info = assemble_reaction_path(CORE, potential, gradient, [1.0, 1.0], product_well_drop=1e-2,
                                        **OPTIONS)
    reactant, product = info["reactant_termination"], info["product_termination"]
    assert reactant["status"] == product["status"] == "minimum_reached"
    assert product["converged"] and product["accepted"] == "product_well"
    assert product["drop_below_top"] == pytest.approx(product["barrier_top_energy"] - product["end_energy"])
    assert product["drop_below_top"] > 1e-2
    assert not reactant["converged"] and reactant["accepted"] is None
    assert "pre-reaction complex" in reactant["reason"]
    assert path[0][0] == pytest.approx(-2.0, abs=0.02) and path[-1][0] == pytest.approx(2.0, abs=0.02)
    assert not info["termini_accepted"] and not info["asymptotes_converged"]

    gates = validity_gates({"path_termination": {"reactant": reactant, "product": product}})
    assert not gates["valid"]
    (reason,) = gates["failures"]
    assert "reactant: minimum_reached" in reason and "pre-reaction complex" in reason
    assert "product" not in reason
    detail = gates["gates"][0]["detail"]
    assert detail["product"]["accepted"] == "product_well"
    assert detail["reactant"]["end_energy"] == pytest.approx(reactant["end_energy"])


def test_a_shallow_or_unrequested_product_well_is_not_accepted():
    _, deep = assemble_reaction_path(CORE, potential, gradient, [1.0, 1.0], product_well_drop=5e-2, **OPTIONS)
    product = deep["product_termination"]
    assert not product["converged"] and "not committed" in product["reason"]
    assert product["required_drop"] == pytest.approx(5e-2)
    _, plain = assemble_reaction_path(CORE, potential, gradient, [1.0, 1.0], **OPTIONS)
    assert not plain["product_termination"]["converged"] and plain["product_well_drop"] is None
    with pytest.raises(ValueError, match="product_well_drop"):
        assemble_reaction_path(CORE, potential, gradient, [1.0, 1.0], product_well_drop=-1.0, **OPTIONS)


def test_an_accepted_product_well_and_a_reactant_asymptote_pass_the_path_gate():
    reactant = {"status": "asymptote_converged", "converged": True, "accepted": "asymptote", "steps": 80,
                "arc_length": 20.0, "tail_energy_range": 5e-7, "asymptote_tolerance": 1e-6}
    product = {"status": "minimum_reached", "converged": True, "accepted": "product_well", "steps": 12,
               "arc_length": 3.0, "tail_energy_range": None, "asymptote_tolerance": 1e-6,
               "drop_below_top": 2.6e-2, "required_drop": 1e-2}
    gates = validity_gates({"path_termination": {"reactant": reactant, "product": product}})
    assert gates["valid"] and gates["gates"][0]["passed"]


# --- the 1D quantum box of a path that ends in a product well ---------------

def test_product_absorber_covers_only_the_committed_part_of_a_terminal_well():
    axis = np.linspace(0.0, 10.0, 201)
    # Long reactant channel, barrier at 7, product well bottom at the end.
    values = np.where(axis < 7.0, 0.01 * np.exp(-(axis - 7.0) ** 2), 0.01 - 0.05 * (axis - 7.0) / 3.0)
    cap = _product_cap(axis, values, 7.0, default=2.0, drop=0.02)
    assert cap["rule"] == "committed_product_well"
    assert cap["committed_arc"] == pytest.approx(8.2, abs=0.05) and cap["width"] == pytest.approx(1.8, abs=0.05)
    # A product channel that runs on keeps the default absorber.
    longer = np.linspace(0.0, 14.0, 281)
    values = np.where(longer < 7.0, 0.01 * np.exp(-(longer - 7.0) ** 2), 0.01 - 0.05 * np.minimum(longer - 7.0, 3.0) / 3.0)
    assert _product_cap(longer, values, 7.0, default=2.0, drop=0.02) == {
        "width": 2.0, "committed_arc": pytest.approx(8.2, abs=0.05), "rule": "default"}
    # A channel that never drops far enough keeps the default too.
    assert _product_cap(axis, np.zeros_like(axis), 7.0, default=2.0, drop=0.02)["rule"] == "default"


def eckart(low=-6.0, high=6.0, points=241):
    axis = np.linspace(low, high, points)
    values = 0.01 / np.cosh(axis / 0.6) ** 2 - 0.004 * (1 + np.tanh(axis / 0.6))
    return SubspaceModel((axis,), values, (1836.0,), 0.0, "asymptotic", low + 0.25 * (high - low))


def test_a_cap_width_pair_reproduces_the_scalar_cap_and_checks_each_end():
    model, beta = eckart(), 1.0 / 9.5e-4
    scalar = exact_quantum_rate(model, beta, cap_width=2.4)
    pair = exact_quantum_rate(model, beta, cap_width=(2.4, 2.4))
    assert pair.rate == pytest.approx(scalar.rate, rel=1e-12)
    assert pair.diagnostics["cap_width"] == scalar.diagnostics["cap_width"] == 2.4
    narrow = exact_quantum_rate(model, beta, cap_width=(2.4, 1.6))
    assert narrow.diagnostics["cap_width"] == [2.4, 1.6]
    assert narrow.rate == pytest.approx(scalar.rate, rel=0.05)
    # Each end is checked against the dividing surface with its own width.
    near = eckart(-8.0, 4.0)
    assert exact_quantum_rate(near, beta, cap_width=(5.5, 3.5)).rate > 0
    with pytest.raises(ValueError, match="between the absorbing regions"):
        exact_quantum_rate(near, beta, cap_width=(3.5, 4.5))
    with pytest.raises(ValueError, match="pair"):
        exact_quantum_rate(model, beta, cap_width=(1.0, 1.0, 1.0))


def test_path_model_gives_a_terminal_product_well_its_own_absorber(monkeypatch):
    from types import SimpleNamespace

    from pyrpmd.analysis import subspace_pipeline as pipeline

    axis = np.linspace(0.0, 10.0, 201)
    # Long reactant channel, barrier at 7, a product well whose bottom ends the path.
    values = np.where(axis < 7.0, 0.01 * np.exp(-(axis - 7.0) ** 2), 0.01 - 0.05 * (axis - 7.0) / 3.0)

    def projection(*args, provenance=None, **kwargs):
        return SubspaceModel((axis,), values, (1.0,), 7.0, "asymptotic", None, provenance)

    monkeypatch.setattr(pipeline, "project_path_subspace", projection)
    path = np.column_stack([axis, np.zeros((len(axis), 2))])
    beta = 1.0 / 1e-3
    run = SimpleNamespace(cartesian_masses=np.ones(3), beta=beta, xi_star=7.0,
                          energy=lambda x: float(np.interp(x[0], axis, values)), gradient=lambda x: np.zeros(3),
                          xi=lambda x: float(x[0]))
    options = {**pipeline.DEFAULTS["quantum"], "product_drop_kt": 20.0}
    model, quantum, info = pipeline.path_model(run, path, options)
    assert info["product_absorber"]["rule"] == "committed_product_well"
    assert quantum["cap_width"][0] == pytest.approx(0.2 * 10.0)
    assert quantum["cap_width"][1] == pytest.approx(10.0 - info["product_absorber"]["committed_arc"])
    assert info["product_absorber"]["committed_arc"] == pytest.approx(8.2, abs=0.05)
    # The product threshold is read where products are absorbed, inside the well.
    assert info["channel_thresholds"][1] <= 0.01 - 20.0 / beta
    # With the default drop (15 kT = 0.015) the committed part is wider than the
    # default absorber, which is then kept unchanged.
    model, quantum, info = pipeline.path_model(run, path, dict(pipeline.DEFAULTS["quantum"]))
    assert info["product_absorber"]["rule"] == "default" and quantum["cap_width"] == pytest.approx(2.0)


def test_a_supplied_absorber_is_checked_on_the_dividing_surface_not_against_end_caps():
    # Barrier 15% of the box from the product end: the default 20% end caps
    # would cover it, but a supplied absorber that vanishes there is valid.
    model = eckart(-10.0, 2.0)
    beta = 1.0 / 9.5e-4
    axis = model.axes[0]
    absorber = lambda points: np.where(points[:, 0] > 1.2, 0.05 * (points[:, 0] - 1.2), 0.0) + \
        np.where(points[:, 0] < -8.0, 0.05 * (-8.0 - points[:, 0]), 0.0)
    assert exact_quantum_rate(model, beta, absorber=absorber).rate > 0
    with pytest.raises(ValueError, match="between the absorbing regions"):
        exact_quantum_rate(model, beta)
    covering = lambda points: np.where(points[:, 0] > -0.5, 0.05, 0.0)
    with pytest.raises(ValueError, match="between the absorbing regions"):
        exact_quantum_rate(model, beta, absorber=covering)
    assert axis[0] < 0.0 < axis[-1]


def test_thermoneutral_shallow_vdw_product_well_passes_at_high_temperature_while_shoulder_well_fails():
    """High-T thermoneutral exit with 15 kT > classical barrier accepts shallow asymptotic vdW well."""
    kb = 3.166811563e-6
    barrier_h = 0.01535
    vdw_depth = 1.0e-4

    def vdw_pot(q):
        x, y = q
        sech2 = 1.0 / np.cosh(x / 1.5) ** 2
        vdw = -vdw_depth * np.exp(-((x - 7.5) / 2.2) ** 2)
        return barrier_h * sech2 + vdw + 0.1 * y ** 2

    def vdw_grad(q):
        x, y = q
        sech2 = 1.0 / np.cosh(x / 1.5) ** 2
        dv = -2.0 * barrier_h / 1.5 * sech2 * np.tanh(x / 1.5)
        dv += 2.0 * vdw_depth * (x - 7.5) / (2.2 ** 2) * np.exp(-((x - 7.5) / 2.2) ** 2)
        return np.array([dv, 0.2 * y])

    core = np.column_stack([np.linspace(-0.6, 0.6, 5), np.zeros(5)])
    for temp_k, expected_accepted in ((200.0, "product_well"), (300.0, "product_well"), (400.0, "product_asymptote")):
        beta = 1.0 / (kb * temp_k)
        _, info = assemble_reaction_path(
            core, vdw_pot, vdw_grad, [1.0, 1.0], step=0.4, rigid_body=False,
            product_well_drop=15.0 / beta, product_asymptote_tolerance=0.3 / beta,
        )
        assert info["termini_accepted"], f"failed at {temp_k} K: {info['product_termination']}"
        assert info["product_termination"]["accepted"] == expected_accepted
        gates = validity_gates({"path_termination": {"reactant": info["reactant_termination"],
                                                     "product": info["product_termination"]}})
        assert gates["valid"]

    # Negative case: a shallow dimple high on the product shoulder (above asymptote) must STILL be rejected!
    def shoulder_pot(q):
        x, y = q
        base = barrier_h / np.cosh(x / 3.0) ** 2
        dimple = -3e-3 * np.exp(-((x - 1.5) / 0.4) ** 2)
        return base + dimple + 0.1 * y ** 2

    def shoulder_grad(q):
        x, y = q
        sech2 = 1.0 / np.cosh(x / 3.0) ** 2
        dv = -2.0 * barrier_h / 3.0 * sech2 * np.tanh(x / 3.0)
        dv += 2.0 * 3e-3 * (x - 1.5) / (0.4 ** 2) * np.exp(-((x - 1.5) / 0.4) ** 2)
        return np.array([dv, 0.2 * y])

    beta_400 = 1.0 / (kb * 400.0)
    _, bad_info = assemble_reaction_path(
        core, shoulder_pot, shoulder_grad, [1.0, 1.0], step=0.25, rigid_body=False,
        product_well_drop=15.0 / beta_400, product_asymptote_tolerance=0.3 / beta_400,
    )
    assert bad_info["product_termination"]["status"] == "minimum_reached"
    assert not bad_info["product_termination"]["converged"]
    assert "not committed" in bad_info["product_termination"]["reason"]
    with pytest.raises(ValueError, match="product_asymptote_tolerance"):
        assemble_reaction_path(core, vdw_pot, vdw_grad, [1.0, 1.0], step=0.4, rigid_body=False,
                               product_well_drop=0.01, product_asymptote_tolerance=-1e-4)


# --- long-range ionic (-C_n / R^n) asymptotes & negative guards --------------

AMU = 1822.888486


def test_long_range_ionic_tail_with_hindered_rotor_reaches_asymptote_via_adaptive_steps():
    """Long-range -C_2/R^2 - C_4/R^4 and pure -C_4/R^4 tails converge cleanly without soft-rotor U-turns."""
    mu_ion = 0.95 * AMU
    masses_rot = [mu_ion, 3.0 * AMU]

    def ion_dipole_rotor(q):
        R, theta = q
        v_long = 0.05 * np.exp(-2.0 * (R - 4.2)) - 0.58 / (R**2 + 6.0) - 7.3 / (R**4 + 80.0)
        v_rot = 0.01 * (1.0 - np.cos(theta) ** 2) * np.exp(-(R - 4.2) / 1.8)
        return v_long + v_rot

    def ion_dipole_rotor_grad(q):
        R, theta = q
        dv = (
            -0.10 * np.exp(-2.0 * (R - 4.2))
            + 2.0 * 0.58 * R / (R**2 + 6.0) ** 2
            + 4.0 * 7.3 * R**3 / (R**4 + 80.0) ** 2
        )
        env = 0.01 * np.exp(-(R - 4.2) / 1.8)
        dv -= (1.0 / 1.8) * env * (1.0 - np.cos(theta) ** 2)
        dtheta = env * 2.0 * np.cos(theta) * np.sin(theta)
        return np.array([dv, dtheta])

    # Start on the rising outer wall (R = 6 > R_min = 5.3) with a 2-degree noisy tangent.
    t_tilted = np.array([np.cos(np.radians(2.0)), np.sin(np.radians(2.0))])
    pts, info = relaxed_path(
        ion_dipole_rotor, ion_dipole_rotor_grad, [6.0, 0.02], t_tilted, masses_rot,
        step=10.0, rigid_body=False, asymptote_tolerance=1e-6, patience=20, return_info=True,
    )
    assert info["status"] == "asymptote_converged" and info["converged"]
    assert info["unresolved_turns"] == 0
    assert info["steps"] < 140 and info["arc_length"] > 5000.0
    assert info["max_step_used"] > 20.0 * 10.0
    assert 1.8 <= info["tail_decay_exponent"] <= 3.5
    assert info["tail_energy_range"] < 1e-6
    assert pts[-1, 0] > 120.0 and np.all(np.diff(pts[:, 0]) > 0)

    # Pure -C_4/R^4 heavy ion--induced-dipole tail recovers local exponent p ~= 4 and spline accuracy.
    mu_heavy = 4.0 * AMU

    def c4_tail(q):
        R, y = q
        return -6.0 / (R**4 + 50.0) + 0.08 * y**2

    def c4_tail_grad(q):
        R, y = q
        return np.array([24.0 * R**3 / (R**4 + 50.0) ** 2, 0.16 * y])

    pts4, info4 = relaxed_path(
        c4_tail, c4_tail_grad, [5.0, 0.0], [1.0, 0.0], [mu_heavy, mu_heavy],
        step=2.0, rigid_body=False, asymptote_tolerance=1e-6, patience=15, return_info=True,
    )
    assert info4["status"] == "asymptote_converged" and info4["converged"]
    assert info4["steps"] < 160 and info4["arc_length"] > 1500.0
    assert info4["tail_decay_exponent"] == pytest.approx(4.0, abs=0.25)
    # Adaptive knot spacing keeps linear potential interpolation accurate to asymptote_tolerance.
    mw = pts4 * np.sqrt(mu_heavy)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(mw, axis=0), axis=1))]
    knot_e = np.array([c4_tail(p) for p in pts4])
    fine_arc = np.linspace(40.0, arc[-1], 400)
    fine_R = np.interp(fine_arc, arc, pts4[:, 0])
    exact_e = np.array([c4_tail([r_val, 0.0]) for r_val in fine_R])
    assert np.max(np.abs(np.interp(fine_arc, arc, knot_e) - exact_e)) < 1e-6


def test_ion_molecule_reaction_with_c4_complexes_reaches_accepted_termini_and_stable_bath():
    """Realistic -C_3/R^3 - C_4/R^4 ion-molecule reaction reaches valid termini across assembly modes."""
    masses = [2.0 * AMU, 2.0 * AMU]

    # Reaction coordinate x (bohr): free reactants at x -> -inf (V -> 0),
    # pre-reaction ion--quadrupole/induced-dipole complex near x = -4.2,
    # central barrier at x = 0, post-reaction ion-dipole complex near x = +4.2,
    # and separated exothermic products at x -> +inf (V -> -0.005 Eh).
    def ion_rxn_profile(x):
        r2 = x * x
        barrier = 0.018 / np.cosh(x / 1.1) ** 2
        pre_post = -0.55 / (r2 + 12.0) ** 1.5 - 4.8 / (r2**2 + 90.0)
        exo = -0.005 * 0.5 * (1.0 + np.tanh(x / 1.8))
        return barrier + pre_post + exo

    def ion_rxn_slope(x):
        r2 = x * x
        sech2 = 1.0 / np.cosh(x / 1.1) ** 2
        d_bar = -2.0 * 0.018 / 1.1 * sech2 * np.tanh(x / 1.1)
        d_tail = 3.0 * 0.55 * x / (r2 + 12.0) ** 2.5 + 4.0 * 4.8 * x**3 / (r2**2 + 90.0) ** 2
        d_exo = -0.005 * 0.5 / (1.8 * np.cosh(x / 1.8) ** 2)
        return d_bar + d_tail + d_exo

    def ion_pes(q):
        x, y = q
        bend = 0.15 * np.exp(-(x / 3.0) ** 2)
        return ion_rxn_profile(x) + 0.06 * (y - bend) ** 2

    def ion_grad(q):
        x, y = q
        bend = 0.15 * np.exp(-(x / 3.0) ** 2)
        dbend = -2.0 * x / 9.0 * bend
        dy = y - bend
        return np.array([ion_rxn_slope(x) - 0.12 * dy * dbend, 0.12 * dy])

    xs_core = np.linspace(-0.6, 0.6, 7)
    core_ts = np.column_stack([xs_core, 0.15 * np.exp(-(xs_core / 3.0) ** 2)])

    # (a) Core near TS: reactant climbs out of pre-reaction complex to R_inf = 25 bohr without overshoot;
    #     product commits inside the post-reaction complex well.
    r_inf = 25.0
    reactant_xi = lambda q: ((r_inf + q[0]) / (r_inf - 4.2), np.array([1.0 / (r_inf - 4.2), 0.0]))
    path_a, info_a = assemble_reaction_path(
        core_ts, ion_pes, ion_grad, masses, step=8.0, rigid_body=False,
        product_well_drop=0.012, reactant_coordinate=reactant_xi, reactant_target=0.0,
    )
    r_a, p_a = info_a["reactant_termination"], info_a["product_termination"]
    assert info_a["termini_accepted"]
    assert r_a["status"] == "coordinate_target_reached" and r_a["accepted"] == "reactant_reference"
    assert len(r_a["minima"]) == 1 and r_a["max_step_used"] > 8.0
    step_bohr = 8.0 / np.sqrt(masses[0])
    assert -r_inf - 1.05 * step_bohr <= path_a[0, 0] <= -r_inf
    assert p_a["status"] == "minimum_reached" and p_a["accepted"] == "product_well"
    assert validity_gates({"path_termination": {"reactant": r_a, "product": p_a}})["valid"]

    # And with a far target (R_inf = 80 bohr), the reactant climb converges to the -C_3/R^3 - C_4/R^4 asymptote:
    far_xi = lambda q: ((80.0 + q[0]) / (80.0 - 4.2), np.array([1.0 / (80.0 - 4.2), 0.0]))
    _, info_far = assemble_reaction_path(
        core_ts, ion_pes, ion_grad, masses, step=8.0, rigid_body=False,
        product_well_drop=0.012, reactant_coordinate=far_xi, reactant_target=0.0,
    )
    assert info_far["termini_accepted"]
    assert info_far["reactant_termination"]["status"] == "asymptote_converged"
    assert info_far["reactant_termination"]["accepted"] == "asymptote"

    mw_a = path_a * np.sqrt(masses)[None, :]
    arc_a = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(mw_a, axis=0), axis=1))]
    model_a = project_path_subspace(
        ion_pes, ion_grad, path_a, masses, np.linspace(0.0, arc_a[-1], 121), rigid_body=False
    )
    assert model_a.provenance["bath_stable"]

    # (b) When the product complex is shallower than product_well_drop, product_coordinate climbs
    #     out across the long-range -C_3/R^3 - C_4/R^4 tail to separated ionic products.
    product_xi = lambda q: ((r_inf - q[0]) / (r_inf - 4.2), np.array([-1.0 / (r_inf - 4.2), 0.0]))
    path_b, info_b = assemble_reaction_path(
        core_ts, ion_pes, ion_grad, masses, step=8.0, rigid_body=False,
        product_well_drop=0.05,
        reactant_coordinate=reactant_xi, reactant_target=0.0,
        product_coordinate=product_xi, product_target=0.0,
    )
    assert info_b["termini_accepted"]
    assert info_b["product_termination"]["status"] == "coordinate_target_reached"
    assert info_b["product_termination"]["accepted"] == "product_reference"
    assert r_inf <= path_b[-1, 0] <= r_inf + 1.05 * step_bohr
    assert validity_gates({"path_termination": {"reactant": info_b["reactant_termination"],
                                                "product": info_b["product_termination"]}})["valid"]

    # (c) Sampled core extending past both ion-dipole complex minima (e.g. centroid_all / pmf_minimum):
    #     both ends climb their -C_3/R^3 - C_4/R^4 attractive tails directly to asymptote_converged.
    xs_wide = np.linspace(-5.5, 5.5, 23)
    core_wide = np.column_stack([xs_wide, 0.15 * np.exp(-(xs_wide / 3.0) ** 2)])
    path_c, info_c = assemble_reaction_path(
        core_wide, ion_pes, ion_grad, masses, step=8.0, rigid_body=False,
        asymptote_tolerance=1e-6, patience=20,
    )
    assert info_c["termini_accepted"]
    assert info_c["reactant_termination"]["accepted"] == "asymptote"
    assert info_c["product_termination"]["accepted"] == "asymptote"
    assert info_c["reactant_continuation_points"] < 140
    assert info_c["product_continuation_points"] < 140
    assert validity_gates({"path_termination": {"reactant": info_c["reactant_termination"],
                                                "product": info_c["product_termination"]}})["valid"]
    mw_c = path_c * np.sqrt(masses)[None, :]
    arc_c = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(mw_c, axis=0), axis=1))]
    model_c = project_path_subspace(
        ion_pes, ion_grad, path_c, masses, np.linspace(0.0, arc_c[-1], 161), rigid_body=False
    )
    assert model_c.provenance["bath_stable"]


def test_ionic_negative_cases_reject_shoulder_dimples_midhill_cuts_and_nonintegrable_ramps():
    """Adaptive ionic tail handling must still reject shoulder dimples, mid-hill cuts, and non-asymptotic ramps."""
    masses = [2.0 * AMU, 2.0 * AMU]

    # 1. Non-asymptotic shoulder dimple on an ionic barrier flank: adaptive descent must not jump
    #    over the dimple, and assemble_reaction_path + validity_gates must reject it.
    def ionic_shoulder_pot(q):
        x, y = q
        base = 0.020 / np.cosh(x / 2.5) ** 2 - 2.0 / (x**4 + 120.0)
        dimple = -2.5e-3 * np.exp(-((x - 1.8) / 0.45) ** 2)
        return base + dimple + 0.08 * y**2

    def ionic_shoulder_grad(q):
        x, y = q
        sech2 = 1.0 / np.cosh(x / 2.5) ** 2
        dv = -2.0 * 0.020 / 2.5 * sech2 * np.tanh(x / 2.5) + 8.0 * x**3 / (x**4 + 120.0) ** 2
        dv += 2.0 * 2.5e-3 * (x - 1.8) / (0.45**2) * np.exp(-((x - 1.8) / 0.45) ** 2)
        return np.array([dv, 0.16 * y])

    core = np.column_stack([np.linspace(-3.5, 0.5, 9), np.zeros(9)])
    _, shoulder_info = assemble_reaction_path(
        core, ionic_shoulder_pot, ionic_shoulder_grad, masses, step=6.0, rigid_body=False,
        product_well_drop=0.015, product_asymptote_tolerance=3e-4,
    )
    prod = shoulder_info["product_termination"]
    assert prod["status"] == "minimum_reached"
    assert not prod["converged"] and prod["accepted"] is None
    assert "not committed" in prod["reason"]
    assert not shoulder_info["termini_accepted"]
    gates_shoulder = validity_gates({"path_termination": {"reactant": shoulder_info["reactant_termination"],
                                                          "product": prod}})
    assert not gates_shoulder["valid"] and "not committed" in gates_shoulder["failures"][0]

    # 2. Constant-slope linear ramp: never triggers adaptive step growth and fails with asymptote_not_approached.
    ramp_pot = lambda q: -2e-4 * q[0] + 0.1 * q[1] ** 2
    ramp_grad = lambda q: np.array([-2e-4, 0.2 * q[1]])
    _, ramp_info = relaxed_path(
        ramp_pot, ramp_grad, [0.0, 0.0], [1.0, 0.0], [1.0, 1.0],
        step=0.25, rigid_body=False, asymptote_tolerance=1e-6, patience=6, return_info=True,
    )
    assert ramp_info["status"] == "asymptote_not_approached" and not ramp_info["converged"]
    assert ramp_info["max_step_used"] == pytest.approx(0.25, rel=1e-9)

    # 3. Logarithmically diverging channel (-c * ln x): gradient decays as 1/x -> 0, yet V -> -inf
    #    has no finite asymptote (d L_g / ds = 1.0 > 0.70), so it must NOT grow steps or pass as asymptotic,
    #    whereas a matched-slope -C_4 / x^4 tail from the same point converges cleanly.
    log_pot = lambda q: -5e-2 * np.log(max(q[0], 1.0)) + 0.1 * q[1] ** 2
    log_grad = lambda q: np.array([-5e-2 / max(q[0], 1.0), 0.2 * q[1]])
    _, log_info = relaxed_path(
        log_pot, log_grad, [200.0, 0.0], [1.0, 0.0], [1.0, 1.0],
        step=0.25, rigid_body=False, asymptote_tolerance=1e-6, patience=6, return_info=True,
    )
    assert log_info["status"] == "asymptote_not_approached" and not log_info["converged"]
    assert log_info["max_step_used"] == pytest.approx(0.25, rel=1e-9)
    gates_log = validity_gates({"path_termination": {"reactant": log_info, "product": log_info}})
    assert not gates_log["valid"] and "asymptote_not_approached" in gates_log["failures"][0]

    # Matched initial slope dV/dx(200) = +2.5e-4 on an integrable -C_4 / x^4 tail (4 * C_4 / 200^5 = 2.5e-4):
    c4_matched = 0.25 * 2.5e-4 * (200.0**5)
    matched_pot = lambda q: -c4_matched / max(q[0], 1.0) ** 4 + 0.1 * q[1] ** 2
    matched_grad = lambda q: np.array([4.0 * c4_matched / max(q[0], 1.0) ** 5, 0.2 * q[1]])
    _, matched_info = relaxed_path(
        matched_pot, matched_grad, [200.0, 0.0], [1.0, 0.0], [1.0, 1.0],
        step=0.25, rigid_body=False, asymptote_tolerance=1e-6, patience=6, return_info=True,
    )
    assert matched_info["status"] == "asymptote_converged" and matched_info["converged"]
    assert matched_info["max_step_used"] > 10.0 * 0.25

    # 4. Mid-hill step-budgeted ionic continuation is rejected.
    c4_hill = lambda q: 4.0 / (q[0] ** 4 + 40.0) + 0.1 * q[1] ** 2
    c4_hill_grad = lambda q: np.array([-16.0 * q[0] ** 3 / (q[0] ** 4 + 40.0) ** 2, 0.2 * q[1]])
    hill_core = np.column_stack([np.linspace(-0.5, 0.5, 5), np.zeros(5)])
    _, cut_info = assemble_reaction_path(
        hill_core, c4_hill, c4_hill_grad, masses, step=4.0, max_steps=12, rigid_body=False,
    )
    assert not cut_info["termini_accepted"]
    assert cut_info["product_termination"]["status"] == "max_steps_exhausted"
    gates_cut = validity_gates({"path_termination": {"reactant": cut_info["reactant_termination"],
                                                     "product": cut_info["product_termination"]}})
    assert not gates_cut["valid"] and "max_steps_exhausted" in gates_cut["failures"][0]


def test_molecular_9d_cartesian_ionic_asymptote_preserves_com_and_bath_stability(monkeypatch):
    """Full 9D Cartesian ion + diatomic (rigid_body=True) reaches -C_3/R^3 - C_4/R^4 asymptote cleanly."""
    import pyrpmd.analysis.subspace_model as sm

    atom_masses = np.array([16.0, 1.007825, 1.007825]) * AMU
    cart_masses = np.repeat(atom_masses, 3)

    def mol_parts(x):
        g = np.asarray(x, dtype=float).reshape(3, 3)
        com_h2 = 0.5 * (g[1] + g[2])
        vec_r = g[0] - com_h2
        vec_b = g[2] - g[1]
        R = float(np.linalg.norm(vec_r))
        b = float(np.linalg.norm(vec_b))
        u_r = vec_r / R
        u_b = vec_b / b
        cos_th = float(u_r @ u_b)
        # Repulsive core + ion-quadrupole (-C_3/R^3) + ion-induced-dipole (-C_4/R^4) + H2 stretch + hindered rotor
        v_sep = 0.04 * np.exp(-2.0 * (R - 4.0)) - 0.45 / (R**3 + 20.0) - 4.5 / (R**4 + 60.0)
        dv_dR = (
            -0.08 * np.exp(-2.0 * (R - 4.0))
            + 3.0 * 0.45 * R**2 / (R**3 + 20.0) ** 2
            + 4.0 * 4.5 * R**3 / (R**4 + 60.0) ** 2
        )
        v_bond = 0.18 * (b - 1.40) ** 2
        dv_db = 0.36 * (b - 1.40)
        env = 0.004 * np.exp(-(R - 4.0) / 2.2)
        denv_dR = -(1.0 / 2.2) * env
        one_m_c2 = 1.0 - cos_th**2
        v_rot = env * one_m_c2
        # d(cos_th)/d(vec_r) = (u_b - cos_th * u_r) / R; d(cos_th)/d(vec_b) = (u_r - cos_th * u_b) / b
        d_vec_r = (dv_dR + denv_dR * one_m_c2) * u_r - 2.0 * env * cos_th * (u_b - cos_th * u_r) / R
        d_vec_b = dv_db * u_b - 2.0 * env * cos_th * (u_r - cos_th * u_b) / b
        grad = np.zeros((3, 3), dtype=float)
        grad[0] = d_vec_r
        grad[1] = -0.5 * d_vec_r - d_vec_b
        grad[2] = -0.5 * d_vec_r + d_vec_b
        return v_sep + v_bond + v_rot, grad.ravel()

    mol_pot = lambda x: mol_parts(x)[0]
    mol_grad = lambda x: mol_parts(x)[1]

    def make_geom(R, tilt=0.03):
        # Put COM at origin: m0 * z0 + (m1 + m2) * z_h2 = 0
        m_tot = atom_masses.sum()
        z0 = (atom_masses[1] + atom_masses[2]) / m_tot * R
        zh = -atom_masses[0] / m_tot * R
        dx = 0.70 * np.sin(tilt)
        dz = 0.70 * np.cos(tilt)
        return np.array([0.0, 0.0, z0, -dx, 0.0, zh - dz, dx, 0.0, zh + dz])

    start = make_geom(5.8, tilt=0.04)
    prev = make_geom(5.5, tilt=0.04)
    direction = (start - prev) * np.sqrt(cart_masses)
    pts, info = relaxed_path(
        mol_pot, mol_grad, start, direction, cart_masses,
        step=8.0, rigid_body=True, asymptote_tolerance=1e-6, patience=20, return_info=True,
    )
    assert info["status"] == "asymptote_converged" and info["converged"]
    assert info["unresolved_turns"] == 0 and info["steps"] < 300
    assert info["max_step_used"] > 5.0 * 8.0
    com = lambda x: (x.reshape(3, 3) * atom_masses[:, None]).sum(axis=0) / atom_masses.sum()
    np.testing.assert_allclose(com(pts[-1]), com(start), atol=1e-6)
    g_end = pts[-1].reshape(3, 3)
    assert float(np.linalg.norm(g_end[2] - g_end[1])) == pytest.approx(1.40, abs=1e-3)

    mw = pts * np.sqrt(cart_masses)[None, :]
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(mw, axis=0), axis=1))]
    model = project_path_subspace(
        mol_pot, mol_grad, pts, cart_masses, np.linspace(0.0, arc[-1], 81),
        rigid_body=True, finite_difference_step=5e-3 * float(np.sqrt(cart_masses.min())),
    )
    assert model.provenance["bath_stable"]
    assert validity_gates({"path_termination": {"reactant": info, "product": info}, **model.provenance})["valid"]

    # Basis-rotation invariance across LAPACK/BLAS QR sign & angle conventions:
    orig_vc = sm._vibrational_complement
    rng = np.random.default_rng(20)

    def rotated_vc(x, t, sqrt_m, rigid_body):
        w = orig_vc(x, t, sqrt_m, rigid_body)
        if w.shape[1] == 2:
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            flip = float(rng.choice([-1.0, 1.0]))
            rot = np.array([[np.cos(ang), -flip * np.sin(ang)], [np.sin(ang), flip * np.cos(ang)]])
            return w @ rot
        return w

    monkeypatch.setattr(sm, "_vibrational_complement", rotated_vc)
    _, info_rot = relaxed_path(
        mol_pot, mol_grad, start, direction, cart_masses,
        step=8.0, rigid_body=True, asymptote_tolerance=1e-6, patience=20, return_info=True,
    )
    assert info_rot["status"] == "asymptote_converged" and info_rot["converged"]
    assert info_rot["steps"] == info["steps"]
    assert info_rot["max_step_used"] == pytest.approx(info["max_step_used"], rel=1e-6)
