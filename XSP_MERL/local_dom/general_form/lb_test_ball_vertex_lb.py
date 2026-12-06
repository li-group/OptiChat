"""
Tests for ball_vertex_lb.py.

Run from the folder that contains both files:
    pytest -q test_ball_vertex_lb.py

Tests on the real LandS instances run when the data are found: set
BALL_VERTEX_LB_ROOT to the folder that contains lands_generated_instances/
(for example general_form/), or put this file inside that folder.
Otherwise they are skipped.

Hand-computed toy instances
---------------------------
toy_complete:   Q(x, xi) = 3 max(xi - x, 0)   (complete recourse), c = 1,
                x_EV = 1, x_star = 2, xi_hat = 3.
                Delta(xi) = -1 for xi <= 1, 3 xi - 4 on [1, 2], 2 for xi >= 2,
                Delta(3) = 2, so gamma_0 = 3 - 4/3 = 5/3.
                Box bound: phi(r) = 2 - 6 r, so 1/3.

toy_incomplete: own capacity y1 <= x (cost 1), outside capacity y2 <= xi_2
                (cost 10), demand y1 + y2 >= xi_1; c = 2, x_EV = 1,
                x_star = 2, xi_hat = (2, 2), Delta(xi_hat) = 7.
                Delta = 9 xi_1 - 11 on the relevant piece, so gamma_0 = 7/9
                in every norm.  psi = 10 xi_1 - 11 - Q(x_star, xi).
                Box bound: phi(r) = 7 - 20 r, so 0.35; LB_inf = max(7/18, 0.35).
"""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

import ball_vertex_lb as bv


# ---------------------------------------------------------------------------
# Toy instances
# ---------------------------------------------------------------------------

def toy_complete() -> bv.Instance:
    # one row:  -y <= -xi + x   (i.e. y >= xi - x)
    return bv.Instance(name="toy_complete", c=[1.0], d=[3.0], T=[[-1.0]], W=[[-1.0]], H=[[-1.0]],
                       xi=[[3.0]], x_star=[2.0], x_EV=[1.0], stored_cost_gaps={"scenario_1": 2.0})


def toy_incomplete(x_EV: float = 1.0, x_star: float = 2.0) -> bv.Instance:
    W = [[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]]
    H = [[0.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]
    T = [[-1.0], [0.0], [0.0]]
    return bv.Instance(name="toy_incomplete", c=[2.0], d=[1.0, 10.0], T=T, W=W, H=H,
                       xi=[[2.0, 2.0]], x_star=[x_star], x_EV=[x_EV],
                       stored_cost_gaps={"scenario_1": 7.0})


SETTINGS = bv.BoundSettings(rtol=1e-10, r_max=1e3)


def run(inst):
    return bv.run_instance(inst, SETTINGS)


# ---------------------------------------------------------------------------
# Recourse oracle
# ---------------------------------------------------------------------------

def test_recourse_values_and_bracket():
    inst = toy_incomplete()
    orc = bv.RecourseOracle(inst)
    ev = orc.solve(inst.x_EV, np.array([2.0, 2.0]))
    st = orc.solve(inst.x_star, np.array([2.0, 2.0]))
    assert ev.status == st.status == "optimal"
    assert ev.value == pytest.approx(11.0, abs=1e-9)
    assert st.value == pytest.approx(2.0, abs=1e-9)
    for sol in (ev, st):
        assert sol.lower <= sol.value + 1e-9 <= sol.upper + 2e-9
        assert np.all(sol.pi <= 0.0)
        assert np.all(inst.W.T @ sol.pi <= inst.d + 1e-12)
    # Nondegenerate EV point: the duals are unique, (cap1, cap2, demand) = (-9, 0, -10).
    assert ev.pi == pytest.approx([-9.0, 0.0, -10.0], abs=1e-8)


def test_infeasible_recourse_detected():
    inst = toy_incomplete()
    sol = bv.RecourseOracle(inst).solve(inst.x_star, np.array([10.0, 2.0]))  # demand 10 > 2 + 2
    assert sol.status == "infeasible" and sol.value == math.inf


def test_repair_dual_makes_pi_exactly_feasible():
    inst = toy_incomplete()
    orc = bv.RecourseOracle(inst)
    rng = np.random.default_rng(0)
    for _ in range(200):
        pi_raw = -rng.uniform(0, 12, size=3) + rng.normal(0, 1e-7, size=3)
        pi, scale = orc.repair_dual(pi_raw)
        assert np.all(pi <= 0.0)
        assert np.all(inst.W.T @ pi <= inst.d + 1e-12)
        assert 0.0 <= scale <= 1.0


def test_delta_status_classification():
    a = toy_incomplete()                       # x_EV = 1, x_star = 2
    orc = bv.RecourseOracle(a)
    assert bv.evaluate_delta(orc, np.array([2.0, 2.0])).status == "finite"
    assert bv.evaluate_delta(orc, np.array([2.0, 2.0])).value == pytest.approx(7.0, abs=1e-8)
    assert bv.evaluate_delta(orc, np.array([3.5, 2.0])).status == "plus_inf"     # EV short, x_star fine
    assert bv.evaluate_delta(orc, np.array([10.0, 2.0])).status == "undefined"   # both infeasible
    b = toy_incomplete(x_EV=2.0, x_star=1.0)   # swapped capacities
    assert bv.evaluate_delta(bv.RecourseOracle(b), np.array([3.5, 2.0])).status == "minus_inf"


def test_choose_scenario_with_and_without_stored_gaps():
    inst = toy_incomplete()
    assert bv.choose_scenario(inst) == 1
    inst.stored_cost_gaps = {}
    assert bv.choose_scenario(inst) == 1        # computed from Delta


def test_nonpositive_gap_is_rejected():
    inst = toy_incomplete(x_EV=2.0, x_star=1.0)  # x_EV is now the cheaper decision at xi_hat
    with pytest.raises(bv.LowerBoundError):
        bv.BallVertexBound(inst, inst.xi[0], SETTINGS)


# ---------------------------------------------------------------------------
# Line search
# ---------------------------------------------------------------------------

def test_search_concave_ray_smooth_cliff_and_cap():
    rr = bv.search_concave_ray(lambda r: (1.0 - r * r, "crossing"), 1.0, 1e-12, 1e-3, 1e3, 1e-12, 1e-15)
    assert rr.lo < 1.0 <= rr.hi + 1e-15 and rr.hi - rr.lo < 1e-10
    cliff = lambda r: ((1.0, "crossing") if r < 0.5 else (-math.inf, "x_star_infeasible"))  # noqa: E731
    rr = bv.search_concave_ray(cliff, 1.0, 1e-12, 1e-3, 1e3, 1e-12, 1e-15)
    assert rr.lo < 0.5 <= rr.hi and rr.cause_hi == "x_star_infeasible"
    capped = bv.search_concave_ray(lambda r: (1.0, "crossing"), 1.0, 1e-12, 1e-3, 10.0, 1e-12, 1e-15)
    assert capped.cause_hi == "capped" and capped.lo == 10.0 and capped.hi == math.inf


def test_search_requires_positive_start():
    with pytest.raises(bv.LowerBoundError):
        bv.search_concave_ray(lambda r: (0.0, "crossing"), 0.0, 1e-9, 1e-3, 1.0, 1e-9, 1e-12)


# ---------------------------------------------------------------------------
# Hand-computed bounds
# ---------------------------------------------------------------------------

def test_toy_complete_exact_values():
    r = run(toy_complete())
    assert r["delta_hat"] == pytest.approx(2.0, abs=1e-9)
    assert r["ball_vertex_l1"]["certified"]
    assert r["lb_l1"] == pytest.approx(5.0 / 3.0, rel=1e-5) and r["lb_l1"] <= 5.0 / 3.0
    assert r["box_linf"]["lb_inf_box"] == pytest.approx(1.0 / 3.0, rel=1e-5)
    assert r["lb_inf"] == pytest.approx(5.0 / 3.0, rel=1e-5)          # |J| = 1
    assert r["lb_l2"] == pytest.approx(5.0 / 3.0, rel=1e-5)
    assert r["checks"]["all_passed"]


def test_toy_incomplete_exact_values():
    r = run(toy_incomplete())
    assert r["delta_hat"] == pytest.approx(7.0, abs=1e-9)
    assert r["lb_l1"] == pytest.approx(7.0 / 9.0, rel=1e-5) and r["lb_l1"] <= 7.0 / 9.0
    assert r["box_linf"]["available"]
    assert r["box_linf"]["corner_signs_on_J"] == [1, -1]
    assert r["box_linf"]["lb_inf_box"] == pytest.approx(0.35, rel=1e-5)
    assert r["lb_inf"] == pytest.approx(7.0 / 18.0, rel=1e-5)
    assert r["lb_l2"] == pytest.approx(7.0 / 9.0 / math.sqrt(2.0), rel=1e-5)
    causes = {(ray["k"], ray["sign"]): ray["cause"] for ray in r["rays"]}
    assert causes[(0, -1)] == "crossing"               # the binding ray
    assert causes[(0, 1)] == "x_star_infeasible"       # xi_1 > 2 + xi_2 at r = 2
    assert causes[(1, -1)] == "x_star_infeasible"      # xi_2 < 0 at r = 2
    assert causes[(1, 1)] == "capped"
    assert r["ball_vertex_l1"]["binding_ray"]["k"] == 0 and r["ball_vertex_l1"]["binding_ray"]["sign"] == -1
    assert r["checks"]["all_passed"]


def test_psi_is_minorant_and_concave():
    inst = toy_incomplete()
    bvb = bv.BallVertexBound(inst, inst.xi[0], SETTINGS)
    rng = np.random.default_rng(1)
    for _ in range(300):
        xi = inst.xi[0] + rng.uniform(-3, 3, size=2)
        p, _ = bvb.psi(xi)
        de = bv.evaluate_delta(bvb.oracle, xi)
        if de.status == "finite":
            assert p <= de.value + 1e-8
        elif de.status in ("minus_inf", "undefined"):
            assert p == -math.inf          # x_star infeasible -> psi = -inf
    for _ in range(200):
        a, b = inst.xi[0] + rng.uniform(-2, 2, size=2), inst.xi[0] + rng.uniform(-2, 2, size=2)
        pa, pb, pm = bvb.psi(a)[0], bvb.psi(b)[0], bvb.psi(0.5 * (a + b))[0]
        if math.isfinite(pa) and math.isfinite(pb):
            assert pm >= 0.5 * (pa + pb) - 1e-8


def test_certificate_vertices_are_positive():
    inst = toy_incomplete()
    bvb = bv.BallVertexBound(inst, inst.xi[0], SETTINGS)
    res = bvb.l1_bound()
    assert res["certified"]
    vals = bvb.vertex_values(res["lb_l1"])
    assert len(vals) == 2 * len(inst.active_coords)
    assert min(vals) > bvb.margin


# ---------------------------------------------------------------------------
# Random LandS-like instances against brute force (grid in 2 active coordinates)
# ---------------------------------------------------------------------------

def random_lands_like(seed: int, complete: bool) -> bv.Instance:
    """2 plants x 2 modes; capacity rows have H = 0, demand rows H = -I."""
    rng = np.random.default_rng(seed)
    P, D = 2, 2
    ny = P * D + (D if complete else 0)
    W = np.zeros((P + D, ny))
    for i in range(P):
        for j in range(D):
            W[i, i * D + j] = 1.0             # capacity: sum_j y_ij <= x_i
            W[P + j, i * D + j] = -1.0        # demand:  -sum_i y_ij <= -xi_j
    if complete:
        for j in range(D):
            W[P + j, P * D + j] = -1.0        # unmet-demand slack
    d = np.concatenate([rng.uniform(1, 20, size=P * D), np.full(D if complete else 0, 60.0)])
    H = np.zeros((P + D, 2 + D))              # xi = (2 dummy capacity coordinates, demands)
    for j in range(D):
        H[P + j, 2 + j] = -1.0
    T = np.zeros((P + D, P))
    T[:P, :] = -np.eye(P)
    c = rng.uniform(1, 10, size=P)
    for _ in range(500):
        x_EV, x_star = rng.uniform(2, 6, size=P), rng.uniform(2, 6, size=P)
        xi_hat = np.concatenate([[0.0, 0.0], rng.uniform(0.5, 3.0, size=D)])
        inst = bv.Instance(name=f"rand{seed}", c=c, d=d, T=T, W=W, H=H, xi=[xi_hat],
                           x_star=x_star, x_EV=x_EV)
        de = bv.evaluate_delta(bv.RecourseOracle(inst), xi_hat)
        if de.status == "finite" and de.value > 0.05:
            inst.stored_cost_gaps = {"scenario_1": de.value}
            return inst
    pytest.skip("could not draw a positive-gap instance")


@pytest.mark.parametrize("seed,complete", [(s, c) for s in range(6) for c in (False, True)])
def test_random_instances_against_grid(seed, complete):
    inst = random_lands_like(seed, complete)
    r = run(inst)
    assert r["ball_vertex_l1"]["certified"]
    xi_hat = inst.xi[0]
    orc = bv.RecourseOracle(inst)
    span = max(2.0 * r["lb_l1"], 1.0)
    grid = np.linspace(-span, span, 61)
    best = {"l1": math.inf, "l2": math.inf, "linf": math.inf}
    for a in grid:
        for b in grid:
            de = bv.evaluate_delta(orc, xi_hat + np.array([0.0, 0.0, a, b]))
            dist = {"l1": abs(a) + abs(b), "l2": math.hypot(a, b), "linf": max(abs(a), abs(b))}
            violated = de.status == "finite" and de.upper <= 0.0
            # Validity of each certified radius: no violation strictly inside.
            for norm, key in (("l1", "lb_l1"), ("l2", "lb_l2"), ("linf", "lb_inf")):
                if dist[norm] < r[key]:
                    assert de.status in ("finite", "plus_inf"), (norm, a, b, de.status)
                    if de.status == "finite":
                        assert de.value > 0.0, (norm, a, b, de.value, r[key])
                if violated:
                    best[norm] = min(best[norm], dist[norm])
    for norm, key in (("l1", "lb_l1"), ("l2", "lb_l2"), ("linf", "lb_inf")):
        assert r[key] <= best[norm] + 1e-9


@pytest.mark.parametrize("seed", [4, 5])
def test_random_instances_are_not_vacuous(seed):
    """Guard against a test that passes trivially: violations must exist on the
    grid, and the bound must be a sizable fraction of the brute-force radius."""
    inst = random_lands_like(seed, complete=False)
    r = run(inst)
    orc = bv.RecourseOracle(inst)
    grid = np.linspace(-3.0, 3.0, 61)
    best = math.inf
    for a in grid:
        for b in grid:
            de = bv.evaluate_delta(orc, inst.xi[0] + np.array([0.0, 0.0, a, b]))
            if de.status == "finite" and de.upper <= 0.0:
                best = min(best, abs(a) + abs(b))
    assert math.isfinite(best)
    assert 0.5 * best <= r["lb_l1"] <= best + 1e-9


# ---------------------------------------------------------------------------
# Command line on a toy folder in the general_form layout
# ---------------------------------------------------------------------------

def _write_toy_folder(root: Path, inst: bv.Instance) -> None:
    d = root / "lands_generated_instances" / inst.name
    (d / "input_data").mkdir(parents=True)
    (d / "output_data").mkdir()
    mat = lambda A: {"rows": int(A.shape[0]), "cols": int(A.shape[1]), "data": A.ravel().tolist()}  # noqa: E731
    data = {"constraint_form": "T x + W y_s <= H xi_s", "c": inst.c.tolist(), "d": inst.d.tolist(),
            "T": mat(inst.T), "W": mat(inst.W), "H": mat(inst.H)}
    for i, v in enumerate(inst.xi, start=1):
        data[f"xi_{i}"] = v.tolist()
    (d / "input_data" / f"{inst.name}.json").write_text(json.dumps(data))
    (d / "output_data" / "stochastic_results.json").write_text(json.dumps({"x_star": inst.x_star.tolist()}))
    (d / "output_data" / "expectedvalue_results.json").write_text(json.dumps({"x_EV": inst.x_EV.tolist()}))
    (d / "output_data" / "cost_gap_diagnostics.json").write_text(json.dumps(
        {"scenario_cost_gaps": {k: {"cost_gap": v} for k, v in inst.stored_cost_gaps.items()}}))


def test_command_line_end_to_end(tmp_path):
    inst = toy_incomplete()
    _write_toy_folder(tmp_path, inst)
    loaded = bv.Instance.load(tmp_path, inst.name)
    for attr in ("c", "d", "T", "W", "H", "x_star", "x_EV"):
        assert np.array_equal(getattr(loaded, attr), getattr(inst, attr)), attr
    out = tmp_path / "out"
    assert bv.main(["--root", str(tmp_path), "--out", str(out)]) == 0
    rows = list(csv.DictReader((out / "ball_vertex_lb_summary.csv").open()))
    assert len(rows) == 1 and rows[0]["instance"] == inst.name
    assert float(rows[0]["lb_l1"]) == pytest.approx(7.0 / 9.0, rel=1e-5)
    assert (out / "instances" / f"{inst.name}.json").exists()


# ---------------------------------------------------------------------------
# Real LandS instances (skipped when the data folder is not available)
# ---------------------------------------------------------------------------

def _data_root():
    env = os.environ.get("BALL_VERTEX_LB_ROOT")
    cands = [Path(env)] if env else []
    cands.append(Path(__file__).resolve().parent)
    for c in cands:
        if (c / "lands_generated_instances").exists():
            return c
    return None


ROOT = _data_root()
needs_data = pytest.mark.skipif(ROOT is None, reason="LandS instances not found")

# Values from the benchmark run of 3 Dec 2026 (same code, SciPy 1.18 / HiGHS).
EXPECTED = {
    "lands_instance_small_1_1_1": (0.16247717088014452, 0.09380623834482027, 0.05415905696004817),
    "lands_instance_small_2_1_1": (0.11780928203632715, 0.05268591260273447, 0.02356185640726543),
    "lands_instance_small_3_1_5": (0.0359547723185455, 0.014678474333063626, 0.005992462053090917),
    "lands_instance_med_1_1_5": (0.08354509171113393, 0.026419277713483725, 0.008499598897232445),
    "lands_instance_med_2_1_5": (2.507134577993855, 0.6473393644847307, 0.2105589722882862),
    "lands_instance_med_3_1_1": (1.905386270261821, 0.42605732237002175, 0.14394384669799054),
}


@needs_data
@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_real_instance_matches_benchmark_and_is_valid(name):
    inst = bv.Instance.load(ROOT, name)
    r = bv.run_instance(inst)
    assert r["checks"]["all_passed"]
    assert r["checks"]["delta_hat_matches_stored_gap"]
    e1, e2, einf = EXPECTED[name]
    assert r["lb_l1"] == pytest.approx(e1, rel=1e-6)
    assert r["lb_l2"] == pytest.approx(e2, rel=1e-6)
    assert r["lb_inf"] == pytest.approx(einf, rel=1e-6)

    # Monte Carlo inside the certified l1 ball: Delta must be > 0 (or +inf).
    rng = np.random.default_rng(123)
    orc = bv.RecourseOracle(inst)
    xi_hat = inst.xi[int(r["scenario"].split("_")[1]) - 1]
    J = inst.active_coords
    R = r["lb_l1"]
    pts = [xi_hat + R * bv._unit(inst.m, int(k), s) for k in J for s in (1.0, -1.0)]
    for _ in range(60):
        v = np.zeros(inst.m)
        v[J] = rng.laplace(size=len(J))
        v *= R * rng.uniform(0.5, 1.0) / np.abs(v).sum()
        pts.append(xi_hat + v)
    for xi in pts:
        de = bv.evaluate_delta(orc, xi)
        assert de.status in ("finite", "plus_inf")
        if de.status == "finite":
            assert de.lower > 0.0
