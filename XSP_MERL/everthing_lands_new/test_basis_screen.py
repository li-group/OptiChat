"""Tests for basis_screen.py.

Exact reference on tiny LandS instances: the nearest-violation radius is
gamma_p = min over the vertices pi of Pi of U_p(pi), and the same-basis radius
is U_p^0 = min over the vertices optimal at xi_hat. Both are computed here by
enumerating every vertex of Pi.

Run:  python -m pytest -q test_basis_screen.py
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

import basis_screen as bs
from instance_generator import (
    DEFAULT_GENERATION_CONFIG,
    build_lands_matrices,
    generate_first_stage_data,
    generate_scenario_demands,
    generate_scenario_probabilities,
    generate_second_stage_costs,
)


def make_tiny(seed: int, n_plants: int = 2, n_modes: int = 2, n_scen: int = 4) -> dict:
    rng = np.random.default_rng(seed)
    cfg = dict(DEFAULT_GENERATION_CONFIG, size_class="small")
    c = generate_first_stage_data(n_plants, rng, cfg)
    cfg["_first_stage_costs"] = c
    d = generate_second_stage_costs(n_plants, n_modes, rng, cfg)
    p = generate_scenario_probabilities(n_scen, rng)
    dem = generate_scenario_demands(n_modes, n_scen, rng, cfg)
    m_cap = 1.05 * float(np.max(dem.sum(axis=0)))
    data = build_lands_matrices(c, dem, m_cap, 2.75 * m_cap * float(np.min(c)))
    data.update(c=c.tolist(), d=np.asarray(d).tolist(), p_s=p.tolist())
    return data


def dual_vertices(W: np.ndarray, d: np.ndarray) -> list:
    """All vertices of Pi = {pi <= 0, W^T pi <= d}."""
    m, ny = W.shape
    G = np.vstack([np.eye(m), W.T])           # G pi <= g
    g = np.concatenate([np.zeros(m), d])
    out = []
    for rows in itertools.combinations(range(G.shape[0]), m):
        M = G[list(rows)]
        if abs(np.linalg.det(M)) < 1e-10:
            continue
        pi = np.linalg.solve(M, g[list(rows)])
        if np.all(G @ pi <= g + 1e-9) and not any(np.allclose(pi, q, atol=1e-9) for q in out):
            out.append(pi)
    return out


def exact_radii(data: dict, p: str, cfg: bs.ScreenConfig):
    """(gamma, U0, report) by vertex enumeration, with x*, x_EV, xi_hat taken from the screen report."""
    rep = bs.screen_instance(data, cfg)
    if "norms" not in rep:
        return None, None, rep
    prob = bs.Problem.from_data(data)
    xs, xe = np.array(rep["first_stage"]["x_star"]), np.array(rep["first_stage"]["x_EV"])
    xi_hat = prob.xis[rep["scenario"]["index_1_based"] - 1]
    model = bs.NearestPoint(prob, xs, xe, xi_hat, cfg)
    h = prob.H @ xi_hat - prob.T @ xs
    Q = bs.Recourse(prob).solve_h(h).value
    HJ = prob.H[:, prob.J]
    gamma, U0 = math.inf, math.inf
    for pi in dual_vertices(prob.W, prob.d):
        g = HJ.T @ pi
        r = model.solve(float(pi @ h), g, g, p)
        rad = r.radius if r.status == "optimal" else math.inf
        gamma = min(gamma, rad)
        if abs(float(pi @ h) - Q) <= 1e-8 * max(1.0, abs(Q)):
            U0 = min(U0, rad)
    return gamma, U0, rep


def _num(v):
    return math.inf if v == "inf" else (math.nan if v == "nan" else float(v))


# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("p", ["1", "2", "inf"])
def test_screen_is_sound_and_bounds_are_valid(seed, p):
    cfg = bs.ScreenConfig(norms=(p,), require_unique_first_stage=False, diagnostics=False)
    gamma, U0, rep = exact_radii(make_tiny(seed), p, cfg)
    if gamma is None:
        pytest.skip("no scenario with a positive gap")
    r = rep["norms"][f"l{p}"]
    UB, LB = _num(r["UB"]), _num(r["LB_frozen"])
    # the l2 reference radii come from cutting planes (feasible points), so they sit slightly above the optimum
    rel = 1e-5 if p == "2" else 1e-6
    tol = rel * max(1.0, gamma if math.isfinite(gamma) else 1.0)
    assert UB >= gamma - tol                     # UB is a radius of a true violation point
    assert math.isnan(LB) or LB <= U0 + tol      # LB bounds the same-basis radius from below
    if r["certified"]:
        assert gamma < U0 * (1 - 0.5 * cfg.margin)   # certified => every nearest violation changes prices


def test_screen_certifies_when_the_gap_is_clear():
    """Over tiny instances, most runs whose exact gamma is well below U0 are certified."""
    hits = total = 0
    for seed in range(20):
        for p in ("1", "inf"):
            cfg = bs.ScreenConfig(norms=(p,), require_unique_first_stage=False, diagnostics=False)
            gamma, U0, rep = exact_radii(make_tiny(seed), p, cfg)
            if gamma is None or not math.isfinite(gamma) or not gamma < 0.9 * U0:
                continue
            total += 1
            hits += bool(rep["norms"][f"l{p}"]["certified"])
    assert total > 0
    assert hits / total >= 0.8


def test_returned_point_is_a_violation_and_no_sample_beats_gamma():
    data = make_tiny(3)
    cfg = bs.ScreenConfig(norms=("1",), require_unique_first_stage=False)
    gamma, U0, rep = exact_radii(data, "1", cfg)
    prob = bs.Problem.from_data(data)
    rec = bs.Recourse(prob)
    xs, xe = np.array(rep["first_stage"]["x_star"]), np.array(rep["first_stage"]["x_EV"])
    xi_hat = prob.xis[rep["scenario"]["index_1_based"] - 1]
    cdiff = float(prob.c @ (xe - xs))
    rng = np.random.default_rng(0)
    J = prob.J
    for _ in range(600):
        xi = xi_hat.copy()
        xi[J] += rng.uniform(-1.2, 1.2, J.size) * gamma
        a, b = rec.solve(xs, xi), rec.solve(xe, xi)
        if a.status == "optimal" and b.status == "optimal" and cdiff + b.value - a.value <= 0:
            assert np.abs(xi[J] - xi_hat[J]).sum() >= gamma - 1e-7


def test_l2_backends_agree():
    pytest.importorskip("highspy")
    data = make_tiny(5, n_plants=3, n_modes=3)
    r1 = bs.screen_instance(data, bs.ScreenConfig(norms=("2",), qp_backend="kelley", require_unique_first_stage=False))
    r2 = bs.screen_instance(data, bs.ScreenConfig(norms=("2",), qp_backend="highspy", require_unique_first_stage=False))
    a, b = r1["norms"]["l2"], r2["norms"]["l2"]
    assert _num(a["LB_frozen"]) == pytest.approx(_num(b["LB_frozen"]), rel=1e-5)
    assert _num(a["frozen_radius_at_xi_hat"]) == pytest.approx(_num(b["frozen_radius_at_xi_hat"]), rel=1e-5)


def test_report_is_json_safe_and_has_reasons():
    import json
    rep = bs.screen_instance(make_tiny(1), bs.ScreenConfig(require_unique_first_stage=True))
    json.dumps(rep)
    assert isinstance(rep["passed"], bool)
    assert rep["passed"] == (len(rep["reasons"]) == 0)


def test_bad_norm_rejected():
    with pytest.raises(ValueError):
        bs.ScreenConfig(norms=("3",)).normalized_norms()
