#!/usr/bin/env python3
"""
ball_vertex_lb.py
=================

Certified lower bounds on the local dominance radius, computed with LPs only
(SciPy / HiGHS, no MIP solver), by the ball-vertex certificate.

Model (general form, as in general_form/)
-----------------------------------------
    Q(x, xi)  = min { d^T y : W y <= H xi - T x,  y >= 0 }          (recourse LP)
    Pi        = { pi : W^T pi <= d,  pi <= 0 }                       (dual region)
    Delta(xi) = [c^T x_EV + Q(x_EV, xi)] - [c^T x_star + Q(x_star, xi)]

For a realized scenario xi_hat with Delta(xi_hat) > 0 the local dominance
radius is

    gamma_0 = min { ||xi - xi_hat|| : xi in D, Delta(xi) <= 0 },

with D the set of scenarios where both recourse LPs are feasible.  This is the
value the SOS1 models compute.

The ball-vertex certificate (l1 norm)
-------------------------------------
1. Freeze one EV price.  Solve the x_EV recourse LP at xi_hat and keep an
   optimal dual pi_a in Pi.  By weak duality, for every xi,
       Q(x_EV, xi) >= pi_a^T (H xi - T x_EV),   with equality at xi_hat.
2. Lower estimate of the cost gap.
       psi(xi) = c^T (x_EV - x_star) + pi_a^T (H xi - T x_EV) - Q(x_star, xi)
   satisfies psi <= Delta on D, psi(xi_hat) = Delta(xi_hat), and
   psi = -inf where the x_star recourse is infeasible.
3. psi is concave (affine minus convex), so its minimum over the l1 ball
   B_1(xi_hat, r) is attained at a vertex xi_hat +/- r e_k.
4. psi depends on xi only through H xi, so only the active coordinates
   J = { k : H[:, k] != 0 } need checking: 2|J| vertices.
5. Theorem.  If psi(xi_hat + s r e_k) > 0 for every k in J and s = +/-1, then
   psi > 0 on B_1(xi_hat, r); the x_star recourse is feasible on that ball;
   Delta > 0 on the ball intersected with D; and gamma_0 > r.  Hence the cut
   sum_i t_i >= r is valid for the SOS1 model.
6. Algorithm.  Along each ray r -> psi(xi_hat + s r e_k) the function is
   concave and positive at r = 0, so {r : psi > 0} is an interval.  Doubling
   then bisection finds its end r_{k,s}.  LB_1 = min_{k,s} r_{k,s}, shrunk
   slightly, after which all 2|J| vertices are re-evaluated.

l_inf and l_2 radii
-------------------
Delta depends on xi only through xi_J, and
    ||xi_J - xi_hat_J||_1 <= |J| ||xi - xi_hat||_inf      and
    ||xi_J - xi_hat_J||_1 <= sqrt(|J|) ||xi - xi_hat||_2,
so LB_inf >= LB_1 / |J| and LB_2 >= LB_1 / sqrt(|J|).
Box bound: if every active column of H has a constant sign, Q(x_star, .) is
monotone in each active coordinate, and on the box ||xi - xi_hat||_inf <= r
    psi(xi) >= phi(r) = psi(xi_hat) - r ||H^T pi_a||_1
                        - [Q(x_star, xi_hat + r sigma) - Q(x_star, xi_hat)],
with sigma_k = +1 if H[:, k] <= 0 and -1 if H[:, k] >= 0.  phi is concave in
r, so the same line search applies.  The box contains the l_2 ball of the
same radius, so the box bound is also an l_2 bound.  Reported:
    LB_inf = max(LB_1 / |J|, box),   LB_2 = max(LB_1 / sqrt(|J|), box).

Numerical safeguards
--------------------
* Every optimal LP solution is checked for primal feasibility, dual
  feasibility and strong duality (relative tolerances below).
* Duals are repaired to lie exactly in Pi (clip to <= 0, then scale so that
  W^T pi <= d when d >= 0).  pi_a is the repaired dual.
* In psi the x_star cost enters through a certified upper bound on the LP
  value, d^T y + ||pi||_inf * ||max(W y - b, 0)||_1, so psi is never
  overestimated.
* A vertex counts as positive only if psi exceeds a margin of
  CERT_RTOL * (cost scale).  The radius is shrunk by a relative factor
  (default 1e-6) and all 2|J| vertices are re-evaluated; if any fails, the
  radius is halved and re-checked.

Usage
-----
    python ball_vertex_lb.py --root path/to/general_form
    python ball_vertex_lb.py --root . --family small med
    python ball_vertex_lb.py --root . --instances lands_instance_med_2_1_5

Outputs (default <root>/ball_vertex_lb_results/):
    ball_vertex_lb_summary.csv   one row per instance
    ball_vertex_lb_summary.json  full results
    instances/<name>.json        one file per instance
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog

INF = math.inf

# Tolerances.  LP_* are used to accept an LP solution; CERT_RTOL sets the
# positive margin a certified vertex value must exceed.
LP_FEAS_TOL = 1e-6          # relative primal / dual feasibility tolerance
LP_GAP_RTOL = 1e-6          # relative strong-duality tolerance
DUAL_EXACT_TOL = 1e-12      # after repair, W^T pi <= d must hold to this
CERT_RTOL = 1e-7            # certificate margin, relative to the cost scale


class LowerBoundError(RuntimeError):
    """Raised when the data or an LP result is inconsistent."""


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _matrix(name: str, raw: Mapping[str, Any]) -> np.ndarray:
    for key in ("rows", "cols", "data"):
        if key not in raw:
            raise LowerBoundError(f"Matrix {name!r} is missing key {key!r}.")
    rows, cols = int(raw["rows"]), int(raw["cols"])
    data = np.asarray(raw["data"], dtype=float)
    if data.size != rows * cols:
        raise LowerBoundError(f"Matrix {name!r} declares shape ({rows}, {cols}) but has {data.size} entries.")
    return data.reshape((rows, cols))


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _first_existing(candidates: Sequence[Path], what: str) -> Path:
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find {what}. Looked in:\n" + "\n".join(f"  - {p}" for p in candidates))


def resolve_instance_dir(root: Path, name: str) -> Path:
    for cand in (root / name, root / "lands_generated_instances" / name):
        if (cand / "input_data" / f"{name}.json").exists() or (cand / f"{name}.json").exists():
            return cand
        if (cand / "input_data" / "instance_data.json").exists() or (cand / "instance_data.json").exists():
            return cand
    raise FileNotFoundError(f"Instance folder for {name!r} not found under {root}.")


@dataclass
class Instance:
    """One TSSP instance in general form, with its two first-stage decisions."""
    name: str
    c: np.ndarray
    d: np.ndarray
    T: np.ndarray
    W: np.ndarray
    H: np.ndarray
    xi: List[np.ndarray]
    x_star: np.ndarray
    x_EV: np.ndarray
    stored_cost_gaps: Dict[str, float] = field(default_factory=dict)
    instance_dir: Optional[Path] = None

    def __post_init__(self) -> None:
        self.c = np.asarray(self.c, dtype=float).ravel()
        self.d = np.asarray(self.d, dtype=float).ravel()
        self.T = np.atleast_2d(np.asarray(self.T, dtype=float))
        self.W = np.atleast_2d(np.asarray(self.W, dtype=float))
        self.H = np.atleast_2d(np.asarray(self.H, dtype=float))
        self.xi = [np.asarray(v, dtype=float).ravel() for v in self.xi]
        self.x_star = np.asarray(self.x_star, dtype=float).ravel()
        self.x_EV = np.asarray(self.x_EV, dtype=float).ravel()
        p, ny = self.W.shape
        errors = []
        if self.d.size != ny:
            errors.append(f"d has length {self.d.size}, W has {ny} columns")
        if self.T.shape != (p, self.c.size):
            errors.append(f"T has shape {self.T.shape}, expected ({p}, {self.c.size})")
        if self.H.shape[0] != p:
            errors.append(f"H has {self.H.shape[0]} rows, W has {p}")
        for i, v in enumerate(self.xi):
            if v.size != self.H.shape[1]:
                errors.append(f"xi_{i + 1} has length {v.size}, H has {self.H.shape[1]} columns")
        for nm_, v in (("x_star", self.x_star), ("x_EV", self.x_EV)):
            if v.size != self.c.size:
                errors.append(f"{nm_} has length {v.size}, c has {self.c.size}")
        for nm_, arr in (("c", self.c), ("d", self.d), ("T", self.T), ("W", self.W), ("H", self.H)):
            if not np.all(np.isfinite(arr)):
                errors.append(f"{nm_} contains non-finite entries")
        if errors:
            raise LowerBoundError(f"Instance {self.name}: " + "; ".join(errors))

    @property
    def m(self) -> int:
        return int(self.H.shape[1])

    @property
    def active_coords(self) -> np.ndarray:
        """Coordinates k with H[:, k] != 0; Delta depends on xi only through these."""
        return np.flatnonzero(np.any(self.H != 0.0, axis=0))

    @property
    def first_stage_cost_diff(self) -> float:
        """c^T x_EV - c^T x_star."""
        return float(self.c @ self.x_EV - self.c @ self.x_star)

    @classmethod
    def load(cls, root: Path, name: str) -> "Instance":
        """Load <root>/[lands_generated_instances/]<name>/{input_data,output_data}/..."""
        inst_dir = resolve_instance_dir(root, name)
        inp = _read_json(_first_existing(
            [inst_dir / "input_data" / f"{name}.json", inst_dir / "input_data" / "instance_data.json",
             inst_dir / f"{name}.json", inst_dir / "instance_data.json"], "instance data JSON"))

        def out(fn: str) -> Dict[str, Any]:
            return _read_json(_first_existing([inst_dir / "output_data" / fn, inst_dir / fn], fn))

        sto, ev = out("stochastic_results.json"), out("expectedvalue_results.json")
        try:
            gaps = out("cost_gap_diagnostics.json")
        except FileNotFoundError:
            gaps = {}

        form = str(inp.get("constraint_form", "T x + W y_s <= H xi_s")).replace(" ", "")
        if form not in ("Tx+Wy_s<=Hxi_s", "Tx+Wy<=Hxi"):
            raise LowerBoundError(f"{name}: unsupported constraint_form {inp.get('constraint_form')!r}")

        pat = re.compile(r"^xi_(\d+)$")
        items = sorted(((int(mm.group(1)), np.asarray(v, float)) for k, v in inp.items()
                        if (mm := pat.match(k))), key=lambda t: t[0])
        if not items or [i for i, _ in items] != list(range(1, len(items) + 1)):
            raise LowerBoundError(f"{name}: scenario keys must be xi_1, xi_2, ... consecutively")

        x_star = sto.get("x_star", sto.get("x_vector"))
        x_EV = ev.get("x_EV", ev.get("x_vector"))
        if x_star is None or x_EV is None:
            raise LowerBoundError(f"{name}: x_star / x_EV missing from the saved results")

        stored = {}
        for key, rec in (gaps.get("scenario_cost_gaps") or {}).items():
            if isinstance(rec, Mapping) and "cost_gap" in rec:
                stored[str(key)] = float(rec["cost_gap"])

        return cls(name=name, c=inp["c"], d=inp["d"], T=_matrix("T", inp["T"]),
                   W=_matrix("W", inp["W"]), H=_matrix("H", inp["H"]),
                   xi=[v for _, v in items], x_star=x_star, x_EV=x_EV,
                   stored_cost_gaps=stored, instance_dir=inst_dir)


# ---------------------------------------------------------------------------
# Recourse LP with verified, one-sided value bounds
# ---------------------------------------------------------------------------

@dataclass
class RecourseSolution:
    status: str                    # "optimal" | "infeasible" | "failed"
    value: float                   # LP objective (inf if infeasible, nan if failed)
    upper: float                   # certified upper bound on Q (inf unless optimal)
    lower: float                   # certified lower bound on Q (-inf unless optimal)
    y: Optional[np.ndarray] = None
    pi: Optional[np.ndarray] = None  # dual, repaired to lie in Pi
    diag: Dict[str, float] = field(default_factory=dict)


class RecourseOracle:
    """Solves Q(x, xi) with HiGHS and verifies every optimal solution."""

    def __init__(self, inst: Instance):
        self.inst = inst
        self.W, self.d, self.H, self.T = inst.W, inst.d, inst.H, inst.T
        self.d_nonneg = bool(np.all(inst.d >= 0.0))
        self.n_solves = 0
        self.n_failed = 0
        self.max_rel_gap = 0.0
        self.max_dual_scale_change = 0.0

    def rhs(self, x: np.ndarray, xi: np.ndarray) -> np.ndarray:
        return self.H @ xi - self.T @ x

    def repair_dual(self, pi_raw: np.ndarray) -> Tuple[np.ndarray, float]:
        """Return pi in Pi = {W^T pi <= d, pi <= 0} close to pi_raw, and the scale used."""
        pi = np.minimum(np.asarray(pi_raw, dtype=float), 0.0)
        s = self.W.T @ pi
        scale = 1.0
        viol = s - self.d
        dscale = 1.0 + float(np.max(np.abs(self.d))) if self.d.size else 1.0
        if np.any(viol > 0.0):
            bad = viol > 0.0
            if self.d_nonneg and np.all(self.d[bad] > 0.0):
                # pi <= 0 and d >= 0: scaling pi by lam in [0, 1] keeps every
                # satisfied column satisfied and fixes the violated ones.
                scale = float(np.min(self.d[bad] / s[bad]))
                pi = scale * pi
            elif float(np.max(viol)) > LP_FEAS_TOL * dscale:
                raise LowerBoundError(
                    f"Dual infeasibility {float(np.max(viol)):.3g} cannot be repaired (d has non-positive entries).")
        final_viol = float(np.max(self.W.T @ pi - self.d)) if self.d.size else 0.0
        if final_viol > max(DUAL_EXACT_TOL * dscale, 0.0) and self.d_nonneg:
            raise LowerBoundError(f"Dual repair failed: residual {final_viol:.3g}")
        if float(np.max(pi, initial=0.0)) > 0.0:
            raise LowerBoundError("Dual repair produced a positive component.")
        return pi, scale

    def solve(self, x: np.ndarray, xi: np.ndarray) -> RecourseSolution:
        b = self.rhs(x, xi)
        self.n_solves += 1
        res = linprog(self.d, A_ub=self.W, b_ub=b, bounds=(0, None), method="highs")
        if res.status == 2:
            return RecourseSolution("infeasible", INF, INF, INF)
        if res.status == 3:
            raise LowerBoundError("Recourse LP is unbounded (Pi is empty); Delta is undefined.")
        if res.status != 0 or res.x is None:
            self.n_failed += 1
            return RecourseSolution("failed", math.nan, INF, -INF, diag={"highs_status": float(res.status)})

        y = np.maximum(np.asarray(res.x, dtype=float), 0.0)
        pi_raw = np.asarray(res.ineqlin.marginals, dtype=float)
        pi, scale = self.repair_dual(pi_raw)
        self.max_dual_scale_change = max(self.max_dual_scale_change, abs(1.0 - scale))

        prim_viol = np.maximum(self.W @ y - b, 0.0)
        bscale = 1.0 + float(np.max(np.abs(b))) if b.size else 1.0
        if float(np.max(prim_viol, initial=0.0)) > LP_FEAS_TOL * bscale:
            raise LowerBoundError(f"Primal infeasibility {float(np.max(prim_viol)):.3g} in an 'optimal' LP.")
        dual_viol_raw = float(np.max(self.W.T @ np.minimum(pi_raw, 0.0) - self.d, initial=0.0))
        dscale = 1.0 + float(np.max(np.abs(self.d)))
        if dual_viol_raw > LP_FEAS_TOL * dscale or float(np.max(pi_raw, initial=0.0)) > LP_FEAS_TOL * dscale:
            raise LowerBoundError(f"HiGHS dual is infeasible by {dual_viol_raw:.3g}.")

        upper = float(self.d @ y) + float(np.max(np.abs(pi), initial=0.0)) * float(prim_viol.sum())
        lower = float(pi @ b)
        val = float(res.fun)
        scale_q = 1.0 + abs(val)
        if lower > upper + 1e-9 * scale_q:
            raise LowerBoundError(f"Weak duality violated: lower {lower!r} > upper {upper!r}.")
        rel_gap = (upper - lower) / scale_q
        self.max_rel_gap = max(self.max_rel_gap, rel_gap)
        if rel_gap > LP_GAP_RTOL:
            raise LowerBoundError(f"Strong-duality gap {rel_gap:.3g} too large (value {val}).")
        if not (lower - 1e-9 * scale_q <= val <= upper + 1e-9 * scale_q):
            raise LowerBoundError("LP objective lies outside its own primal/dual bracket.")
        return RecourseSolution("optimal", val, upper, lower, y=y, pi=pi,
                                diag={"rel_gap": rel_gap, "primal_viol": float(prim_viol.max(initial=0.0)),
                                      "dual_scale": scale})


@dataclass
class DeltaEval:
    status: str        # finite | plus_inf | minus_inf | undefined | failed
    value: float       # point estimate
    lower: float       # certified lower bound on Delta
    upper: float       # certified upper bound on Delta
    ev: RecourseSolution
    star: RecourseSolution


def evaluate_delta(oracle: RecourseOracle, xi: np.ndarray) -> DeltaEval:
    """Delta(xi) with certified bounds; status says which recourse LPs are feasible."""
    inst = oracle.inst
    ev = oracle.solve(inst.x_EV, xi)
    st = oracle.solve(inst.x_star, xi)
    cdiff = inst.first_stage_cost_diff
    if ev.status == "failed" or st.status == "failed":
        return DeltaEval("failed", math.nan, -INF, INF, ev, st)
    if ev.status == "optimal" and st.status == "optimal":
        return DeltaEval("finite", cdiff + ev.value - st.value,
                         cdiff + ev.lower - st.upper, cdiff + ev.upper - st.lower, ev, st)
    if ev.status == "infeasible" and st.status == "optimal":
        return DeltaEval("plus_inf", INF, INF, INF, ev, st)
    if ev.status == "optimal" and st.status == "infeasible":
        return DeltaEval("minus_inf", -INF, -INF, -INF, ev, st)
    return DeltaEval("undefined", math.nan, -INF, INF, ev, st)


def choose_scenario(inst: Instance, gap_tol: float = 1e-8) -> int:
    """1-based index of the first scenario with a positive cost gap.

    Uses the stored gaps (same rule as the SOS1 runs); if none are stored,
    evaluates Delta at each scenario.
    """
    if inst.stored_cost_gaps:
        for idx in range(1, len(inst.xi) + 1):
            g = inst.stored_cost_gaps.get(f"scenario_{idx}")
            if g is not None and g > gap_tol:
                return idx
        raise LowerBoundError(f"{inst.name}: no scenario with a positive stored cost gap.")
    orc = RecourseOracle(inst)
    for idx, xi in enumerate(inst.xi, start=1):
        de = evaluate_delta(orc, xi)
        if de.status == "finite" and de.value > gap_tol:
            return idx
    raise LowerBoundError(f"{inst.name}: no scenario with a positive cost gap.")


# ---------------------------------------------------------------------------
# Line search for a concave function with f(0) > margin
# ---------------------------------------------------------------------------

@dataclass
class RayResult:
    lo: float              # f(lo) > margin (certified side)
    hi: float              # f(hi) <= margin, or inf if capped
    f_lo: float
    f_hi: float
    cause_hi: str          # "crossing" | "x_star_infeasible" | "lp_failed" | "capped"
    n_evals: int


def search_concave_ray(f: Callable[[float], Tuple[float, str]], f0: float, margin: float,
                       r_init: float, r_max: float, rtol: float, atol: float,
                       max_iter: int = 200) -> RayResult:
    """End of the interval {r >= 0 : f(r) > margin} for concave f: doubling, then bisection."""
    if not (f0 > margin):
        raise LowerBoundError("search_concave_ray needs f(0) > margin.")
    lo, f_lo, n = 0.0, f0, 0
    hi = min(r_init, r_max)
    while True:
        v, cause = f(hi)
        n += 1
        if v > margin:
            lo, f_lo = hi, v
            if hi >= r_max:
                return RayResult(lo, INF, f_lo, INF, "capped", n)
            hi = min(2.0 * hi, r_max)
        else:
            f_hi, cause_hi = v, cause
            break
    it = 0
    while hi - lo > rtol * hi + atol and it < max_iter:
        mid = 0.5 * (lo + hi)
        v, cause = f(mid)
        n += 1
        it += 1
        if v > margin:
            lo, f_lo = mid, v
        else:
            hi, f_hi, cause_hi = mid, v, cause
    return RayResult(lo, hi, f_lo, f_hi, cause_hi, n)


# ---------------------------------------------------------------------------
# Ball-vertex bound (l1), box bound (l_inf), norm conversions
# ---------------------------------------------------------------------------

@dataclass
class BoundSettings:
    rtol: float = 1e-9               # relative bisection tolerance on r
    atol: float = 1e-12              # absolute bisection tolerance on r
    r_max: float = 1e4               # largest radius searched along a ray
    r_init: Optional[float] = None   # first trial step (default 1e-3 * max(1, |xi_hat_J|_inf))
    shrink: float = 1e-6             # relative shrink of the radius before re-certification
    max_halvings: int = 60           # re-certification attempts before giving up (bound 0)


def _unit(m: int, k: int, s: float) -> np.ndarray:
    e = np.zeros(m)
    e[k] = s
    return e


class BallVertexBound:
    """psi, the l1 ball-vertex certificate and the l_inf box bound for one (instance, xi_hat)."""

    def __init__(self, inst: Instance, xi_hat: np.ndarray, settings: Optional[BoundSettings] = None):
        self.inst = inst
        self.xi_hat = np.asarray(xi_hat, dtype=float)
        self.s = settings or BoundSettings()
        self.oracle = RecourseOracle(inst)
        self.J = inst.active_coords

        hat = evaluate_delta(self.oracle, self.xi_hat)
        if hat.status != "finite":
            raise LowerBoundError(f"Delta(xi_hat) is not finite (status {hat.status}).")
        if not hat.value > 0.0:
            raise LowerBoundError(f"Delta(xi_hat) = {hat.value} is not positive; the radius is 0.")
        self.delta_hat = hat
        self.pi_a = hat.ev.pi                    # step 1: repaired EV dual at xi_hat, lies in Pi
        self.g = inst.H.T @ self.pi_a            # H^T pi_a, supported on J
        # psi(xi) = const + pi_a^T H xi - Q_star_upper(xi)
        self.const = inst.first_stage_cost_diff - float(self.pi_a @ (inst.T @ inst.x_EV))
        self.scale = 1.0 + abs(hat.ev.value) + abs(hat.star.value) + abs(inst.first_stage_cost_diff)
        self.margin = CERT_RTOL * self.scale

        self.psi_hat = self.psi(self.xi_hat)[0]
        # pi_a is optimal at xi_hat, so psi(xi_hat) equals Delta(xi_hat) up to LP accuracy.
        if abs(self.psi_hat - hat.value) > 1e-6 * self.scale:
            raise LowerBoundError(f"psi(xi_hat)={self.psi_hat} differs from Delta(xi_hat)={hat.value}.")
        if not np.allclose(self.g[np.setdiff1d(np.arange(inst.m), self.J)], 0.0):
            raise LowerBoundError("H^T pi has nonzero entries outside the active coordinates.")
        if not self.psi_hat > self.margin:
            raise LowerBoundError("Delta(xi_hat) is below the certification margin.")

    def _r_init(self) -> float:
        if self.s.r_init is not None:
            return self.s.r_init
        return 1e-3 * max(1.0, float(np.max(np.abs(self.xi_hat[self.J]), initial=0.0)))

    # step 2: the lower estimate -------------------------------------------------
    def psi(self, xi: np.ndarray) -> Tuple[float, str]:
        """psi(xi) with the x_star cost taken at its certified upper bound; -inf if x_star is infeasible."""
        st = self.oracle.solve(self.inst.x_star, xi)
        if st.status == "infeasible":
            return -INF, "x_star_infeasible"
        if st.status != "optimal":
            return -INF, "lp_failed"
        return self.const + float(self.pi_a @ (self.inst.H @ xi)) - st.upper, "crossing"

    def vertex_values(self, r: float) -> List[float]:
        """psi at the 2|J| vertices xi_hat +/- r e_k, k in J."""
        m = self.inst.m
        return [self.psi(self.xi_hat + r * _unit(m, int(k), sgn))[0] for k in self.J for sgn in (+1.0, -1.0)]

    # steps 3-6: the l1 certificate ------------------------------------------------
    def l1_bound(self) -> Dict[str, Any]:
        m = self.inst.m
        rays = []
        for k in self.J:
            for sgn in (+1.0, -1.0):
                e = _unit(m, int(k), sgn)
                rr = search_concave_ray(lambda r, e=e: self.psi(self.xi_hat + r * e), self.psi_hat,
                                        self.margin, self._r_init(), self.s.r_max, self.s.rtol, self.s.atol)
                rays.append({"k": int(k), "sign": int(sgn), "ray": rr})
        if not rays:   # H == 0: Delta is constant and positive
            return {"lb_l1": INF, "rays": [], "certified": True, "note": "H has no active columns"}

        R = min(r["ray"].lo for r in rays)
        R_cert = R * (1.0 - self.s.shrink)
        cert_ok, worst, tries = False, None, 0
        while tries < self.s.max_halvings:
            worst = float(min(self.vertex_values(R_cert)))
            if worst > self.margin:
                cert_ok = True
                break
            R_cert *= 0.5
            tries += 1
        if not cert_ok:
            R_cert, worst = 0.0, None
        arg = min(rays, key=lambda r: r["ray"].lo)
        return {
            "lb_l1": R_cert,
            "certified": cert_ok,
            "certificate_min_vertex_psi": worst,
            "certificate_margin": self.margin,
            "certificate_halvings": tries,
            "binding_ray": {"k": arg["k"], "sign": arg["sign"], "cause": arg["ray"].cause_hi,
                            "hi": arg["ray"].hi},
            "rays": rays,
        }

    # l_inf box bound ----------------------------------------------------------------
    def box_bound(self) -> Dict[str, Any]:
        H, J, m = self.inst.H, self.J, self.inst.m
        if len(J) == 0:
            return {"available": False, "reason": "H has no active columns"}
        signs = np.zeros(m)
        for k in J:
            col = H[:, k]
            if np.all(col <= 0.0):
                signs[k] = +1.0     # Q nondecreasing in xi_k
            elif np.all(col >= 0.0):
                signs[k] = -1.0     # Q nonincreasing in xi_k
            else:
                return {"available": False, "reason": f"column {int(k)} of H has mixed signs"}
        gnorm1 = float(np.abs(self.g[J]).sum())
        base = self.const + float(self.pi_a @ (H @ self.xi_hat))   # = psi_hat + Q_star_upper(xi_hat)

        def phi(r: float) -> Tuple[float, str]:
            st = self.oracle.solve(self.inst.x_star, self.xi_hat + r * signs)
            if st.status == "infeasible":
                return -INF, "x_star_infeasible"
            if st.status != "optimal":
                return -INF, "lp_failed"
            return base - r * gnorm1 - st.upper, "crossing"

        phi0 = phi(0.0)[0]
        if abs(phi0 - self.psi_hat) > 1e-9 * self.scale:
            raise LowerBoundError("Box bound: phi(0) differs from psi(xi_hat).")
        rr = search_concave_ray(phi, phi0, self.margin, self._r_init(), self.s.r_max, self.s.rtol, self.s.atol)
        R_cert = rr.lo * (1.0 - self.s.shrink)
        ok = phi(R_cert)[0] > self.margin
        return {"available": True, "lb_inf_box": R_cert if ok else 0.0, "certified": ok,
                "corner_signs_on_J": [int(signs[k]) for k in J], "g_norm1": gnorm1,
                "cause": rr.cause_hi, "hi": rr.hi, "n_evals": rr.n_evals}


def ball_vertex_bounds(inst: Instance, xi_hat: np.ndarray,
                       settings: Optional[BoundSettings] = None) -> Dict[str, Any]:
    """Certified lower bounds on gamma_0 in the l1, l2 and l_inf norms."""
    bvb = BallVertexBound(inst, xi_hat, settings)
    l1 = bvb.l1_bound()
    box = bvb.box_bound()
    nJ = max(len(bvb.J), 1)
    lb1 = l1["lb_l1"]
    box_lb = box.get("lb_inf_box", 0.0) if box.get("available") else 0.0
    return {
        "delta_hat": bvb.delta_hat.value,
        "lb_l1": lb1,
        "lb_l2": max(lb1 / math.sqrt(nJ), box_lb),
        "lb_inf": max(lb1 / nJ, box_lb),
        "ball_vertex_l1": l1,
        "box_linf": box,
        "oracle": bvb.oracle,
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run_instance(inst: Instance, settings: Optional[BoundSettings] = None,
                 scenario: Optional[int] = None) -> Dict[str, Any]:
    t0 = time.time()
    idx = scenario if scenario is not None else choose_scenario(inst)
    xi_hat = inst.xi[idx - 1]
    out = ball_vertex_bounds(inst, xi_hat, settings)
    orc: RecourseOracle = out.pop("oracle")
    l1 = out["ball_vertex_l1"]

    stored_gap = inst.stored_cost_gaps.get(f"scenario_{idx}")
    checks = {
        "certified": bool(l1["certified"]),
        "delta_hat_matches_stored_gap": (None if stored_gap is None else
                                         abs(out["delta_hat"] - stored_gap) <= 1e-6 * (1.0 + abs(stored_gap))),
        "no_failed_lps": orc.n_failed == 0,
    }
    checks["all_passed"] = bool(checks["certified"] and checks["no_failed_lps"]
                                and checks["delta_hat_matches_stored_gap"] in (True, None))

    rays_out = [{"k": r["k"], "sign": r["sign"], "lo": r["ray"].lo, "hi": r["ray"].hi,
                 "cause": r["ray"].cause_hi, "n_evals": r["ray"].n_evals} for r in l1.get("rays", [])]
    return {
        "instance": inst.name,
        "scenario": f"scenario_{idx}",
        "m": inst.m,
        "num_active_coords": int(len(inst.active_coords)),
        "W_shape": list(inst.W.shape),
        "delta_hat": out["delta_hat"],
        "stored_cost_gap": stored_gap,
        "lb_l1": out["lb_l1"],
        "lb_l2": out["lb_l2"],
        "lb_inf": out["lb_inf"],
        "ball_vertex_l1": {k: v for k, v in l1.items() if k != "rays"},
        "box_linf": out["box_linf"],
        "rays": rays_out,
        "checks": checks,
        "lp_stats": {"n_solves": orc.n_solves, "n_failed": orc.n_failed,
                     "max_rel_duality_gap": orc.max_rel_gap,
                     "max_dual_repair_scale_change": orc.max_dual_scale_change},
        "runtime_sec": time.time() - t0,
    }


def _json_safe(v: Any) -> Any:
    if isinstance(v, Mapping):
        return {str(k): _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if isinstance(v, np.ndarray):
        return _json_safe(v.tolist())
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return _json_safe(v.item())
    if isinstance(v, float) and not math.isfinite(v):
        return None if math.isnan(v) else ("Infinity" if v > 0 else "-Infinity")
    if isinstance(v, RayResult):
        return _json_safe(v.__dict__)
    return v


CSV_COLUMNS = ["instance", "scenario", "m", "num_active_coords", "delta_hat", "stored_cost_gap",
               "lb_l1", "lb_l2", "lb_inf", "lb_inf_box", "box_available", "binding_ray", "binding_cause",
               "certified", "all_checks_passed", "lp_solves", "lp_failed", "max_rel_duality_gap", "runtime_sec"]


def write_outputs(results: List[Dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "instances").mkdir(exist_ok=True)
    for r in results:
        (out_dir / "instances" / f"{r['instance']}.json").write_text(
            json.dumps(_json_safe(r), indent=2), encoding="utf-8")
    (out_dir / "ball_vertex_lb_summary.json").write_text(json.dumps(_json_safe(results), indent=2),
                                                         encoding="utf-8")
    with (out_dir / "ball_vertex_lb_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for r in results:
            br = r["ball_vertex_l1"].get("binding_ray") or {}
            box = r["box_linf"]
            w.writerow({
                "instance": r["instance"], "scenario": r["scenario"], "m": r["m"],
                "num_active_coords": r["num_active_coords"], "delta_hat": r["delta_hat"],
                "stored_cost_gap": r["stored_cost_gap"],
                "lb_l1": r["lb_l1"], "lb_l2": r["lb_l2"], "lb_inf": r["lb_inf"],
                "lb_inf_box": box.get("lb_inf_box") if box.get("available") else None,
                "box_available": box.get("available"),
                "binding_ray": (f"{'+' if br.get('sign', 1) > 0 else '-'}e{br.get('k')}" if br else ""),
                "binding_cause": br.get("cause", ""),
                "certified": r["checks"]["certified"], "all_checks_passed": r["checks"]["all_passed"],
                "lp_solves": r["lp_stats"]["n_solves"], "lp_failed": r["lp_stats"]["n_failed"],
                "max_rel_duality_gap": r["lp_stats"]["max_rel_duality_gap"], "runtime_sec": r["runtime_sec"],
            })


def discover_instances(root: Path) -> List[str]:
    base = root / "lands_generated_instances"
    if not base.exists():
        base = root
    names = []
    for p in sorted(base.iterdir()):
        if not p.is_dir():
            continue
        try:
            resolve_instance_dir(root, p.name)
        except FileNotFoundError:
            continue
        names.append(p.name)
    return names


def _fmt(x: Optional[float], digits: int = 6) -> str:
    if x is None:
        return ""
    if isinstance(x, float) and not math.isfinite(x):
        return "inf" if x > 0 else "-inf"
    return f"{x:.{digits}g}"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="LP-only ball-vertex lower bounds on the local dominance radius.")
    ap.add_argument("--root", type=Path, default=Path.cwd(),
                    help="folder that contains lands_generated_instances/ (default: current folder)")
    ap.add_argument("--instances", nargs="*", help="instance names (default: all found under --root)")
    ap.add_argument("--family", nargs="*", help="keep only these families, e.g. small med")
    ap.add_argument("--scenario", type=int, default=None,
                    help="1-based scenario index (default: first scenario with a positive cost gap)")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: <root>/ball_vertex_lb_results)")
    ap.add_argument("--rtol", type=float, default=1e-9, help="relative bisection tolerance")
    ap.add_argument("--r-max", type=float, default=1e4, help="largest radius searched along a ray")
    ap.add_argument("--shrink", type=float, default=1e-6, help="relative shrink before re-certification")
    args = ap.parse_args(argv)

    root = args.root.resolve()
    names = args.instances or discover_instances(root)
    if args.family:
        names = [n for n in names if any(f"_{fam}_" in n for fam in args.family)]
    if not names:
        print(f"No instances found under {root}.", file=sys.stderr)
        return 2
    settings = BoundSettings(rtol=args.rtol, r_max=args.r_max, shrink=args.shrink)
    out_dir = (args.out or (root / "ball_vertex_lb_results")).resolve()

    results = []
    for n in names:
        inst = Instance.load(root, n)
        r = run_instance(inst, settings, scenario=args.scenario)
        results.append(r)
        print(f"{n:30s} Delta={r['delta_hat']:9.4g}  LB1={_fmt(r['lb_l1']):>10s}  LB2={_fmt(r['lb_l2']):>10s}"
              f"  LBinf={_fmt(r['lb_inf']):>10s}  checks={'ok' if r['checks']['all_passed'] else 'FAILED'}"
              f"  ({r['lp_stats']['n_solves']} LPs, {r['runtime_sec']:.1f} s)", flush=True)
    write_outputs(results, out_dir)
    print(f"\nWrote {out_dir}")
    return 0 if all(r["checks"]["all_passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
