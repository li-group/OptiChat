"""Screen a TSSP instance for the "same basis" weakness of the nearest-violation problem.

Model convention (same as ``general_model.py``)::

    min  c^T x + sum_s p_s Q(x, xi_s)   s.t.  A x >= b, x >= 0
    Q(x, xi) = min { d^T y : W y <= H xi - T x, y >= 0 }
    Pi = { pi <= 0 : W^T pi <= d }          (dual region of every recourse LP)

Given the SP solution x*, the EV solution x_EV and the selected scenario xi_hat
(the first scenario with Delta > gap_tol, as in the SOS1 experiments), the
nearest-violation problem in the norm p is::

    gamma_p = min ||xi - xi_hat||_p  s.t.  Delta(xi) <= 0,  both recourse LPs feasible,
    Delta(xi) = [c^T x_EV + Q(x_EV, xi)] - [c^T x* + Q(x*, xi)].

Frozen prices
-------------
For any pi in Pi, weak duality gives Q(x*, xi) >= pi^T (H xi - T x*), hence::

    phi_pi(xi) = c^T (x_EV - x*) + Q(x_EV, xi) - pi^T (H xi - T x*)  >=  Delta(xi),

and U_p(pi) = min { ||xi - xi_hat||_p : phi_pi(xi) <= 0, xi feasible } is an LP
(a convex QP for p = 2). Its solution is a true violation point, so
gamma_p <= U_p(pi) for every pi, with equality when pi is an optimal dual of
x*'s recourse at a nearest violation point.

Let F be the face of optimal duals of x*'s recourse at xi_hat and
U_p^0 = min_{pi in F} U_p(pi). The instance has the "same basis" weakness for
the norm p when gamma_p = U_p^0: a nearest violation is reached without x*'s
recourse prices changing, i.e. Q(x*, .) is affine on a segment from xi_hat to
a nearest violation point. The SOS1 model is then solved by the LP with the
prices of xi_hat (this is what the earlier post-hoc "affine along the segment"
check measured on the Gurobi solutions).

Certificate
-----------
The screen certifies that every nearest violation needs a price change by
showing UB <= (1 - margin) * LB, where

* UB >= gamma_p is the distance of a violation point found by a price walk
  (alternate: solve U_p(pi) -> point xi_k -> optimal dual of x* at xi_k -> ...),
  verified with independent recourse LPs;
* LB <= U_p^0 is the value of an LP relaxation of min_{pi in F} U_p(pi), which
  bounds each price coordinate g = H_J^T pi over F by an interval [gL, gU].
  When F is a single point, LB = U_p^0 exactly.

Then gamma_p <= UB < LB <= U_p^0, so no optimal dual at xi_hat is optimal at
any nearest violation point. The screen never certifies an instance with the
weakness; it may fail to certify an instance without it (the walk is a local
method), which only costs a redraw in the generator.

Dependencies: numpy, scipy (HiGHS through ``scipy.optimize.linprog``).
``highspy``, if installed, solves the l2 problems as QPs; otherwise an LP
cutting-plane method (Kelley) is used, whose lower bounds stay valid at every
iteration.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

SCREEN_VERSION = "1.0"
NORMS = ("1", "2", "inf")
_HIGHS_OPTS = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ScreenConfig:
    """Settings of the screen. Defaults are the ones used by the generator."""

    norms: Tuple[str, ...] = NORMS          # norms that must all be certified
    margin: float = 0.01                    # certify when UB <= (1 - margin) * LB
    gap_tol: float = 1e-8                   # selection rule of the experiments: first Delta > gap_tol
    selection_band_rel: float = 1e-6        # |Delta_s - gap_tol| must exceed this * scale up to xi_hat
    require_unique_first_stage: bool = True # x* and x_EV must be unique (solver independent)
    unique_tol_rel: float = 1e-6            # spread (relative to max|x|) accepted outright
    unique_eps_rel: float = 1e-9            # objective slack of the fine eps-face (coarse: 10x)
    unique_ratio: float = 0.3               # unique when fine spread <= ratio * coarse spread (linear: ~0.1)
    time_budget_s: float = 600.0            # stop searching after this; an uncertified norm rejects the attempt
    face_eps_rel: float = 1e-9              # objective slack defining the dual face F (raised x10 if infeasible)
    max_walk_iter: int = 50
    max_starts: int = 8                     # price-walk starts (the xi_hat dual always included)
    max_face_coords: int = 12               # face coordinates whose vertices may seed walks
    max_rays: int = 12                      # fallback: coordinate / two-mode rays searched for violation points
    max_scenario_rays: int = 10             # fallback: rays toward the other scenarios
    probes_per_ray: int = 2                 # x* duals kept from the far end of each ray
    ray_grid: int = 30                      # doubling steps per ray
    max_box_wide: int = 8                   # degenerate price coordinates up to which LB uses box corners
    violation_tol_rel: float = 1e-9         # Delta at a UB point must be <= this * scale
    qp_backend: str = "kelley"              # kelley (scipy only) | highspy (QP solver, slower here)
    kelley_tol: float = 1e-7
    kelley_max_iter: int = 400
    kelley_pool: int = 300                  # most recent cuts kept in each l2 LP
    l2_walk_tol: float = 1e-3               # relative gap of the l2 solves inside the price walk
    stop_at_first_failure: bool = True      # stop as soon as one check fails (generator); False = full report
    diagnostics: bool = True                # count kinks of Q along the segment to the UB point
    kink_samples: int = 21
    seed: int = 20251205                    # random direction of the uniqueness test

    def normalized_norms(self) -> Tuple[str, ...]:
        out = []
        for n in self.norms:
            s = str(n).lower().replace("l", "")
            s = {"infinity": "inf", "max": "inf"}.get(s, s)
            if s not in NORMS:
                raise ValueError(f"Unknown norm {n!r}; use 1, 2 or inf.")
            out.append(s)
        return tuple(out)


class ScreenError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Instance data
# ---------------------------------------------------------------------------

def _matrix(obj: Mapping[str, Any]) -> np.ndarray:
    return np.asarray(obj["data"], dtype=float).reshape(int(obj["rows"]), int(obj["cols"]))


@dataclass
class Problem:
    A: np.ndarray
    b: np.ndarray
    c: np.ndarray
    d: np.ndarray
    T: np.ndarray
    W: np.ndarray
    H: np.ndarray
    xis: np.ndarray          # (S, len(xi))
    p: np.ndarray
    scenario_ids: List[str]

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> "Problem":
        ids = sorted([k for k in data if isinstance(k, str) and k.startswith("xi_")],
                     key=lambda k: int(k.split("_", 1)[1]))
        if not ids:
            raise ScreenError("Instance has no scenarios xi_1, xi_2, ...")
        return cls(
            A=_matrix(data["A"]), b=np.asarray(data["b"], float), c=np.asarray(data["c"], float),
            d=np.asarray(data["d"], float), T=_matrix(data["T"]), W=_matrix(data["W"]),
            H=_matrix(data["H"]), xis=np.asarray([data[k] for k in ids], float),
            p=np.asarray(data["p_s"], float), scenario_ids=ids,
        )

    @property
    def m(self) -> int:
        return self.W.shape[0]

    @property
    def n_y(self) -> int:
        return self.W.shape[1]

    @property
    def J(self) -> np.ndarray:
        """Coordinates of xi that enter the model (nonzero columns of H)."""
        return np.flatnonzero(np.any(self.H != 0.0, axis=0))


# ---------------------------------------------------------------------------
# LP helpers
# ---------------------------------------------------------------------------

def _lp(c, A_ub=None, b_ub=None, bounds=(0, None)):
    """HiGHS with tight tolerances; on an inconclusive status retry with defaults, without presolve, then by interior point."""
    res = None
    for method, opts in (("highs", _HIGHS_OPTS), ("highs", {}), ("highs", {"presolve": False}), ("highs-ipm", {})):
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method=method, options=opts)
        if res.status in (0, 2, 3):
            return res
    return res


@dataclass
class RecourseResult:
    status: str                       # optimal | infeasible | error
    value: float = math.inf
    y: Optional[np.ndarray] = None
    pi: Optional[np.ndarray] = None   # pi <= 0, W^T pi <= d


class Recourse:
    """Q(x, xi) = min { d^T y : W y <= h, y >= 0 } with h = H xi - T x, and its dual."""

    def __init__(self, prob: Problem):
        self.prob = prob
        self.W = sp.csr_matrix(prob.W)
        self.n_solves = 0

    def solve_h(self, h: np.ndarray) -> RecourseResult:
        self.n_solves += 1
        res = _lp(self.prob.d, self.W, np.asarray(h, float))
        if res.status == 0:
            return RecourseResult("optimal", float(res.fun), res.x, np.asarray(res.ineqlin.marginals, float))
        if res.status == 2:
            return RecourseResult("infeasible")
        return RecourseResult("error")

    def solve(self, x: np.ndarray, xi: np.ndarray) -> RecourseResult:
        return self.solve_h(self.prob.H @ xi - self.prob.T @ x)


def _solve_de(prob: Problem, xis: np.ndarray, probs: np.ndarray,
              obj_cap: Optional[float] = None, aux_obj: Optional[np.ndarray] = None):
    """Deterministic equivalent (sparse). Returns (status, z, x)."""
    n, ny, S = prob.c.size, prob.n_y, len(xis)
    cost = np.concatenate([prob.c] + [float(ps) * prob.d for ps in probs])
    Wsp, Tsp = sp.csr_matrix(prob.W), sp.csr_matrix(prob.T)
    first = sp.hstack([sp.csr_matrix(-prob.A), sp.csr_matrix((prob.A.shape[0], S * ny))])
    second = sp.hstack([sp.vstack([Tsp] * S), sp.block_diag([Wsp] * S)])
    A_ub = sp.vstack([first, second]).tocsr()
    b_ub = np.concatenate([-prob.b] + [prob.H @ xi for xi in xis])
    obj = cost
    if obj_cap is not None:
        A_ub = sp.vstack([A_ub, sp.csr_matrix(cost.reshape(1, -1))]).tocsr()
        b_ub = np.append(b_ub, obj_cap)
        obj = np.concatenate([aux_obj, np.zeros(S * ny)])
    res = _lp(obj, A_ub, b_ub)
    if res.status != 0:
        return res.status, math.nan, None
    return 0, float(cost @ res.x), np.asarray(res.x[:n], float)


def _first_stage(prob: Problem, xis: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    status, z, x = _solve_de(prob, xis, probs)
    if status != 0:
        raise ScreenError(f"deterministic equivalent not solved (HiGHS status {status}).")
    return {"z": z, "x": x, "unique": None, "spread": None}


def _uniqueness(prob: Problem, xis: np.ndarray, probs: np.ndarray, out: Dict[str, Any], cfg: ScreenConfig,
                rng: np.random.Generator) -> None:
    """Spread of the first stage over the eps-optimal face {feasible, cost <= z + eps |z|} along a random
    direction, at eps = unique_eps_rel and 10x that. For a unique optimum the eps-face shrinks linearly to
    the vertex, so the spread drops ~10x with eps; a face of alternative optima keeps its diameter.
    unique  <=>  fine spread <= unique_tol_rel  or  fine <= unique_ratio * coarse."""
    z, x = out["z"], out["x"]
    r = rng.standard_normal(x.size)
    xscale = max(1.0, float(np.max(np.abs(x))))

    def spread(eps_rel: float) -> Optional[float]:
        cap = z + eps_rel * max(1.0, abs(z))
        s1, _, xa = _solve_de(prob, xis, probs, obj_cap=cap, aux_obj=r)
        s2, _, xb = _solve_de(prob, xis, probs, obj_cap=cap, aux_obj=-r)
        if s1 != 0 or s2 != 0:
            return None
        return float(np.max(np.abs(xa - xb))) / xscale

    fine = spread(cfg.unique_eps_rel)
    if fine is None:
        out.update(unique=False, spread=math.inf)
        return
    out.update(spread=fine, eps=cfg.unique_eps_rel)
    if fine <= cfg.unique_tol_rel:
        out["unique"] = True
        return
    coarse = spread(10.0 * cfg.unique_eps_rel)
    out.update(unique=bool(coarse is not None and fine <= cfg.unique_ratio * coarse), spread_coarse=coarse)


# ---------------------------------------------------------------------------
# Nearest-point model:  min ||delta||_p  s.t.  phi(xi_hat + delta) <= 0, both recourse feasible
# ---------------------------------------------------------------------------

@dataclass
class PointResult:
    status: str                       # optimal | infeasible | error
    bound: float = math.inf           # optimal value (a valid lower bound for the relaxation)
    radius: float = math.inf          # ||delta||_p of the returned point
    delta: Optional[np.ndarray] = None
    upper: float = math.inf           # upper estimate of the optimal value (l2 cutting planes)


def _norm(v: np.ndarray, p: str) -> float:
    return float(np.sum(np.abs(v))) if p == "1" else float(np.max(np.abs(v))) if p == "inf" else float(np.linalg.norm(v))


def _have_highspy() -> bool:
    try:
        import highspy  # noqa: F401
        return True
    except Exception:
        return False


class NearestPoint:
    """LP/QP over z = [delta+, delta-, y_EV, y_star] for prices on the active coordinates.

    The price row is  cdiff + d^T y_EV - c0 - (gU . delta+ - gL . delta-) <= 0.
    With gL = gU = H_J^T pi and c0 = pi^T (H xi_hat - T x*) it is phi_pi <= 0 (exact).
    With [gL, gU] bounding H_J^T pi over a set of duals with equal value c0 it is a
    relaxation of "exists pi in that set with phi_pi <= 0".
    """

    def __init__(self, prob: Problem, x_star: np.ndarray, x_ev: np.ndarray, xi_hat: np.ndarray,
                 cfg: ScreenConfig):
        self.prob, self.cfg = prob, cfg
        self.J = prob.J
        k, ny, m = self.J.size, prob.n_y, prob.m
        self.k, self.ny = k, ny
        HJ = sp.csr_matrix(prob.H[:, self.J])
        Wsp = sp.csr_matrix(prob.W)
        Z = sp.csr_matrix((m, ny))
        self.base = sp.vstack([sp.hstack([-HJ, HJ, Wsp, Z]), sp.hstack([-HJ, HJ, Z, Wsp])]).tocsr()
        self.base_rhs = np.concatenate([prob.H @ xi_hat - prob.T @ x_ev, prob.H @ xi_hat - prob.T @ x_star])
        self.cdiff = float(prob.c @ (x_ev - x_star))
        self.nv = 2 * k + 2 * ny
        backend = cfg.qp_backend
        if backend == "auto":
            backend = "kelley"
        if backend == "highspy" and not _have_highspy():
            backend = "kelley"
        self.qp_backend = backend
        self.n_solves = 0

    def _price_row(self, gL: np.ndarray, gU: np.ndarray) -> np.ndarray:
        return np.concatenate([-gU, gL, self.prob.d, np.zeros(self.ny)])

    def solve(self, c0: float, gL: np.ndarray, gU: np.ndarray, p: str,
              tol: Optional[float] = None, target: Optional[float] = None) -> PointResult:
        """Exact for l1 and linf. For l2 (cutting planes) ``bound`` is always a valid lower bound;
        ``tol`` is the relative gap at which to stop, ``target`` stops once bound >= target or
        the upper estimate falls below it."""
        self.n_solves += 1
        row = self._price_row(gL, gU)
        rhs0 = c0 - self.cdiff
        A = sp.vstack([sp.csr_matrix(row.reshape(1, -1)), self.base]).tocsr()
        b = np.concatenate([[rhs0], self.base_rhs])
        k = self.k
        if p == "1":
            cost = np.concatenate([np.ones(2 * k), np.zeros(2 * self.ny)])
            res = _lp(cost, A, b)
            return self._finish(res, p, lambda r: float(r.fun))
        if p == "inf":
            A2 = sp.vstack([sp.hstack([A, sp.csr_matrix((A.shape[0], 1))]),
                            sp.hstack([sp.eye(k), sp.eye(k), sp.csr_matrix((k, 2 * self.ny)),
                                       sp.csr_matrix(-np.ones((k, 1)))])]).tocsr()
            b2 = np.concatenate([b, np.zeros(k)])
            cost = np.zeros(self.nv + 1)
            cost[-1] = 1.0
            res = _lp(cost, A2, b2)
            return self._finish(res, p, lambda r: float(r.fun))
        if self.qp_backend == "highspy":
            return self._l2_highspy(A, b)
        return self._l2_kelley(A, b, self.cfg.kelley_tol if tol is None else tol, target)

    def _finish(self, res, p: str, bound_fn) -> PointResult:
        if res.status == 2:
            return PointResult("infeasible")
        if res.status != 0:
            return PointResult("error")
        k = self.k
        delta = res.x[:k] - res.x[k:2 * k]
        val = bound_fn(res)
        return PointResult("optimal", val, _norm(delta, p), delta, val)

    # -- l2 ---------------------------------------------------------------
    def _l2_kelley(self, A, b, tol: float, target: Optional[float] = None) -> PointResult:
        """min ||w||_2 with w = delta+ + delta- >= 0, by cutting planes s >= u^T w (u >= 0, ||u|| = 1).

        Each LP value is a valid lower bound. Cuts do not depend on the constraints, so they are
        kept in a pool shared by all solves of this model.
        """
        k = self.k
        if not hasattr(self, "_cuts"):
            self._cuts = [np.ones(k) / math.sqrt(k)] + [e for e in np.eye(k)]
        best, lb = None, 0.0
        for _ in range(self.cfg.kelley_max_iter):
            U = np.asarray(self._cuts[:k + 1] + self._cuts[k + 1:][-self.cfg.kelley_pool:])
            cut_rows = sp.hstack([sp.csr_matrix(U), sp.csr_matrix(U), sp.csr_matrix((len(U), 2 * self.ny)),
                                  sp.csr_matrix(-np.ones((len(U), 1)))])
            A2 = sp.vstack([sp.hstack([A, sp.csr_matrix((A.shape[0], 1))]), cut_rows]).tocsr()
            b2 = np.concatenate([b, np.zeros(len(U))])
            cost = np.zeros(self.nv + 1)
            cost[-1] = 1.0
            res = _lp(cost, A2, b2)
            if res.status == 2:
                return PointResult("infeasible")
            if res.status != 0:
                return PointResult("error") if best is None else best
            s_val = float(res.x[-1])
            lb = max(lb, s_val)
            w = res.x[:k] + res.x[k:2 * k]
            nw = float(np.linalg.norm(w))
            delta = res.x[:k] - res.x[k:2 * k]
            rad = float(np.linalg.norm(delta))
            if best is None or rad < best.radius:
                best = PointResult("optimal", lb, rad, delta, nw)
            best.bound, best.upper = lb, min(best.upper, nw)
            if nw == 0.0 or nw - s_val <= tol * nw:
                break
            if target is not None and (lb >= target or best.upper < target):
                break
            self._cuts.append(w / nw)
        return best

    def _l2_highspy(self, A, b) -> PointResult:
        import highspy
        k, nv = self.k, self.nv
        A = sp.csc_matrix(A)
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("primal_feasibility_tolerance", 1e-9)
        h.setOptionValue("dual_feasibility_tolerance", 1e-9)
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = nv, A.shape[0]
        lp.col_cost_ = np.zeros(nv)
        lp.col_lower_ = np.zeros(nv)
        lp.col_upper_ = np.full(nv, highspy.kHighsInf)
        lp.row_lower_ = np.full(A.shape[0], -highspy.kHighsInf)
        lp.row_upper_ = np.asarray(b, float)
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.num_col_, lp.a_matrix_.num_row_ = nv, A.shape[0]
        lp.a_matrix_.start_ = A.indptr.astype(np.int32)
        lp.a_matrix_.index_ = A.indices.astype(np.int32)
        lp.a_matrix_.value_ = A.data.astype(float)
        # 0.5 * ||delta+ + delta-||^2 : lower triangle of [[I, I], [I, I]] on the first 2k columns
        start, index, value = [0], [], []
        for j in range(nv):
            if j < k:
                index += [j, k + j]
                value += [1.0, 1.0]
            elif j < 2 * k:
                index += [j]
                value += [1.0]
            start.append(len(index))
        hess = highspy.HighsHessian()
        hess.dim_ = nv
        hess.format_ = highspy.HessianFormat.kTriangular
        hess.start_ = np.asarray(start, np.int32)
        hess.index_ = np.asarray(index, np.int32)
        hess.value_ = np.asarray(value, float)
        model = highspy.HighsModel()
        model.lp_ = lp
        model.hessian_ = hess
        h.passModel(model)
        h.run()
        st = h.getModelStatus()
        if st == highspy.HighsModelStatus.kInfeasible:
            return PointResult("infeasible")
        if st != highspy.HighsModelStatus.kOptimal:
            return self._l2_kelley(sp.csr_matrix(A), b, self.cfg.kelley_tol)
        x = np.asarray(h.getSolution().col_value, float)
        w = x[:k] + x[k:2 * k]
        delta = x[:k] - x[k:2 * k]
        nw = float(np.linalg.norm(w))
        return PointResult("optimal", nw, float(np.linalg.norm(delta)), delta, nw)


# ---------------------------------------------------------------------------
# Dual face of x*'s recourse at xi_hat
# ---------------------------------------------------------------------------

def _dual_face(prob: Problem, h: np.ndarray, Q: float, J: np.ndarray, cfg: ScreenConfig):
    """Bounds [gL, gU] of g = H_J^T pi over F_eps = {pi in Pi : pi^T h >= Q - eps}, and its vertices."""
    m = prob.m
    A_ub = sp.vstack([sp.csr_matrix(prob.W.T), sp.csr_matrix(-h.reshape(1, -1))]).tocsr()
    HJ = prob.H[:, J]
    eps = cfg.face_eps_rel * max(1.0, abs(Q))
    for _ in range(4):
        b_ub = np.append(prob.d, -(Q - eps))
        gL, gU, verts, ok = np.empty(J.size), np.empty(J.size), [], True
        for j in range(J.size):
            col = HJ[:, j]
            r1 = _lp(col, A_ub, b_ub, bounds=(None, 0))
            r2 = _lp(-col, A_ub, b_ub, bounds=(None, 0))
            if r1.status != 0 or r2.status != 0:
                ok = False
                break
            gL[j], gU[j] = float(r1.fun), float(-r2.fun)
            verts += [np.asarray(r1.x, float), np.asarray(r2.x, float)]
        if ok:
            return gL, np.maximum(gU, gL), verts, eps
        eps *= 10.0
    raise ScreenError("dual face LPs failed.")


# ---------------------------------------------------------------------------
# The screen
# ---------------------------------------------------------------------------

def _kinks(q: np.ndarray, lam: np.ndarray) -> Tuple[int, bool]:
    if not np.all(np.isfinite(q)):
        return -1, False
    sl = np.diff(q) / np.diff(lam)
    sc = 1.0 + float(np.max(np.abs(sl)))
    kinks = int(np.sum(np.abs(np.diff(sl)) > 1e-6 * sc))
    chord = q[0] + lam * (q[-1] - q[0])
    affine = float(np.max(np.abs(q - chord))) / (1.0 + float(np.max(np.abs(q)))) < 1e-8
    return kinks, affine


def screen_instance(data: Mapping[str, Any], config: Optional[ScreenConfig] = None,
                    x_star: Optional[Sequence[float]] = None, x_ev: Optional[Sequence[float]] = None,
                    scenario_index: Optional[int] = None) -> Dict[str, Any]:
    """Screen one instance. Returns a JSON-safe report; report["passed"] is the verdict.

    x_star, x_ev, scenario_index (1-based) may be given to screen against an
    existing solution; otherwise they are computed here with HiGHS.
    """
    cfg = config or ScreenConfig()
    norms = cfg.normalized_norms()
    t0 = time.perf_counter()
    prob = Problem.from_data(data)
    rng = np.random.default_rng(cfg.seed)
    rec = Recourse(prob)
    report: Dict[str, Any] = {"screen_version": SCREEN_VERSION, "config": _json_safe(asdict(cfg)),
                              "passed": False, "reasons": []}
    reasons = report["reasons"]

    # first stage --------------------------------------------------------
    if x_star is None:
        sp_out = _first_stage(prob, prob.xis, prob.p)
        x_s = sp_out["x"]
    else:
        x_s, sp_out = np.asarray(x_star, float), {"z": None, "unique": None, "spread": None}
    xi_bar = prob.p @ prob.xis
    if x_ev is None:
        ev_out = _first_stage(prob, xi_bar.reshape(1, -1), np.ones(1))
        x_e = ev_out["x"]
    else:
        x_e, ev_out = np.asarray(x_ev, float), {"z": None, "unique": None, "spread": None}
    def first_stage_report() -> None:
        report["first_stage"] = {
            "x_star": x_s.tolist(), "x_EV": x_e.tolist(), "z_SP": sp_out["z"], "EV": ev_out["z"],
            "x_star_unique": sp_out["unique"], "x_star_spread": sp_out["spread"],
            "x_star_spread_coarse": sp_out.get("spread_coarse"),
            "x_EV_unique": ev_out["unique"], "x_EV_spread": ev_out["spread"],
            "x_EV_spread_coarse": ev_out.get("spread_coarse"),
        }

    first_stage_report()

    # cost gaps and the selected scenario -----------------------------------
    cdiff = float(prob.c @ (x_e - x_s))
    gaps, q_star = [], []
    for xi in prob.xis:
        rs, re = rec.solve(x_s, xi), rec.solve(x_e, xi)
        if rs.status != "optimal" or re.status != "optimal":
            raise ScreenError("a scenario recourse LP failed for x* or x_EV.")
        gaps.append(cdiff + re.value - rs.value)
        q_star.append(rs.value)
    gaps = np.asarray(gaps)
    scale = 1.0 + abs(float(prob.c @ x_s)) + float(np.max(np.abs(q_star)))
    band = cfg.selection_band_rel * scale
    if scenario_index is None:
        pos = np.flatnonzero(gaps > cfg.gap_tol)
        if pos.size == 0:
            reasons.append("no_scenario_with_positive_gap")
            report["scenario"] = {"gaps": gaps.tolist()}
            report["seconds"] = time.perf_counter() - t0
            return _json_safe(report)
        s_hat = int(pos[0])
    else:
        s_hat = int(scenario_index) - 1
    robust = bool(gaps[s_hat] > cfg.gap_tol + band and np.all(np.abs(gaps[:s_hat] - cfg.gap_tol) > band))
    if not robust:
        reasons.append("scenario_selection_not_robust")
    xi_hat = prob.xis[s_hat]
    report["scenario"] = {"index_1_based": s_hat + 1, "gap": float(gaps[s_hat]), "gaps": gaps.tolist(),
                          "selection_robust": robust}
    if reasons and cfg.stop_at_first_failure:
        report["seconds"] = time.perf_counter() - t0
        return _json_safe(report)

    # x*'s prices at xi_hat and the dual face F ------------------------------
    h_hat = prob.H @ xi_hat - prob.T @ x_s
    r_hat = rec.solve_h(h_hat)
    if r_hat.status != "optimal":
        raise ScreenError("x* recourse at xi_hat failed.")
    Q_hat = r_hat.value
    J = prob.J
    HJ = prob.H[:, J]
    gL, gU, verts, face_eps = _dual_face(prob, h_hat, Q_hat, J, cfg)
    width = gU - gL
    wide = width > 1e-6 * (1.0 + np.abs(gU))      # wider than solver noise: a degenerate coordinate
    g_hat = HJ.T @ r_hat.pi
    gL_raw, gU_raw = gL.copy(), gU.copy()
    gL = np.where(wide, np.minimum(gL, g_hat), g_hat)   # noise-level intervals collapse to xi_hat's price
    gU = np.where(wide, np.maximum(gU, g_hat), g_hat)
    report["dual_face"] = {"singleton": bool(not np.any(wide)), "max_width": float(np.max(width, initial=0.0)),
                           "n_wide_coords": int(np.sum(wide)), "eps": face_eps}

    model = NearestPoint(prob, x_s, x_e, xi_hat, cfg)
    tol_v = cfg.violation_tol_rel * scale

    def evaluate(delta: np.ndarray):
        xi = xi_hat.copy()
        xi[J] += delta
        rs, re = rec.solve(x_s, xi), rec.solve(x_e, xi)
        if rs.status != "optimal" or re.status != "optimal":
            return None, None, xi
        return cdiff + re.value - rs.value, rs, xi

    # candidate start prices: the dual at xi_hat plus distinct face vertices
    def key(pi):
        g = HJ.T @ pi
        return tuple(np.round(g / (1.0 + np.abs(g)), 9))

    key_pi = key
    starts, seen = [r_hat.pi], {key(r_hat.pi)}
    order = np.argsort(-width)[: cfg.max_face_coords]
    for j in order:
        if not wide[j]:
            continue
        for v in (verts[2 * j], verts[2 * j + 1]):
            kv = key(v)
            if kv not in seen:
                seen.add(kv)
                starts.append(v)

    pool: List[np.ndarray] = []                        # verified violation points (deltas), all norms

    def frozen(pi: np.ndarray, p: str) -> PointResult:
        g = HJ.T @ pi
        return model.solve(float(pi @ h_hat), g, g, p, tol=cfg.l2_walk_tol if p == "2" else None)

    def walk(res: PointResult, best: list, p: str) -> int:
        """Price walk from a solved frozen-price model; keeps the closest verified violation in best."""
        it, r_prev = 0, math.inf
        for _ in range(cfg.max_walk_iter):
            if res.status != "optimal" or time.perf_counter() - t0 > cfg.time_budget_s:
                break
            it += 1
            gap, rs, _ = evaluate(res.delta)
            if gap is None:
                break
            if gap <= tol_v:
                pool.append(res.delta.copy())
                if res.radius < best[0]:
                    best[0], best[1] = res.radius, res.delta.copy()
            if not res.radius < r_prev * (1.0 - 1e-9):
                break
            r_prev = res.radius
            res = frozen(rs.pi, p)
        return it

    wide_idx = np.flatnonzero(wide)

    def lower_bound(p: str, tol: Optional[float] = None, target: Optional[float] = None):
        """(LB, point, method): min over the face of the frozen radius, from below.
        Box corners of the wide price coordinates when few, else the split LP. For l2 every value
        is a cutting-plane lower bound; with a target the corners stop once the verdict is known."""
        if wide_idx.size <= cfg.max_box_wide:
            LB, pt = math.inf, None
            for bits in itertools.product((0, 1), repeat=int(wide_idx.size)):
                v = g_hat.copy()
                v[wide_idx] = np.where(np.asarray(bits, bool), gU[wide_idx], gL[wide_idx])
                r = model.solve(Q_hat, v, v, p, tol=tol, target=target)
                if r.status == "optimal":
                    if r.bound < LB:
                        LB, pt = r.bound, r.delta
                    if target is not None and r.upper < target:
                        break                      # this corner alone rules out the certificate
                elif r.status != "infeasible":
                    return math.nan, None, "box_corners_failed"
            return LB, pt, "exact_singleton" if wide_idx.size == 0 else "box_corners"
        r = model.solve(Q_hat, gL, gU, p, tol=tol, target=target)
        if r.status == "optimal":
            return r.bound, r.delta, "split_relaxation"
        return (math.inf if r.status == "infeasible" else math.nan), None, "split_relaxation"

    ray_cache: Dict[Any, np.ndarray] = {}
    r_ev_hat = rec.solve(x_e, xi_hat)
    g_ev = HJ.T @ r_ev_hat.pi if r_ev_hat.status == "optimal" else None

    probe_duals: Dict[Any, np.ndarray] = {}            # x* duals at far points of the rays (stressed x*)

    def ray_point(u: np.ndarray) -> Optional[np.ndarray]:
        """A violation point xi_hat + t u (t > 0), by doubling then bisection; None if the ray leaves D first.
        Also keeps x*'s duals at the last in-domain grid points as walk starts."""
        key = tuple(np.round(u, 12))
        if key in ray_cache:
            return ray_cache[key]
        s0 = max(1e-6, 1e-2 * float(np.max(np.abs(xi_hat[J]), initial=0.0))) / max(1e-12, float(np.max(np.abs(u))))
        t_lo, t_hi, t, seen = 0.0, None, s0, []
        for _ in range(cfg.ray_grid):
            if time.perf_counter() - t0 > cfg.time_budget_s:
                break
            gap, rs, _ = evaluate(t * u)
            if gap is None:
                break                              # left the domain (convex along the ray)
            seen.append(rs.pi)
            if gap <= tol_v:
                t_hi = t
                break
            t_lo, t = t, 2.0 * t
        for pi in seen[-cfg.probes_per_ray:]:
            probe_duals.setdefault(key_pi(pi), pi)
        out = None
        if t_hi is not None:
            for _ in range(60):
                if t_hi - t_lo <= 1e-10 * t_hi:
                    break
                tm = 0.5 * (t_lo + t_hi)
                gap, _, _ = evaluate(tm * u)
                if gap is not None and gap <= tol_v:
                    t_hi = tm
                else:
                    t_lo = tm
            out = t_hi * u
        ray_cache[key] = out
        return out

    def ray_points(lb_dir: Optional[np.ndarray]) -> list:
        """Violation points on rays: the lower bound's direction, toward the other scenarios, uniform and
        proportional demand growth, then single coordinates and two-mode transfers e_i - e_j ranked by an
        optimistic first-order rate of Delta."""
        dirs = []
        if lb_dir is not None and np.any(lb_dir != 0):
            dirs.append(lb_dir / float(np.max(np.abs(lb_dir))))
        for s_idx in np.argsort(gaps)[: cfg.max_scenario_rays]:
            u = prob.xis[s_idx][J] - xi_hat[J]
            if s_idx != s_hat and np.any(u != 0):
                dirs.append(u / float(np.max(np.abs(u))))
        dirs.append(np.ones(J.size))
        if np.any(xi_hat[J] != 0):
            dirs.append(np.abs(xi_hat[J]) / float(np.max(np.abs(xi_hat[J]))))
        if g_ev is not None:
            up = g_ev - gU_raw                     # rate of +e_j
            dn = gL_raw - g_ev                     # rate of -e_j
            cand = [(up[j], ("+", j)) for j in range(J.size)] + [(dn[j], ("-", j)) for j in range(J.size)]
            if J.size >= 2:
                R = up[:, None] + dn[None, :]
                np.fill_diagonal(R, np.inf)
                flat = np.argsort(R, axis=None)[: cfg.max_rays]
                cand += [(R.flat[f], ("pair", int(f // J.size), int(f % J.size))) for f in flat]
            cand.sort(key=lambda c: c[0])
            for _, tag in cand[: cfg.max_rays]:
                u = np.zeros(J.size)
                if tag[0] == "+":
                    u[tag[1]] = 1.0
                elif tag[0] == "-":
                    u[tag[1]] = -1.0
                else:
                    u[tag[1]], u[tag[2]] = 1.0, -1.0
                dirs.append(u)
        pts = [q for q in (ray_point(u) for u in dirs) if q is not None]
        return sorted(pts, key=lambda v: float(np.max(np.abs(v))))

    report["norms"] = {}
    timed_out = [False]
    best_deltas: Dict[str, np.ndarray] = {}
    order = sorted(norms, key=lambda q: q == "2")       # l2 last: it reuses the points found for l1, linf
    for p in order:
        # lower bound on U_p^0 = min over the face of the frozen radius (l2: a quick valid bound first)
        LB, lb_delta, lb_method = lower_bound(p, tol=cfg.l2_walk_tol if p == "2" else None)
        target = (1.0 - cfg.margin) * LB if math.isfinite(LB) else LB
        best: list = [math.inf, None]
        for q in pool:                                   # points found for other norms
            if _norm(q, p) < best[0]:
                best[0], best[1] = _norm(q, p), q.copy()

        def done() -> bool:
            if time.perf_counter() - t0 > cfg.time_budget_s:
                timed_out[0] = True
                return True
            return math.isfinite(best[0]) and (math.isinf(LB) or best[0] <= target)

        # 1) the dual returned at xi_hat
        res_hat = frozen(r_hat.pi, p)
        frozen_at_hat = res_hat.upper if res_hat.status == "optimal" else math.inf
        U0_upper = frozen_at_hat
        iters, n_starts = 0, 0
        if not done():
            iters, n_starts = walk(res_hat, best, p), 1
        # 2) the dual of x* at the lower bound's point
        if not done() and lb_delta is not None:
            _, rs_lb, _ = evaluate(lb_delta)
            if rs_lb is not None:
                iters += walk(frozen(rs_lb.pi, p), best, p)
                n_starts += 1
        # 3) other vertices of the dual face, smallest frozen radius first
        if not done() and len(starts) > 1:
            ev = []
            for pi in starts[1:]:
                r = frozen(pi, p)
                rad = r.upper if r.status == "optimal" else math.inf
                U0_upper = min(U0_upper, rad)
                ev.append((rad, r))
            ev.sort(key=lambda e: e[0])
            for rad, r in ev:
                if done() or n_starts >= cfg.max_starts:
                    break
                iters += walk(r, best, p)
                n_starts += 1
        # 4) fallback: violation points on rays, then walks from their duals
        if not done():
            for delta in ray_points(lb_delta):
                if done() or n_starts >= cfg.max_starts + cfg.max_rays + cfg.max_scenario_rays:
                    break
                gap, rs, _ = evaluate(delta)
                if gap is None:
                    continue
                if gap <= tol_v:
                    pool.append(delta.copy())
                    if _norm(delta, p) < best[0]:
                        best[0], best[1] = _norm(delta, p), delta.copy()
                iters += walk(frozen(rs.pi, p), best, p)
                n_starts += 1
        # 5) x* duals at stressed far points of the rays: frozen radius, then walks from the closest
        if not done() and probe_duals:
            ev = []
            for pi in probe_duals.values():
                r = frozen(pi, p)
                if r.status == "optimal":
                    ev.append((r.upper, r))
            ev.sort(key=lambda e: e[0])
            for rad, r in ev[: cfg.max_starts]:
                if done():
                    break
                iters += walk(r, best, p)
                n_starts += 1
        UB = best[0]
        # l2: tighten the lower bound until the verdict is known
        if p == "2" and math.isfinite(UB) and math.isfinite(LB) and UB > target:
            LB2, _, lb_method = lower_bound(p, tol=cfg.kelley_tol, target=UB / (1.0 - cfg.margin))
            if math.isnan(LB2):
                LB = math.nan
            else:
                LB = max(LB, LB2)
            target = (1.0 - cfg.margin) * LB if math.isfinite(LB) else LB
        if math.isinf(UB) or math.isnan(LB):
            certified, ratio = False, math.nan
        elif math.isinf(LB):
            certified, ratio = True, 0.0
        else:
            ratio = UB / LB if LB > 0 else math.inf
            certified = bool(UB <= target)
        report["norms"][f"l{p}"] = {"certified": certified, "ratio_UB_over_LB": ratio, "UB": UB, "LB_frozen": LB,
                                    "LB_method": lb_method, "frozen_radius_at_xi_hat": frozen_at_hat,
                                    "U0_upper": U0_upper, "n_starts": n_starts, "walk_iterations": iters}
        if best[1] is not None:
            best_deltas[p] = best[1]
        report["norms"][f"l{p}"]["time_budget_hit"] = timed_out[0]
        if not certified:
            reasons.append(f"same_basis_not_excluded_l{p}" if not math.isinf(UB) else f"no_violation_found_l{p}")
            if cfg.stop_at_first_failure:
                break
    report["norms"] = {f"l{p}": report["norms"][f"l{p}"] for p in norms if f"l{p}" in report["norms"]}

    # Q(x*, .) and Q(x_EV, .) along the segment to each UB point (the earlier post-hoc test)
    if cfg.diagnostics and (not reasons or not cfg.stop_at_first_failure):
        lam = np.linspace(0.0, 1.0, cfg.kink_samples)
        for p, delta in best_deltas.items():
            qs, qe = [], []
            for t in lam:
                xi = xi_hat.copy()
                xi[J] += t * delta
                a, bb = rec.solve(x_s, xi), rec.solve(x_e, xi)
                qs.append(a.value if a.status == "optimal" else math.inf)
                qe.append(bb.value if bb.status == "optimal" else math.inf)
            ks, affs = _kinks(np.asarray(qs), lam)
            ke, affe = _kinks(np.asarray(qe), lam)
            report["norms"][f"l{p}"].update(star_kinks=ks, star_affine=affs, ev_kinks=ke, ev_affine=affe,
                                            coords_moved=int(np.sum(np.abs(delta) > 1e-9)))

    # uniqueness of x* and x_EV last: the most expensive check on large instances
    if cfg.require_unique_first_stage and (not reasons or not cfg.stop_at_first_failure):
        if x_star is None:
            _uniqueness(prob, prob.xis, prob.p, sp_out, cfg, rng)
            if not sp_out["unique"]:
                reasons.append("x_star_not_unique")
        if x_ev is None and (not reasons or not cfg.stop_at_first_failure):
            _uniqueness(prob, xi_bar.reshape(1, -1), np.ones(1), ev_out, cfg, rng)
            if not ev_out["unique"]:
                reasons.append("x_EV_not_unique")
        first_stage_report()

    report["passed"] = not reasons
    report["lp_solves"] = {"recourse": rec.n_solves, "nearest_point": model.n_solves}
    report["qp_backend"] = model.qp_backend
    report["seconds"] = time.perf_counter() - t0
    return _json_safe(report)


def _json_safe(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if isinstance(v, np.ndarray):
        return _json_safe(v.tolist())
    if isinstance(v, (np.floating,)):
        v = float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, float) and not math.isfinite(v):
        return "inf" if v > 0 else ("-inf" if v < 0 else "nan")
    return v


def summary_row(name: str, report: Mapping[str, Any]) -> Dict[str, Any]:
    """Flat row for a CSV report."""
    row = {"instance": name, "passed": report.get("passed"), "reasons": ";".join(report.get("reasons", [])),
           "scenario": (report.get("scenario") or {}).get("index_1_based"),
           "gap_at_xi_hat": (report.get("scenario") or {}).get("gap"),
           "x_star_unique": (report.get("first_stage") or {}).get("x_star_unique"),
           "x_EV_unique": (report.get("first_stage") or {}).get("x_EV_unique"),
           "face_singleton": (report.get("dual_face") or {}).get("singleton"),
           "seconds": report.get("seconds")}
    for p, r in (report.get("norms") or {}).items():
        for k in ("certified", "ratio_UB_over_LB", "UB", "LB_frozen", "frozen_radius_at_xi_hat", "star_kinks", "ev_kinks"):
            row[f"{p}_{k}"] = r.get(k)
    return row


# ---------------------------------------------------------------------------
# CLI: screen existing instance folders
# ---------------------------------------------------------------------------

def _instance_files(root: Path) -> List[Path]:
    files = []
    for d in sorted(root.iterdir()):
        f = d / "input_data" / f"{d.name}.json"
        if f.is_file():
            files.append(f)
    return files


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Screen LandS/TSSP instances for the same-basis weakness.")
    ap.add_argument("--root", required=True, help="folder of instance folders <name>/input_data/<name>.json")
    ap.add_argument("--instances", nargs="*", default=None, help="instance names (default: all)")
    ap.add_argument("--norms", nargs="+", default=list(NORMS))
    ap.add_argument("--margin", type=float, default=ScreenConfig.margin)
    ap.add_argument("--out", default="screen_report")
    args = ap.parse_args(argv)
    cfg = ScreenConfig(norms=tuple(args.norms), margin=args.margin, stop_at_first_failure=False)
    rows, reports = [], {}
    for f in _instance_files(Path(args.root)):
        name = f.parent.parent.name
        if args.instances and name not in args.instances:
            continue
        rep = screen_instance(json.loads(f.read_text()), cfg)
        reports[name] = rep
        rows.append(summary_row(name, rep))
        print(f"{name}: {'PASS' if rep['passed'] else 'FAIL'} {rep['reasons']}", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "screen_reports.json").write_text(json.dumps(reports, indent=2))
    if rows:
        import csv
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "instance", k))
        with (out / "screen_report.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
