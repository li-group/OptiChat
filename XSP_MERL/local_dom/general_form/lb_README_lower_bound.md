# Ball-vertex lower bounds on the local dominance radius

LP-only, certified lower bounds on

    gamma_0 = min { ||xi - xi_hat|| : xi in D, Delta(xi) <= 0 },
    Delta(xi) = [c'x_EV + Q(x_EV, xi)] - [c'x* + Q(x*, xi)],
    Q(x, xi)  = min { d'y : W y <= H xi - T x, y >= 0 },

for the general-form TSSP instances in `general_form/`. No MIP solver is needed: everything is
solved with SciPy's HiGHS LP solver.

## Files

| File | What it is |
|---|---|
| `ball_vertex_lb.py` | The method (library and command line). |
| `test_ball_vertex_lb.py` | Tests: hand-computed toys, brute-force grids, an end-to-end CLI run, and real LandS instances. |
| `compare_with_gurobi.py` | Optional: puts the bounds next to the Gurobi SOS1 summary CSVs. |

## Requirements

Python 3.8 or later, NumPy, SciPy 1.7 or later (for HiGHS duals), and pytest for the tests.

## Method in one paragraph

Freeze the EV recourse price at the realized scenario: take an optimal dual `pi_a` of the
x_EV recourse LP at `xi_hat`. By weak duality,
`psi(xi) = c'(x_EV - x*) + pi_a'(H xi - T x_EV) - Q(x*, xi)` is at most `Delta(xi)`, equals it at
`xi_hat`, and is `-inf` where x\* cannot operate. `psi` is concave, so its minimum over an ℓ1 ball
is at a vertex `xi_hat ± r e_k`, and only the coordinates `J` with `H[:, k] != 0` matter.
Along each of the 2|J| rays, `psi` is concave and positive at 0, so doubling plus bisection finds
where it reaches 0. The smallest of those radii, shrunk slightly and re-checked at all 2|J|
vertices, is a certified ℓ1 lower bound. If every vertex is positive, x\* is feasible on the whole
ball and `gamma_0 > r`, so `sum_i t_i >= r` is a valid cut for the SOS1 model.

ℓ∞ and ℓ2 bounds: `LB_inf = max(LB_1 / |J|, box)` and `LB_2 = max(LB_1 / sqrt(|J|), box)`.
The box bound applies when every active column of `H` has a constant sign: then the worst
corner for x\* is `xi_hat + r*sigma`, and the ℓ2 ball sits inside the box.

Safeguards: every LP is checked (primal and dual feasibility, strong duality), duals are repaired
to lie exactly in `Pi`, the x\* cost enters `psi` through a certified upper bound, and a vertex
counts as positive only above a relative margin of `1e-7` of the cost scale.

## Usage

Run from anywhere, pointing `--root` at the folder that contains `lands_generated_instances/`:

```bash
python ball_vertex_lb.py --root path/to/general_form                       # all instances
python ball_vertex_lb.py --root path/to/general_form --family small med    # some families
python ball_vertex_lb.py --root path/to/general_form --instances lands_instance_med_2_1_5
```

Options: `--scenario k` (default: the first scenario with a positive stored cost gap, the same
rule as the SOS1 runs), `--out folder`, `--rtol`, `--r-max`, `--shrink`.

Expected instance layout (as in `general_form/`):

```
<root>/lands_generated_instances/<name>/input_data/<name>.json        c, d, T, W, H, xi_1, xi_2, ...
<root>/lands_generated_instances/<name>/output_data/stochastic_results.json      x_star
<root>/lands_generated_instances/<name>/output_data/expectedvalue_results.json   x_EV
<root>/lands_generated_instances/<name>/output_data/cost_gap_diagnostics.json    stored gaps (optional)
```

Outputs, in `<root>/ball_vertex_lb_results/` by default:

- `ball_vertex_lb_summary.csv`: one row per instance with `delta_hat`, `lb_l1`, `lb_l2`,
  `lb_inf`, `lb_inf_box`, the binding ray and why it stopped (`crossing`, or
  `x_star_infeasible`), checks, LP count and run time.
- `ball_vertex_lb_summary.json`: the full results, including every ray.
- `instances/<name>.json`: one file per instance.

The exit code is 0 when every instance is certified, no LP failed, and `Delta(xi_hat)` matches
the stored gap.

From Python:

```python
import ball_vertex_lb as bv
inst = bv.Instance.load(root, "lands_instance_med_3_1_1")
res = bv.run_instance(inst)                  # or bv.ball_vertex_bounds(inst, xi_hat)
print(res["lb_l1"], res["lb_l2"], res["lb_inf"])
```

## Comparing with the Gurobi runs (optional)

```bash
python compare_with_gurobi.py --root path/to/general_form \
    --lb-csv path/to/general_form/ball_vertex_lb_results/ball_vertex_lb_summary.csv
```

This writes `gurobi_comparison.csv`, with one row per (instance, norm, formulation): Gurobi's
status, incumbent and final best bound, the LP bound, whether the LP bound is at most the
incumbent, and whether it is above Gurobi's bound. It also prints a summary.

## Tests

```bash
pytest -q test_ball_vertex_lb.py                                          # toys and random instances
BALL_VERTEX_LB_ROOT=path/to/general_form pytest -q test_ball_vertex_lb.py # also real LandS instances
```

The real-instance tests compare against the benchmark values and sample points inside each
certified ball, where `Delta` must be positive.

## Checked on the 30 small and medium LandS instances

- All 33 tests pass (about 3 minutes with the real instances).
- The command line on all 30 instances takes 56 s in total (0.3 to 5.5 s per instance,
  279 to 1,728 LPs each). Every instance is certified, and the bounds are identical to the
  benchmark run used in the slides.
- Against the 180 Gurobi runs:
  - the LP bound is at most Gurobi's incumbent in all runs;
  - it is positive in all 63 runs where Gurobi's final bound is 0;
  - it is above Gurobi's final bound in 64 runs.
