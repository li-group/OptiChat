# LandS instance generator 1.2: screened against the same-basis weakness

Files

| file | role |
|---|---|
| `instance_generator.py` | generator (data model unchanged from 1.1); screens every instance before writing it |
| `basis_screen.py` | the screen; also a CLI that screens existing instance folders |
| `general_model.py` | unchanged (the generator still uses its `validate_instance`, `evaluate_recourse`) |
| `test_basis_screen.py`, `test_instance_generator.py` | tests (`python -m pytest -q`) |

Dependencies: numpy, scipy (HiGHS through `scipy.optimize.linprog`). No Gurobi or Pyomo needed.

## What the screen rejects

For each instance the screen solves SP and EV (HiGHS), takes the scenario the SOS1 experiments use
(the first scenario with Delta > 1e-8), and rejects the instance if any of these fails:

1. **Unique first stage.** x\* and x_EV are unique, so Gurobi in your pipeline returns the same
   pair as the screen. Tested by the spread of the first stage over the eps-optimal face at two
   slack levels (a unique optimum shrinks with the slack, a face of alternative optima does not).
2. **Robust selection.** No scenario up to the selected one has a gap within solver noise of 1e-8.
3. **No same basis, in every screened norm (default l1, l2, linf).** The nearest violation must need
   x\*'s recourse prices to change.

### The test in item 3

For an optimal dual pi of x\*'s recourse LP, weak duality gives Q(x\*, xi) >= pi^T (H xi - T x\*), so

    phi_pi(xi) = c^T (x_EV - x*) + Q(x_EV, xi) - pi^T (H xi - T x*)  >=  Delta(xi).

U(pi) = min ||xi - xi_hat|| s.t. phi_pi(xi) <= 0 (both recourse LPs feasible) is an LP (l1, linf) or a
convex QP (l2), and its solution is a true violation point. Let F be the optimal dual face of x\*'s
recourse at xi_hat and U0 = min over F of U(pi): the radius reachable **without the prices
changing**. The instance has the same-basis weakness when gamma = U0, which is when the SOS1 model is
solved by the LP with the prices of xi_hat. This is the earlier post-hoc check ("Q(x\*, .) affine
from xi_hat to Gurobi's nearest violation") turned into a property of the instance.

The screen certifies **UB <= (1 - margin) LB** (margin 1%):

* UB: distance of a violation point verified with independent recourse LPs. It is found by a price
  walk (solve U(pi), take x\*'s dual at the new point, repeat), started from the duals at xi_hat,
  at the other vertices of F, at points on rays (toward the other scenarios, demand growth, single
  modes, two-mode transfers) and at stressed points far along those rays.
* LB <= U0: exact when F is a point; the minimum over the corners of the box of degenerate price
  coordinates when there are at most 8 of them; otherwise an LP relaxation.

Then gamma <= UB < LB <= U0, so no nearest violation point has the prices of xi_hat. The screen never
certifies an instance with the weakness; it can fail to certify one without it, which only costs a
redraw. l2 uses cutting planes (each LP value is a valid lower bound); the HiGHS QP solver can be
selected with `ScreenConfig(qp_backend="highspy")` but was much slower on these instances.

## Results (base seed 12345, Y = 1, 5 replicates)

* **Validation against your Gurobi runs** (30 small/med instances x 3 norms, one-sided SOS1 results):
  the screen certified none of the 12 runs whose Gurobi solution has Q(x\*, .) affine from xi_hat
  (same basis) and 74 of the 77 runs with an x\*-side kink. Its UB never undercuts a Gurobi optimum
  (61 OPTIMAL runs, worst -6e-7 relative) and beats the incumbent in 8 of 28 TIME_LIMIT runs.
* **The 1.1 suite:** 32 of 45 instances pass (small 9/15, med 12/15, hard 11/15). The 13 failures are
  same-basis cases (mostly l1; small_1_1_1, 1_1_5, 2_1_2, 3_1_2, 3_1_4, 3_1_5; med_1_1_1, 1_1_5,
  2_1_4; hard_1_1_4, 1_1_5, 2_1_4, 3_1_2, the last also with a non-unique x\*).
* **The 1.2 suite:** 15 instances per class, all passing. The 32 passing 1.1 instances are kept
  bit for bit (their Gurobi x\*, x_EV equal the reference solution to 2e-13); the 13 failing slots
  are redrawn (68 draws in all). 10.5 min on 2 cores; hard_3 instances take 1-3 min per attempt.
  Regenerating from the manifest reproduces every data hash.

## Reproducibility and equal counts

Every slot (class, template X, scenario reference Y, replicate Z) draws attempts 0, 1, 2, ... and keeps
the first one that passes; each class gets templates x references x replicates instances (15 each by
default). Seeds:

* `--seed_scheme legacy` (default): attempt 0 uses the 1.1 seed, so a 1.1 instance that passes is
  reproduced bit for bit and its existing results stay valid. Retries use
  `SeedSequence([base_seed, class, X, Y, Z, attempt])`. The 1.1 formula collides for some multi-Y
  suites (Y + Z); the generator refuses such a suite in legacy mode.
* `--seed_scheme keyed`: every attempt is keyed.

The seed, attempt, rejected attempts (with reasons) and the screen record (reference x\*, x_EV,
selected scenario, per-norm UB/LB) are in each instance's `metadata`. The suite root gets
`suite_manifest.json` (seeds, attempts, SHA-256 of the model data, screen results) and
`screen_summary.csv`.

## Commands

    # generate small, med, hard (15 each), screened
    python instance_generator.py --root_dir lands_instances --workers 4

    # regenerate from the manifest and compare hashes (no solver)
    python instance_generator.py --root_dir lands_instances --verify

    # screen an existing folder of instances (full report, every check)
    python basis_screen.py --root lands_generated_instances --out screen_report

Writing into a folder that already holds instances: an instance with the same model data is kept
and its `output_data` is left alone; one with different data needs `--overwrite`, and its old
`output_data` is renamed `output_data_stale_<hash>` (nothing is deleted).

Options: `--screen_norms 1 2 inf`, `--screen_margin 0.01`, `--max_attempts 50`, `--no_screen`.
