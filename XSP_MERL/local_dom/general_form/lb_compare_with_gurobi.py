#!/usr/bin/env python3
"""
compare_with_gurobi.py
======================

Put the ball-vertex lower bounds next to the Gurobi SOS1 runs.

Reads
    <lb-csv>   ball_vertex_lb_summary.csv written by ball_vertex_lb.py
    <root>/... the six Gurobi summary CSVs (l1 / l2 / l_inf, one-sided / extended)

Writes <out> (default: next to the LB csv, gurobi_comparison.csv) with one row
per (instance, norm, formulation): Gurobi status, incumbent, final best bound,
the ball-vertex bound in the same norm, and

    lb_le_incumbent   the LP bound does not exceed Gurobi's incumbent (validity)
    lb_above_bound    the LP bound is above Gurobi's final best bound
    share_of_incumbent  LP bound / Gurobi incumbent (= share of gamma_0 when OPTIMAL)

and prints a short summary.  A Gurobi bound <= 1e-6 counts as 0.

Usage
    python compare_with_gurobi.py --root path/to/general_form \
        --lb-csv path/to/ball_vertex_lb_results/ball_vertex_lb_summary.csv
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, Optional

GUROBI_RUNS = {
    # (norm, formulation): (summary CSV relative to root, incumbent column, bound column)
    ("l1", "one-sided"): ("norm1_onesided_sos1_scalability_summary/sos1_scalability_summary.csv",
                          "objective_gamma", "best_bound"),
    ("l1", "extended"): ("norm1_extended_sos1_scalability_summary/extended_sos1_scalability_summary.csv",
                         "objective_gamma", "best_bound"),
    ("l2", "one-sided"): ("Norm_2_one_sided_sos1/Norm_2_one_sided_sos1_scalability_summary.csv",
                          "radius_incumbent", "best_bound_radius"),
    ("l2", "extended"): ("Norm_2_extended_sos1/Norm_2_extended_sos1_scalability_summary.csv",
                         "radius_incumbent", "best_bound_radius"),
    ("linf", "one-sided"): ("Norm_inf_one_sided_sos1/Norm_inf_one_sided_sos1_scalability_summary.csv",
                            "radius_incumbent", "best_bound_radius"),
    ("linf", "extended"): ("Norm_inf_extended_sos1/Norm_inf_extended_sos1_scalability_summary.csv",
                           "radius_incumbent", "best_bound_radius"),
}
LB_COLUMN = {"l1": "lb_l1", "l2": "lb_l2", "linf": "lb_inf"}
ZERO = 1e-6


def _f(v) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Compare ball-vertex lower bounds with the Gurobi SOS1 runs.")
    ap.add_argument("--root", type=Path, required=True, help="folder with the Gurobi summary CSVs")
    ap.add_argument("--lb-csv", type=Path, required=True, help="ball_vertex_lb_summary.csv")
    ap.add_argument("--out", type=Path, default=None, help="output CSV (default: gurobi_comparison.csv next to --lb-csv)")
    args = ap.parse_args(argv)

    with args.lb_csv.open(newline="", encoding="utf-8") as f:
        lb_rows: Dict[str, dict] = {r["instance"]: r for r in csv.DictReader(f)}

    out_rows = []
    for (norm, form), (rel, inc_col, bnd_col) in GUROBI_RUNS.items():
        path = args.root / rel
        if not path.exists():
            print(f"skipped (not found): {path}")
            continue
        with path.open(newline="", encoding="utf-8") as f:
            for g in csv.DictReader(f):
                name = g["instance_name"]
                if name not in lb_rows:
                    continue
                lb = _f(lb_rows[name][LB_COLUMN[norm]]) or 0.0
                inc, bnd = _f(g.get(inc_col)), _f(g.get(bnd_col))
                bnd0 = 0.0 if (bnd is None or bnd <= ZERO) else bnd
                scen_ok = (g.get("selected_scenario") or lb_rows[name]["scenario"]) == lb_rows[name]["scenario"]
                out_rows.append({
                    "instance": name, "norm": norm, "formulation": form, "status": g.get("status"),
                    "gurobi_runtime_sec": _f(g.get("runtime_sec")), "gurobi_incumbent": inc,
                    "gurobi_best_bound": bnd0, "ball_vertex_lb": lb,
                    "lb_le_incumbent": inc is None or lb <= inc * (1 + 1e-7) + 1e-9,
                    "lb_above_bound": lb > bnd0 * (1 + 1e-9) + 1e-12,
                    "share_of_incumbent": (lb / inc) if inc else None,
                    "same_scenario": scen_ok,
                })

    out = args.out or (args.lb_csv.parent / "gurobi_comparison.csv")
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()) if out_rows else ["instance"])
        w.writeheader()
        w.writerows(out_rows)

    n = len(out_rows)
    zero = [r for r in out_rows if r["gurobi_best_bound"] == 0.0]
    print(f"runs compared: {n}")
    print(f"  Gurobi status OPTIMAL: {sum(r['status'] == 'OPTIMAL' for r in out_rows)}")
    print(f"  Gurobi final bound 0:  {len(zero)}   (ball-vertex bound > 0 on {sum(r['ball_vertex_lb'] > 0 for r in zero)})")
    print(f"  ball-vertex above Gurobi's final bound: {sum(r['lb_above_bound'] for r in out_rows)}")
    print(f"  validity (LB <= incumbent) holds on all runs: {all(r['lb_le_incumbent'] for r in out_rows)}")
    print(f"  same realized scenario on all runs: {all(r['same_scenario'] for r in out_rows)}")
    print(f"wrote {out}")
    return 0 if all(r["lb_le_incumbent"] and r["same_scenario"] for r in out_rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
