"""Tests for the screened LandS generator (instance_generator.py, version 1.2).

Run:  python -m pytest -q test_instance_generator.py
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import instance_generator as ig
from basis_screen import ScreenConfig

# data hashes of two version 1.1 instances (lands_generated_instances, base seed 12345)
V11_HASHES = {
    ("small", 1, 1, 1): "74750b2cdc4dee22256a458f9476b1fd24b385242c439b0c62c892d502b6739b",
    ("small", 2, 1, 3): "645290da2264d378ba852ff76de6d8e0d0db06d8ba381428fb7862cac1609fb3",
}


def test_attempt_zero_legacy_reproduces_version_1_1():
    for (cls, X, Y, Z), h in V11_HASHES.items():
        data = ig.generate_lands_instance(cls, X, Z, scenario_ref_id=Y, n_scenarios=10, attempt=0, seed_scheme="legacy")
        assert ig.data_hash(data) == h


def test_seeds_are_deterministic_and_distinct():
    a = ig.attempt_seed(12345, "small", 1, 1, 1, attempt=0, seed_scheme="legacy")
    assert a == ig._make_seed(12345, "small", 1, 1, 1)
    # legacy retries (attempt >= 1) are keyed seeds
    assert ig.attempt_seed(12345, "small", 1, 1, 1, 2, "legacy") == ig.attempt_seed(12345, "small", 1, 1, 1, 2, "keyed")
    keyed = {ig.attempt_seed(12345, c, X, Y, Z, k, "keyed")
             for c in ("small", "med", "hard") for X in (1, 2, 3) for Y in (1, 2) for Z in range(1, 6) for k in range(4)}
    assert len(keyed) == 3 * 3 * 2 * 5 * 4
    assert ig.attempt_seed(1, "med", 2, 1, 3, 5, "keyed") == ig.attempt_seed(1, "med", 2, 1, 3, 5, "keyed")


def test_screened_instance_passes_and_is_reproducible():
    cfg = ScreenConfig()
    d1, rep1, hist1 = ig.generate_screened_instance("small", 1, 1, n_scenarios=10, screen_config=cfg)
    d2, rep2, hist2 = ig.generate_screened_instance("small", 1, 1, n_scenarios=10, screen_config=cfg)
    assert rep1["passed"] and d1["metadata"]["screen"]["passed"]
    assert ig.data_hash(d1) == ig.data_hash(d2)
    assert d1["metadata"]["attempt"] == d2["metadata"]["attempt"] == len(hist1) - 1
    # every norm certified in the kept attempt
    assert all(r["certified"] for r in d1["metadata"]["screen"]["per_norm"].values())
    # the metadata record is JSON-serialisable
    json.dumps(d1)


def test_suite_counts_manifest_verify_and_rewrite(tmp_path):
    root = tmp_path / "suite"
    out = ig.generate_benchmark_suite(root, size_classes=("small",), num_replicates=2, log=None)
    assert out["counts_by_class"] == {"small": 6}
    man = json.loads((root / "suite_manifest.json").read_text())
    assert len(man["instances"]) == 6 and all(r["passed"] for r in man["instances"])
    assert (root / "screen_summary.csv").exists()
    assert ig.verify_suite(root)["mismatches"] == []
    # a second run finds the same data: files kept, results folders untouched
    marker = root / man["instances"][0]["instance"] / "output_data" / "result.json"
    marker.write_text("{}")
    ig.generate_benchmark_suite(root, size_classes=("small",), num_replicates=2, log=None)
    man2 = json.loads((root / "suite_manifest.json").read_text())
    assert {r["write_status"] for r in man2["instances"]} == {"kept"}
    assert marker.exists()


def test_different_data_needs_overwrite_and_keeps_old_results(tmp_path):
    name = "lands_instance_small_1_1_1"
    a = ig.generate_lands_instance("small", 1, 1, n_scenarios=10, attempt=0)
    b = ig.generate_lands_instance("small", 1, 1, n_scenarios=10, attempt=1)
    ig.write_instance(a, tmp_path, name)
    (tmp_path / name / "output_data" / "old.json").write_text("{}")
    with pytest.raises(FileExistsError):
        ig.write_instance(b, tmp_path, name)
    _, status = ig._write_instance_checked(b, tmp_path, name, overwrite=True)
    assert status == "replaced"
    stale = [p for p in (tmp_path / name).iterdir() if p.name.startswith("output_data_stale_")]
    assert len(stale) == 1 and (stale[0] / "old.json").exists()


def test_legacy_seed_collision_is_refused(tmp_path):
    with pytest.raises(ValueError):
        ig.generate_benchmark_suite(tmp_path, size_classes=("small",), num_replicates=2,
                                    scenario_reference_ids=(1, 2), screen=False, log=None)


def test_unscreened_mode_writes_attempt_zero(tmp_path):
    out = ig.generate_benchmark_suite(tmp_path, size_classes=("small",), num_replicates=1, screen=False, log=None)
    man = json.loads((tmp_path / "suite_manifest.json").read_text())
    assert out["counts_by_class"] == {"small": 3}
    assert all(r["attempt"] == 0 for r in man["instances"])


def test_cli_verify(tmp_path):
    ig.main(["--root_dir", str(tmp_path), "--classes", "small", "--num_replicates", "1"])
    assert ig.main(["--root_dir", str(tmp_path), "--verify"]) == 0
