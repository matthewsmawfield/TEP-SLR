#!/usr/bin/env python3
"""Focused post-run validation for Step 3.4; does not change scientific gates."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "steps"))
import step_3_4_real_epoch_optical_propagation as s34  # noqa: E402


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    production = json.loads((ROOT / "results/outputs/step_3_4_real_epoch_optical_propagation.json").read_text())
    pilot = json.loads((ROOT / "results/outputs/step_3_4_real_epoch_optical_propagation_pilot.json").read_text())
    assert production["run_type"] == "production" and production["n_monte_carlo"] == 12
    assert pilot["run_type"] == "pilot" and pilot["n_monte_carlo"] == 2
    assert production["total_coverage"]["fraction"] == 1.0
    assert production["provenance"]["script_sha256"] == digest(Path(s34.__file__))
    assert production["provenance"]["geometry_cache_sha256"] == digest(Path(production["provenance"]["geometry_cache"]))
    assert production["provenance"]["input_residuals_sha256"] == digest(s34.INPUT_CSV)
    for gate in ("real_epoch_coverage", "stored_model_range_reproduced",
                 "canonical_estimator_reproduced_on_observed_mask",
                 "full_observed_satellite_channel_mix"):
        assert production["verdict"]["gates"][gate] is True
    assert "joint_inertial_geo_lam3210" in production["operator_scans"]
    assert "joint_inertial_geo_lam3210" in pilot["operator_scans"]
    controls = json.loads((ROOT / "results/outputs/step_3_4_projector_controls.json").read_text())
    assert controls["status"] == "PASS"
    assert controls["provenance"]["step_3_4_script_sha256"] == digest(Path(s34.__file__))
    assert controls["provenance"]["geometry_cache_sha256"] == digest(s34.GEOMETRY_NPZ)
    timescale = json.loads((ROOT / "results/outputs/step_3_4_estimator_timescale_audit.json").read_text())
    assert timescale["n_monte_carlo"] == 12
    assert timescale["not_a_replacement_for_canonical_estimator"] is True
    assert timescale["provenance"]["step_3_4_script_sha256"] == digest(Path(s34.__file__))
    assert timescale["provenance"]["geometry_cache_sha256"] == digest(s34.GEOMETRY_NPZ)
    for check in timescale["independent_pair_week_validation"].values():
        assert check["n_direct_pair_week_pearson_checks"] >= 24
        assert check["max_abs_vectorized_minus_direct"] < 1e-12
    temporal = json.loads((ROOT / "results/outputs/step_3_4_temporal_coherence_audit.json").read_text())
    assert temporal["provenance"]["step_3_4_script_sha256_at_audit"] == digest(Path(s34.__file__))
    assert temporal["provenance"]["geometry_cache_sha256"] == digest(s34.GEOMETRY_NPZ)
    assert temporal["decade_static_reference"]["status"] == production["status"]
    for label, value in temporal["decade_static_reference"]["primary_cross"].items():
        assert value == production["operator_scans"]["joint_lam3210"]["cross_satellite"][label]["mean_r"]

    # The production ensemble's first two realizations must reproduce the pilot
    # exactly after the inertial-frame fix and filter-decomposition addition.
    for arm in production["operator_scans"]:
        for channel in ("same_satellite", "cross_satellite"):
            for label, stats in production["operator_scans"][arm][channel].items():
                pilot_values = pilot["operator_scans"][arm][channel][label]["realization_values"]
                np.testing.assert_allclose(stats["realization_values"][:2], pilot_values,
                                           rtol=0, atol=1e-14)

    # Independent dense-grid quadrature of the analytic line integral, including
    # a convergence check rather than a single loose tolerance.
    rng = np.random.default_rng(991)
    a, b = rng.normal(size=3) * 7000, rng.normal(size=3) * 12000
    kv, ph = rng.normal(size=(11, 3)) / 3210, rng.uniform(0, 2 * np.pi, 11)
    exact = s34.integrate_leg(a[None, :], b[None, :], kv, ph)[0]
    errors = []
    for n in (20000, 40000, 80000):
        u = np.linspace(0, 1, n)
        points = a + u[:, None] * (b - a)
        numerical = np.trapezoid(np.cos(points @ kv.T + ph), u, axis=0).sum()
        numerical *= np.linalg.norm(b - a) * np.sqrt(2 / len(kv))
        errors.append(abs(numerical - exact))
    assert errors[-1] < errors[0] and errors[-1] < 2e-5

    local_md = ROOT / "C8-TEP-SLR-v0.8-Mombasa.md"
    shared_md = ROOT.parent / "manuscripts" / local_md.name
    assert local_md.read_bytes() == shared_md.read_bytes()
    print(f"Production status: {production['status']} (scientific gates recorded, not hidden)")
    print("Technical gates, provenance hashes, deterministic pilot, quadrature, and manuscript sync: PASS")
    print(f"Quadrature errors (km): {errors}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
