#!/usr/bin/env python3
"""Independent projector, null-injection, and rotation controls for Step 3.4.

These are numerical implementation checks only. They do not alter or replace
any frozen scientific gate or Monte Carlo arm.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "steps"))
import step_3_4_real_epoch_optical_propagation as s34  # noqa: E402

OUT = ROOT / "results" / "outputs" / "step_3_4_projector_controls.json"
TOLERANCE = 2e-5


def direct_design(g: dict[str, np.ndarray], idx: np.ndarray, joint: bool,
                  geo_key: str) -> np.ndarray:
    """Construct the design independently of JointFilter's SVD basis."""
    n = len(idx)
    X = np.zeros((n, 7 * len(s34.SATELLITES) + 4), dtype=np.float64)
    sat = g["sat_idx"][idx]
    rows = np.arange(n)[:, None]
    cols = 7 * sat[:, None] + np.arange(7)[None, :]
    X[rows, cols] = g["h_sat"][idx]
    if joint:
        X[:, -4:] = g[geo_key][idx]
    norm = np.linalg.norm(X, axis=0)
    active = norm > 1e-12
    return X[:, active] / norm[active]


def main() -> int:
    g = s34.load_geometry()
    filters = {
        "joint_ecef_geocentre": s34.JointFilter(g, joint=True, geo_key="h_geo"),
        "joint_inertial_geocentre": s34.JointFilter(g, joint=True, geo_key="h_geo_inertial"),
        "per_satellite": s34.JointFilter(g, joint=False),
    }
    rng = np.random.default_rng(77123)
    checks = []
    for name, filt in filters.items():
        selected = sorted(set((0, len(filt.q_blocks) // 2, len(filt.q_blocks) - 1)))
        for block_number in selected:
            idx, q = filt.q_blocks[block_number]
            X = direct_design(g, idx, filt.joint, filt.geo_key)
            values = rng.normal(size=len(idx))
            fast = values - q @ (q.T @ values)
            coef, *_ = np.linalg.lstsq(X, values, rcond=1e-10)
            direct = values - X @ coef

            # Inject every retained column, including satellite orbit constants
            # and trends, shared geocentre translations, and global scale.
            injection_coef = np.linspace(-0.03, 0.04, X.shape[1])
            injected = X @ injection_coef
            injected_residual = injected - q @ (q.T @ injected)
            mixed = values + injected
            mixed_residual = mixed - q @ (q.T @ mixed)
            result = {
                "filter": name,
                "block_index": int(block_number),
                "n_rows": int(len(idx)),
                "n_columns": int(X.shape[1]),
                "retained_rank": int(q.shape[1]),
                "max_abs_svd_minus_direct_lstsq": float(np.max(np.abs(fast - direct))),
                "max_abs_injected_mode_after_filter": float(np.max(np.abs(injected_residual))),
                "max_abs_injection_invariance_error": float(np.max(np.abs(mixed_residual - fast))),
                "max_abs_design_times_residual": float(np.max(np.abs(X.T @ fast))),
            }
            result["pass"] = bool(
                result["max_abs_svd_minus_direct_lstsq"] < TOLERANCE
                and result["max_abs_injected_mode_after_filter"] < TOLERANCE
                and result["max_abs_injection_invariance_error"] < TOLERANCE
                and result["max_abs_design_times_residual"] < TOLERANCE
            )
            checks.append(result)

    # Rotating both the path endpoints and wavevectors must leave every phase,
    # endpoint field, and analytic path integral unchanged.
    a = rng.normal(size=(32, 3)) * 7000
    b = rng.normal(size=(32, 3)) * 12000
    kv = rng.normal(size=(17, 3)) / 3210
    ph = rng.uniform(0, 2 * np.pi, 17)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rotation = {
        "max_abs_endpoint_field_error": float(np.max(np.abs(
            s34.eval_field(a, kv, ph) - s34.eval_field(a @ Q, kv @ Q, ph)))),
        "max_abs_path_integral_error_km": float(np.max(np.abs(
            s34.integrate_leg(a, b, kv, ph)
            - s34.integrate_leg(a @ Q, b @ Q, kv @ Q, ph)))),
    }
    rotation["pass"] = bool(rotation["max_abs_endpoint_field_error"] < 1e-11
                            and rotation["max_abs_path_integral_error_km"] < 1e-8)
    passed = all(c["pass"] for c in checks) and rotation["pass"]
    out = {
        "step": "step_3_4_projector_controls",
        "status": "PASS" if passed else "FAIL",
        "scope": "Independent numerical checks; no scientific gate or signal model changed",
        "controls": [
            "direct unnormalized-design least squares comparison",
            "orbit/geocentre/global-scale mode null injection",
            "signal-plus-mode injection invariance",
            "simultaneous coordinate and wavevector rotation invariance",
        ],
        "tolerance": TOLERANCE,
        "projector_checks": checks,
        "rotation_control": rotation,
        "provenance": {
            "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "step_3_4_script_sha256": hashlib.sha256(Path(s34.__file__).read_bytes()).hexdigest(),
            "geometry_cache_sha256": s34.sha256(s34.GEOMETRY_NPZ),
        },
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    print(f"Wrote {OUT}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
