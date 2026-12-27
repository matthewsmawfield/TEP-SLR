#!/usr/bin/env python3
"""Small-unit verification for Step 3.5 numerical operators.

This check does not replace the full real-epoch Monte Carlo.  It verifies the
joint ridge algebra, temporal-mode normalization/static-mode bookkeeping, and
the first-order light-time phase bound on controlled toy inputs.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT / "scripts" / "steps"))

import step_3_5_time_dependent_two_branch_validation as s35  # noqa: E402

OUT = ROOT / "results" / "outputs" / "step_3_5_unit_verification.json"


def toy_geometry(n=240, seed=11):
    rng = np.random.default_rng(seed)
    station = np.repeat(np.arange(8), n // 8).astype(np.int32)
    sat_idx = (np.arange(n) % 2).astype(np.int8)
    # Seven orbit columns per satellite plus four shared columns, all O(1).
    direction = rng.normal(size=(n, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    h_geo = np.column_stack((direction, rng.uniform(0.8, 1.4, n))).astype(np.float32)
    basis = rng.normal(size=(n, 3))
    tn = np.linspace(-0.5, 0.5, n)
    h_sat = np.column_stack((basis, basis * tn[:, None], np.ones(n))).astype(np.float32)
    return {
        "block": np.zeros(n, dtype=np.int32),
        "station": station,
        "sat_idx": sat_idx,
        "h_sat": h_sat,
        "h_geo": h_geo,
    }


def verify_ridge():
    g = toy_geometry()
    alpha = 9.0
    flt = s35.JointRidgeRangeBiasFilter(g, alpha)
    rng = np.random.default_rng(19)
    # Construct a known signal in the station-bias subspace plus a component
    # orthogonal to the complete design.
    idx, q, r, gram = flt.entries[0]
    btrue = rng.normal(0.0, 2.5e-5, r.shape[1])
    y_bias = r @ btrue
    orth = rng.normal(size=len(idx))
    # Remove nuisance and bias components from the stochastic control.
    z = orth - q @ (q.T @ orth)
    if r.shape[1]:
        z = z - r @ np.linalg.lstsq(r.T @ r, r.T @ z, rcond=None)[0]
    z *= 5e-5 / np.std(z)
    y = y_bias + z
    out = flt.apply(y)
    max_nuisance = float(np.max(np.abs(q.T @ out))) if q.shape[1] else 0.0
    # Compare alpha=0 (unpenalized joint bias estimation) with alpha=9 in the
    # same orthogonalized system.  The penalized fitted bias contraction must
    # have smaller RMS on this controlled toy input.
    flt0 = s35.JointRidgeRangeBiasFilter(g, 0.0)
    out0 = flt0.apply(y)
    rms0 = float(np.sqrt(np.mean((y - out0) ** 2)))
    rms9 = float(np.sqrt(np.mean((y - out) ** 2)))
    return {
        "max_residual_projection_on_unpenalized_nuisance": max_nuisance,
        "unpenalized_fitted_component_rms_mm": 1.0e6 * rms0,
        "ridge_fitted_component_rms_mm": 1.0e6 * rms9,
        "nuisance_orthogonal_pass": bool(max_nuisance < 1e-9),
        "ridge_shrinks_bias_fit_pass": bool(rms9 < rms0),
        "filter_metadata": flt.shrinkage_summary,
    }


def verify_modes():
    n_modes = 192
    kv, om, ph, freq = s35.draw_spacetime_modes(
        3210.0, 0, "earth", n_modes, static_earth_fraction=0.5)
    n_static = int(np.sum(om == 0.0))
    rng = np.random.default_rng(23)
    pts = rng.normal(scale=5000.0, size=(512, 3))
    t = np.zeros(512)
    vals = s35.eval_field_t(pts, kv, om, ph, t)
    var = float(np.var(vals))
    finite = bool(np.all(np.isfinite(vals)))
    band = freq[freq > 0]
    return {
        "n_modes": n_modes,
        "n_static_earth_modes_at_fraction_0p5": n_static,
        "static_fraction_pass": bool(n_static == n_modes // 2),
        "finite_frequency_min_hz": float(np.min(band)),
        "finite_frequency_max_hz": float(np.max(band)),
        "finite_frequency_band_pass": bool(np.min(band) >= 10e-6 and np.max(band) <= 500e-6),
        "zero_lag_variance": var,
        "zero_lag_variance_reasonable_pass": bool(0.7 < var < 1.3),
        "finite_pass": finite,
    }


def main():
    ridge = verify_ridge()
    modes = verify_modes()
    max_phase = 2.0 * np.pi * 500e-6 * 2.0 * 14000.0 / 299792.458
    gates = {
        **{k: v for k, v in ridge.items() if k.endswith("_pass")},
        **{k: v for k, v in modes.items() if k.endswith("_pass")},
        "within_light_time_phase_below_0p001_rad": bool(max_phase < 1e-3),
    }
    out = {
        "step": "step_3_5_unit_verification",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if all(gates.values()) else "FAIL",
        "ridge_algebra": ridge,
        "temporal_modes": modes,
        "max_roundtrip_phase_radians_at_500uHz_14000km": float(max_phase),
        "gates": gates,
        "provenance": {
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "step_3_5_script_sha256": hashlib.sha256(Path(s35.__file__).read_bytes()).hexdigest(),
        },
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
