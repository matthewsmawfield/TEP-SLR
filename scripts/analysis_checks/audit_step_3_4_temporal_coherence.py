#!/usr/bin/env python3
"""Independent audit: Step 3.3 regenerates its field every 7 days; Step 3.4
initially held one field static for ten years. Replay both temporal assumptions
on the identical real observation mask without changing scales or estimator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT / "scripts" / "steps"))
import step_3_4_real_epoch_optical_propagation as s34  # noqa: E402

OUT = ROOT / "results" / "outputs" / "step_3_4_temporal_coherence_audit.json"


def weekly_components(g, lam: float, realization: int):
    """Independent random-phase field in each Saturday-aligned 7-day block."""
    opt = np.empty(len(g["block"]), dtype=np.float64)
    clk = np.empty_like(opt)
    blocks = g["block"]
    edges = np.flatnonzero(np.r_[True, blocks[1:] != blocks[:-1], True])
    for block_number, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        # Same draw at every lambda gives paired spectral sensitivity arms.
        rng = np.random.default_rng(s34.BASE_SEED + realization * 1000003 + block_number)
        radial = np.abs(rng.normal(0.0, 1.0, size=s34.N_MODES)) * math.sqrt(3) / lam
        dirs = rng.normal(size=(s34.N_MODES, 3))
        dirs /= np.linalg.norm(dirs, axis=1)[:, None]
        kv, ph = radial[:, None] * dirs, rng.uniform(0, 2 * np.pi, s34.N_MODES)
        a, b = int(a), int(b)
        send, sat, recv = g["send_km"][a:b], g["sat_km"][a:b], g["recv_km"][a:b]
        R = g["range_km"][a:b]
        opt[a:b] = s34.integrate_leg(send, sat, kv, ph) + s34.integrate_leg(sat, recv, kv, ph)
        clk[a:b] = 0.5 * R * (s34.eval_field(send, kv, ph) + s34.eval_field(recv, kv, ph))
    return opt, clk


def mean_profile(scan, channel="cross_satellite"):
    return {b: scan[channel][b]["mean_r"] for b in s34.BIN_LABELS if b in scan[channel]}


def negative(scan, labels):
    return all(b in scan["cross_satellite"] and scan["cross_satellite"][b]["mean_r"] < 0 for b in labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-mc", type=int, default=2)
    ap.add_argument("--output", default=str(OUT))
    args = ap.parse_args()
    g = s34.load_geometry()
    estimator = s34.CanonicalEstimator(g)
    joint = s34.JointFilter(g, joint=True)
    per_sat = s34.JointFilter(g, joint=False)
    names = ["weekly_unfiltered_lam3210", "weekly_per_sat_lam3210"]
    names += [f"weekly_joint_lam{lam}" for lam in (1862, 3210, 4200)]
    names += ["weekly_joint_lam3210_fixed_snr0p8", "weekly_clock_only_joint_lam3210"]
    profiles = {name: [] for name in names}
    for realization in range(args.n_mc):
        primary = None
        for lam in (1862, 3210, 4200):
            opt, clk = weekly_components(g, float(lam), realization)
            filtered = joint.apply(opt - clk)
            profiles[f"weekly_joint_lam{lam}"].append(estimator.evaluate(filtered))
            if lam == 3210:
                primary = filtered
                profiles["weekly_unfiltered_lam3210"].append(estimator.evaluate(opt - clk))
                profiles["weekly_per_sat_lam3210"].append(estimator.evaluate(per_sat.apply(opt - clk)))
                profiles["weekly_clock_only_joint_lam3210"].append(estimator.evaluate(joint.apply(-clk)))
        rng = np.random.default_rng(s34.BASE_SEED + 900000 + realization)
        noise = rng.normal(0, np.std(primary) / s34.NOISE_SNR, len(primary))
        profiles["weekly_joint_lam3210_fixed_snr0p8"].append(estimator.evaluate(primary + noise))
        s34.log(f"Weekly temporal-audit realization {realization + 1}/{args.n_mc}")

    scans = {name: s34.summarize_profiles(values, estimator) for name, values in profiles.items()}
    primary = scans["weekly_joint_lam3210"]
    noise = scans["weekly_joint_lam3210_fixed_snr0p8"]
    obs = estimator.observed["cross_satellite"]
    profile = mean_profile(noise)
    common = [b for b in s34.BIN_LABELS if b in profile and b in obs]
    diff = np.asarray([profile[b] - obs[b]["mean_correlation"] for b in common])
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    max_abs = float(np.max(np.abs(diff)))
    non_monotone = bool(
        abs(mean_profile(primary)[s34.BIN_LABELS[2]]) < abs(mean_profile(primary)[s34.BIN_LABELS[1]])
        and abs(mean_profile(primary)[s34.BIN_LABELS[2]]) < abs(mean_profile(primary)[s34.BIN_LABELS[3]]))
    gates = {
        "weekly_lam3210_cross_negative_0_to_5000km": negative(primary, s34.BIN_LABELS[:5]),
        "weekly_lam3210_cross_negative_all_8_bins": negative(primary, s34.BIN_LABELS),
        "weekly_lam4200_cross_negative_all_8_bins": negative(scans["weekly_joint_lam4200"], s34.BIN_LABELS),
        "weekly_lam1862_cross_negative_0_to_5000km": negative(scans["weekly_joint_lam1862"], s34.BIN_LABELS[:5]),
        "weekly_fixed_snr_cross_negative_0_to_5000km": negative(noise, s34.BIN_LABELS[:5]),
        "weekly_fixed_snr_cross_negative_all_8_bins": negative(noise, s34.BIN_LABELS),
        "weekly_observed_non_monotone_dip_reproduced": non_monotone,
        "weekly_fixed_snr_amplitude_agreement": bool(rmse <= s34.AMPLITUDE_RMSE_TOLERANCE and max_abs <= s34.AMPLITUDE_MAX_ABS_TOLERANCE),
    }
    decade = json.loads((s34.OUT_JSON).read_text())
    out = {
        "step": "step_3_4_temporal_coherence_audit",
        "status": "DIAGNOSTIC",
        "n_monte_carlo": args.n_mc,
        "reason": "Step 3.3 redraws its random field for every 7-day realization; the initial Step 3.4 replay held one field static for ten years.",
        "temporal_assumptions": {
            "weekly": "independent 192-mode random-phase field in each of 516 Saturday-aligned 7-day blocks; exact synthetic temporal-regeneration analogue, not a derived physical coherence time",
            "decade_static": "one field over the full 2016-2025 record; previous Step 3.4 assumption retained for comparison",
        },
        "unchanged": "actual epochs, geometry, 192 modes, spectral scales, estimator, filters, noise SNR, amplitude tolerances",
        "observed_same_mask": estimator.observed,
        "weekly_scans": scans,
        "weekly_gates": gates,
        "weekly_fixed_snr_profile_rmse": rmse,
        "weekly_fixed_snr_profile_max_abs_difference": max_abs,
        "all_weekly_morphology_gates_pass": all(gates.values()),
        "decade_static_reference": {
            "artifact": str(s34.OUT_JSON),
            "status": decade["status"],
            "primary_cross": mean_profile(decade["operator_scans"]["joint_lam3210"]),
        },
        "provenance": {
            "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "step_3_4_script_sha256_at_audit": hashlib.sha256(Path(s34.__file__).read_bytes()).hexdigest(),
            "geometry_cache_sha256": s34.sha256(s34.GEOMETRY_NPZ),
        },
    }
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n")
    print(f"{'Bin':14s} {'Observed':>10s} {'Weekly':>10s} {'Unfiltered':>12s} {'PerSat':>10s} {'Decade':>10s}")
    for b in s34.BIN_LABELS:
        ob = obs.get(b, {}).get("mean_correlation", float("nan"))
        w = primary["cross_satellite"].get(b, {}).get("mean_r", float("nan"))
        u = scans["weekly_unfiltered_lam3210"]["cross_satellite"].get(b, {}).get("mean_r", float("nan"))
        p = scans["weekly_per_sat_lam3210"]["cross_satellite"].get(b, {}).get("mean_r", float("nan"))
        d = decade["operator_scans"]["joint_lam3210"]["cross_satellite"].get(b, {}).get("mean_r", float("nan"))
        print(f"{b:14s} {ob:+10.4f} {w:+10.4f} {u:+12.4f} {p:+10.4f} {d:+10.4f}")
    print(json.dumps(gates, indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
