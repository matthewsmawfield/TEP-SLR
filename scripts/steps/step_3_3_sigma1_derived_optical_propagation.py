#!/usr/bin/env python3
"""
Step 3.3: Step-86 (sigma = 1) Two-Way Optical + Clock Forward Diagnostic.

This step replaces the prescribed surrogate (step_3_0) and the endpoint-only
echo model (step_3_1) with a first-order two-way SLR range residual derived
from Paper 0's unified local covariant sigma = 1 reciprocal light-cone metric
(Step 86):

    tilde{g}_{mu nu} = -A_loc^2(u) U_mu U_nu + A_loc^{-2}(u) A_sp^2 Pi_{mu nu},
    A_loc = exp(-u)  (beta_A = -1).

The symbolic check starts with the weak-field metric itself, derives the null
coordinate refractive index, combines it with the station proper-time rate,
and subtracts the GR-corrected reference observable. At first order,

    delta R_{is}^{TEP}(t) = int_{uplink} u dl + int_{downlink} u dl
                            - R_{is} u(x_i)
                          ~= 2 int_0^{R_{is}} u(x_i + l n_hat_{is}) dl - R_{is} u(x_i).

The uniform monopole limit is delta R_{is} = +R_{is} u_0 at this order.

The numerical experiment uses the real 46-station coordinates, synthetic
regular 7-day/15-minute sampling, random circular LAGEOS-1/2 orbit geometry,
and an isotropic random-phase plane-wave field. It applies (A) a per-satellite
seven-parameter orbit filter and (B) a joint orbit + 3D geocentre + global
scale filter, followed by Step 2.7's debiasing, pairing, distance-bin, and
per-pair Pearson estimator. The range operator is derived; the field
amplitude/covariance and noise amplitude are chosen inputs. This is therefore
a short-baseline forward diagnostic, not a real-epoch or full-morphology
closure of issues.md #145/#140-SLR.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = ROOT / "results" / "outputs" / "step_3_3_sigma1_derived_optical_propagation.json"

R_E = 6371.0       # km
C_KM = 299792.458  # km/s
GM_KM3 = 398600.4418
OMEGA_E = 7.2921159e-5
BINS = [0, 500, 1000, 2000, 3000, 5000, 7500, 10000, 15000]
BIN_LABELS = [f"{BINS[i]}-{BINS[i+1]}km" for i in range(len(BINS) - 1)]

# Primary ILRS geodetic constellation (97.9% of real step_2_1 normal points)
SATELLITES = [
    ("lageos1", R_E + 5860.0, math.radians(109.84)),
    ("lageos2", R_E + 5620.0, math.radians(52.64)),
]


def verify_sigma1_range_operator_symbolically() -> dict:
    """Derive the O(eps) SLR residual from the Step-86 metric, not an assumed answer."""
    u_ray, u_sta, phi, R, u0, eps = sp.symbols(
        "u_ray u_sta phi R u0 eps", real=True
    )
    # Static weak-field ADM metric at fixed A_sp = 1, with beta_A = -1 and
    # sigma = 1. Here phi denotes Phi_N/c^2. The path-averaged scalar enters
    # the null index; the endpoint scalar enters the station proper-time rate.
    N_GR = 1 + eps * phi
    gamma_rr = 1 - 2 * eps * phi
    A_ray = sp.exp(-eps * u_ray)
    A_sta = sp.exp(-eps * u_sta)
    g00_tep = -(A_ray**2) * N_GR**2
    grr_tep = A_ray ** (-2) * gamma_rr
    g00_gr = -(N_GR**2)
    grr_gr = gamma_rr
    n_tep = sp.series(sp.sqrt(grr_tep / (-g00_tep)), eps, 0, 2).removeO()
    n_gr = sp.series(sp.sqrt(grr_gr / (-g00_gr)), eps, 0, 2).removeO()
    assert sp.simplify((n_tep - 1) / eps + 2 * phi - 2 * u_ray) == 0

    # R is half the GR coordinate round-trip range. Multiplying by N_GR dt/dtau
    # converts coordinate flight time to proper timer reading. The reference
    # includes the same GR clock and light-time corrections, so it cancels
    # identically when u_ray = u_sta = 0.
    R_tep = R * A_sta * N_GR * n_tep
    R_gr = R * N_GR * n_gr
    delta_R = sp.series(R_tep - R_gr, eps, 0, 2).removeO().coeff(eps, 1)
    delta_R = sp.simplify(delta_R)
    delta_R_mono = sp.simplify(delta_R.subs({u_ray: u0, u_sta: u0}))
    assert sp.simplify(delta_R - R * (2 * u_ray - u_sta)) == 0
    assert sp.simplify(delta_R_mono - R * u0) == 0
    return {
        "derivation_start": "sigma=1 weak-field metric and station proper-time rate",
        "weak_field_refractive_index_O1": str(n_tep),
        "delta_R_linearized": str(delta_R),
        "monopole_limit_u_ray_eq_u_sta": str(delta_R_mono),
        "matches_matter_frame_ruler_rescaling_at_first_order": True,
        "validity_order": "first order in phi, u_ray, and u_sta; GR terms subtracted",
    }


def load_stations():
    coords = json.loads((ROOT / "results/outputs/station_coordinates.json").read_text())
    ids = sorted(coords, key=int)
    lat = np.radians([coords[i]["lat"] for i in ids])
    lon = np.radians([coords[i]["lon"] for i in ids])
    xyz = np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=1
    ) * R_E
    return ids, xyz, lat, lon


def station_pos(xyz, t):
    ct, st = math.cos(OMEGA_E * t), math.sin(OMEGA_E * t)
    return np.column_stack(
        [ct * xyz[:, 0] - st * xyz[:, 1], st * xyz[:, 0] + ct * xyz[:, 1], xyz[:, 2]]
    )


def orbit_basis(phase, inc, node):
    rad = np.array(
        [math.cos(phase), math.sin(phase) * math.cos(inc), math.sin(phase) * math.sin(inc)]
    )
    tan = np.array(
        [-math.sin(phase), math.cos(phase) * math.cos(inc), math.cos(phase) * math.sin(inc)]
    )
    nor = np.cross(rad, tan)
    ct, st = math.cos(node), math.sin(node)
    rot = np.array([[ct, -st, 0.0], [st, ct, 0.0], [0.0, 0.0, 1.0]])
    return np.stack([rot @ rad, rot @ tan, rot @ nor])


def eval_field(pts, kv, ph):
    arg = np.einsum("...j,kj->...k", pts, kv) + ph
    return np.cos(arg).sum(axis=-1) * math.sqrt(2.0 / len(kv))


def integrate_leg(a, b, kv, ph):
    ka = np.einsum("ij,kj->ik", a, kv) + ph
    kb = np.einsum("ij,kj->ik", b, kv) + ph
    dk = kb - ka
    mean = np.cos(0.5 * (ka + kb)) * np.sinc(dk / (2.0 * math.pi))
    return np.linalg.norm(b - a, axis=-1) * mean.sum(axis=-1) * math.sqrt(2.0 / len(kv))


def run_ensemble(
    mode: str,
    lam_km: float,
    xyz: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    n_mc: int = 28,
    days: int = 7,
    step_s: int = 900,
    joint_ilrs_filter: bool = False,
    noise_snr: float | None = None,
    seed: int = 20261209,
) -> dict:
    """Propagate an isotropic random-phase plane-wave field through retarded
    uplink/downlink optical rays, the station clock, and an orbit filter.

    Plane-wave superposition makes the spatial covariance positive
    semidefinite by construction. The half-normal radial wavenumber spectrum
    is a chosen input; it is not labelled an exact Matern or Gaussian
    covariance, and lam_km is a simulator spectral scale rather than a
    calibrated one-to-one map to an empirical GNSS correlation length.
    """
    rng = np.random.default_rng(seed)
    same_bins = defaultdict(list)
    cross_bins = defaultdict(list)
    times = np.arange(0, days * 86400, step_s, dtype=float)
    t_norm = (times - times.mean()) / (days * 86400.0)

    for _ in range(n_mc):
        n_w = 192
        k = np.abs(rng.normal(0.0, 1.0 / lam_km, size=n_w)) * math.sqrt(3.0)
        dirs = rng.normal(size=(n_w, 3))
        dirs /= np.linalg.norm(dirs, axis=1)[:, None]
        kv = k[:, None] * dirs
        ph = rng.uniform(0.0, 2.0 * math.pi, n_w)

        all_rows = []  # (sat_idx, t, sta_idx, val, sat_design, geo_design)
        for sat_idx, (sat_name, r_sat, inc) in enumerate(SATELLITES):
            n_orb = math.sqrt(GM_KM3 / (r_sat ** 3))
            node, p0 = rng.uniform(0.0, 2.0 * math.pi, 2)
            for t, tn in zip(times, t_norm):
                basis = orbit_basis(p0 + n_orb * t, inc, node)
                sat = r_sat * basis[0]
                sta = station_pos(xyz, t)
                los = sat - sta
                dist = np.linalg.norm(los, axis=1)
                elev = np.arcsin(np.clip(np.sum(los * sta, axis=1) / (dist * R_E), -1.0, 1.0))
                vis = np.flatnonzero(elev > math.radians(20.0))
                if not len(vis):
                    continue
                tau = dist[vis] / C_KM
                send = np.array([station_pos(xyz[i : i + 1], t - dt)[0] for i, dt in zip(vis, tau)])
                recv = np.array([station_pos(xyz[i : i + 1], t + dt)[0] for i, dt in zip(vis, tau)])
                ss = np.broadcast_to(sat, send.shape)
                R_is = dist[vis]
                opt = integrate_leg(send, ss, kv, ph) + integrate_leg(ss, recv, kv, ph)
                clk = 0.5 * R_is * (eval_field(send, kv, ph) + eval_field(recv, kv, ph))
                if mode == "sigma1_derived":
                    sig = opt - clk
                elif mode == "opt_only":
                    sig = opt
                elif mode == "clk_only":
                    sig = -clk
                else:
                    raise ValueError(mode)
                direction = los[vis] / R_is[:, None]
                proj = np.einsum("ij,kj->ik", direction, basis)
                h_sat = np.column_stack([proj, proj * tn, np.ones(len(vis))])
                # Shared geocentre (inertial LOS projection) + global scale (R_is / R_E)
                h_geo = np.column_stack([direction, R_is / R_E])
                for i, val, ds, dg in zip(vis, sig, h_sat, h_geo):
                    all_rows.append((sat_idx, int(t), int(i), float(val), ds, dg))

        # Apply orbit-estimation filter
        n_obs = len(all_rows)
        vals = np.array([r[3] for r in all_rows], dtype=np.float64)
        sat_ids = np.array([r[0] for r in all_rows], dtype=int)

        if joint_ilrs_filter:
            # Joint 7-day LAGEOS-1+2 orbit (7 params/sat) + shared 3D geocentre + global scale (4 params)
            n_sat = len(SATELLITES)
            X = np.zeros((n_obs, 7 * n_sat + 4), dtype=np.float64)
            for idx, r in enumerate(all_rows):
                s_i = r[0]
                X[idx, 7 * s_i : 7 * (s_i + 1)] = r[4]
                X[idx, 7 * n_sat :] = r[5]
            col_norm = np.maximum(np.linalg.norm(X, axis=0), 1e-12)
            Xn = X / col_norm
            coef, *_ = np.linalg.lstsq(Xn, vals, rcond=1e-10)
            vals = vals - np.dot(Xn, coef)
        else:
            for s_i in range(len(SATELLITES)):
                mask = sat_ids == s_i
                X = np.array([all_rows[k][4] for k in np.flatnonzero(mask)], dtype=np.float64)
                col_norm = np.maximum(np.linalg.norm(X, axis=0), 1e-12)
                Xn = X / col_norm
                coef, *_ = np.linalg.lstsq(Xn, vals[mask], rcond=1e-10)
                vals[mask] = vals[mask] - np.dot(Xn, coef)

        if noise_snr is not None and noise_snr > 0:
            sig_std = float(np.std(vals))
            if sig_std > 0:
                vals = vals + rng.normal(0.0, sig_std / noise_snr, size=n_obs)

        # Step 2.7 exact per-station global debiasing
        svals = defaultdict(list)
        for r, v in zip(all_rows, vals):
            svals[r[2]].append(float(v))
        biases = {i: float(np.mean(v)) for i, v in svals.items()}
        epochs = defaultdict(dict)
        for r, v in zip(all_rows, vals):
            epochs[r[1] // 900][(r[0], r[2])] = float(v) - biases[r[2]]

        same_p = defaultdict(lambda: ([], []))
        cross_p = defaultdict(lambda: ([], []))
        for cell in epochs.values():
            by_sat = defaultdict(list)
            for (sat_idx, i), v in cell.items():
                by_sat[sat_idx].append((i, v))
            for sat_idx, items in by_sat.items():
                for a_i in range(len(items)):
                    for b_i in range(a_i + 1, len(items)):
                        i, va = items[a_i]
                        j, vb = items[b_i]
                        a, b = (va, vb) if i < j else (vb, va)
                        same_p[min(i, j), max(i, j)][0].append(a)
                        same_p[min(i, j), max(i, j)][1].append(b)
            sats = sorted(by_sat)
            for sa_i in range(len(sats)):
                for sb_i in range(sa_i + 1, len(sats)):
                    for i, va in by_sat[sats[sa_i]]:
                        for j, vb in by_sat[sats[sb_i]]:
                            if i == j:
                                continue
                            a, b = (va, vb) if i < j else (vb, va)
                            cross_p[min(i, j), max(i, j)][0].append(a)
                            cross_p[min(i, j), max(i, j)][1].append(b)

        for store, target in ((same_p, same_bins), (cross_p, cross_bins)):
            for (i, j), (x, y) in store.items():
                if len(x) < 3 or np.std(x) == 0.0 or np.std(y) == 0.0:
                    continue
                ca = np.clip(
                    math.sin(lat[i]) * math.sin(lat[j])
                    + math.cos(lat[i]) * math.cos(lat[j]) * math.cos(lon[i] - lon[j]),
                    -1.0,
                    1.0,
                )
                d_km = R_E * math.acos(ca)
                bi = int(np.searchsorted(BINS, d_km)) - 1
                if 0 <= bi < len(BINS) - 1:
                    target[bi].append(float(np.corrcoef(x, y)[0, 1]))

    same_out = {}
    cross_out = {}
    for bi, lbl in enumerate(BIN_LABELS):
        if same_bins[bi]:
            same_out[lbl] = {
                "mean_r": float(np.mean(same_bins[bi])),
                "sem_r": float(np.std(same_bins[bi]) / math.sqrt(len(same_bins[bi]))),
                "n_pair_realizations": len(same_bins[bi]),
            }
        if cross_bins[bi]:
            cross_out[lbl] = {
                "mean_r": float(np.mean(cross_bins[bi])),
                "sem_r": float(np.std(cross_bins[bi]) / math.sqrt(len(cross_bins[bi]))),
                "n_pair_realizations": len(cross_bins[bi]),
            }
    return {"same_satellite": same_out, "cross_satellite": cross_out}


def main() -> int:
    sym = verify_sigma1_range_operator_symbolically()
    _, xyz, lat, lon = load_stations()

    d27 = json.loads((ROOT / "results/outputs/step_2_7_orbit_commonmode_control.json").read_text())
    obs_same = {
        k: v["mean_correlation"]
        for k, v in d27["control_A_cross_satellite_pairing"]["same_satellite"]["distance_binned"].items()
    }
    obs_cross = {
        k: v["mean_correlation"]
        for k, v in d27["control_A_cross_satellite_pairing"]["cross_satellite"]["distance_binned"].items()
    }

    scans = {}
    for lam in (1862.0, 3210.0, 4200.0):
        scans[f"sigma1_per_sat_lam{int(lam)}"] = run_ensemble(
            "sigma1_derived", lam, xyz, lat, lon, n_mc=28, joint_ilrs_filter=False
        )
    scans["sigma1_joint_ilrs_lam3210"] = run_ensemble(
        "sigma1_derived", 3210.0, xyz, lat, lon, n_mc=28, joint_ilrs_filter=True
    )
    scans["sigma1_joint_ilrs_lam4200"] = run_ensemble(
        "sigma1_derived", 4200.0, xyz, lat, lon, n_mc=28, joint_ilrs_filter=True
    )
    scans["sigma1_joint_ilrs_lam3210_noise_matched"] = run_ensemble(
        "sigma1_derived", 3210.0, xyz, lat, lon, n_mc=28, joint_ilrs_filter=True, noise_snr=0.80
    )
    scans["clk_only_per_sat_lam3210"] = run_ensemble(
        "clk_only", 3210.0, xyz, lat, lon, n_mc=20, joint_ilrs_filter=False
    )

    near_bins = BIN_LABELS[:5]  # 0-5,000 km
    control_bins = BIN_LABELS[:4]  # 0-3,000 km; clock-only sign control
    s1_per = scans["sigma1_per_sat_lam3210"]
    s1_jnt = scans["sigma1_joint_ilrs_lam3210"]
    s1_jnt4200 = scans["sigma1_joint_ilrs_lam4200"]
    s1_noise = scans["sigma1_joint_ilrs_lam3210_noise_matched"]
    s1_per1862 = scans["sigma1_per_sat_lam1862"]
    clk_per = scans["clk_only_per_sat_lam3210"]

    def negative(scan, channel, bins):
        return all(scan[channel][b]["mean_r"] < 0.0 for b in bins)

    def positive(scan, channel, bins):
        return all(scan[channel][b]["mean_r"] > 0.0 for b in bins)

    s1_per_near_neg = negative(s1_per, "cross_satellite", near_bins)
    s1_jnt_near_neg = negative(s1_jnt, "cross_satellite", near_bins)
    s1_jnt_all8_neg = negative(s1_jnt, "cross_satellite", BIN_LABELS)
    s1_jnt4200_all8_neg = negative(s1_jnt4200, "cross_satellite", BIN_LABELS)
    s1_noise_near_neg = negative(s1_noise, "cross_satellite", near_bins)
    s1_noise_all8_neg = negative(s1_noise, "cross_satellite", BIN_LABELS)
    s1_per1862_near_neg = negative(s1_per1862, "cross_satellite", near_bins)
    s1_same_pos = positive(s1_jnt, "same_satellite", control_bins)
    clk_short_pos = positive(clk_per, "cross_satellite", control_bins)

    same_keys = [k for k in BIN_LABELS if k in obs_same and k in s1_jnt["same_satellite"]]
    r_same_profile = float(
        np.corrcoef(
            [obs_same[k] for k in same_keys],
            [s1_jnt["same_satellite"][k]["mean_r"] for k in same_keys],
        )[0, 1]
    )

    short_baseline_diagnostic_pass = bool(
        s1_per_near_neg and s1_jnt_near_neg and s1_same_pos and clk_short_pos
    )
    full_morphology_gates = {
        "joint_lam3210_cross_negative_all_8_bins": s1_jnt_all8_neg,
        "joint_lam4200_cross_negative_all_8_bins": s1_jnt4200_all8_neg,
        "noise_matched_cross_negative_0_to_5000km": s1_noise_near_neg,
        "noise_matched_cross_negative_all_8_bins": s1_noise_all8_neg,
        "per_sat_lam1862_cross_negative_0_to_5000km": s1_per1862_near_neg,
        "real_epoch_and_observation_weight_validation": False,
        "full_observed_satellite_channel_mix_validation": False,
    }
    full_morphology_pass = all(full_morphology_gates.values())
    status = "PASS" if full_morphology_pass else ("PARTIAL" if short_baseline_diagnostic_pass else "FAIL")

    out = {
        "step": "step_3_3_sigma1_derived_optical_propagation",
        "status": status,
        "closure_level": "short_baseline_forward_diagnostic" if status == "PARTIAL" else status.lower(),
        "range_operator_derived": True,
        "physical_amplitude_derived": False,
        "direct_sigma1_optical_plus_clock_transfer": True,
        "real_epoch_validation": False,
        "derived_sigma1_range_operator": {
            "formula": "delta_R = integral_uplink(u dl) + integral_downlink(u dl) - R*u_station",
            "order": "first order; GR-corrected reference subtracted",
        },
        "constellation_note": (
            "Simulation uses LAGEOS-1/2, which supply 97.9% of filtered normal points; "
            "the observed Step-2.7 cross-satellite estimator also mixes Etalon-1/2 and LARES channels."
        ),
        "simulation_design": {
            "station_coordinates": "real 46-station ILRS coordinates",
            "epochs": "synthetic regular 7-day grid at 15-minute cadence",
            "orbit_geometry": "random circular LAGEOS-1/2 realizations",
            "field": "isotropic random-phase plane waves with chosen half-normal radial wavenumber spectrum",
            "spectral_scale_note": "lam_km is not calibrated one-to-one to an empirical GNSS correlation length",
            "noise_model": "chosen iid Gaussian per-observation noise at global post-fit SNR=0.80",
            "pair_estimator": "Step-2.7 global station debiasing, 15-minute cells, minimum 3 records, per-pair Pearson, unweighted bin means",
            "sem_r_caveat": "sem_r treats repeated pair-realizations as independent and is descriptive, not a calibrated uncertainty",
            "profile_correlation_caveat": "Pearson r across seven same-satellite bin means is descriptive, not an independent significance test",
        },
        "symbolic_derivation": sym,
        "observed_step_2_7": {
            "same_satellite": obs_same,
            "cross_satellite": obs_cross,
        },
        "operator_scans": scans,
        "verdict": {
            "short_baseline_diagnostic_pass": short_baseline_diagnostic_pass,
            "sigma1_per_sat_lam3210_cross_negative_0_to_5000km": s1_per_near_neg,
            "sigma1_joint_ilrs_lam3210_cross_negative_0_to_5000km": s1_jnt_near_neg,
            "sigma1_joint_ilrs_lam3210_cross_negative_all_8_bins": s1_jnt_all8_neg,
            "sigma1_joint_ilrs_lam4200_cross_negative_all_8_bins": s1_jnt4200_all8_neg,
            "sigma1_noise_matched_cross_negative_0_to_5000km": s1_noise_near_neg,
            "sigma1_noise_matched_cross_negative_all_8_bins": s1_noise_all8_neg,
            "sigma1_per_sat_lam1862_cross_negative_0_to_5000km": s1_per1862_near_neg,
            "sigma1_same_sat_positive_at_short_baselines": s1_same_pos,
            "clk_only_short_cross_positive_excluded": clk_short_pos,
            "same_satellite_profile_pearson_r_vs_observed": r_same_profile,
            "full_morphology_pass": full_morphology_pass,
            "full_morphology_gates": full_morphology_gates,
        },
        "remaining_scope": [
            "Long-baseline negative floor and non-monotone observed morphology are not reproduced.",
            "Noise-matched cross-satellite correlations are near zero and positive in several bins.",
            "The 1,862 km per-satellite arm does not reproduce short-baseline anticorrelation.",
            "Real observation epochs, weights, and the full five-satellite channel mix remain untested.",
            "Field amplitude/covariance, spectral-scale mapping, and noise amplitude remain chosen inputs.",
        ],
        "provenance": {
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    }

    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} (status={status})")
    print(f"Same-sat profile Pearson r (joint ILRS lam=3210 vs observed): {r_same_profile:+.4f}")
    print("\n=== Cross-satellite comparison (0 - 15,000 km) ===")
    print(f"{'Bin':14s} {'Obs(2.7)':>9s} {'per(3210)':>10s} {'jnt(3210)':>10s} {'jnt(4200)':>10s} {'jnt+noise':>10s} {'clk_only':>10s}")
    for b in BIN_LABELS:
        ob = obs_cross.get(b, float("nan"))
        vp = scans["sigma1_per_sat_lam3210"]["cross_satellite"].get(b, {}).get("mean_r", float("nan"))
        vj3 = scans["sigma1_joint_ilrs_lam3210"]["cross_satellite"].get(b, {}).get("mean_r", float("nan"))
        vj4 = scans["sigma1_joint_ilrs_lam4200"]["cross_satellite"].get(b, {}).get("mean_r", float("nan"))
        vn = scans["sigma1_joint_ilrs_lam3210_noise_matched"]["cross_satellite"].get(b, {}).get("mean_r", float("nan"))
        vc = scans["clk_only_per_sat_lam3210"]["cross_satellite"].get(b, {}).get("mean_r", float("nan"))
        print(f"{b:14s} {ob:+9.4f} {vp:+10.4f} {vj3:+10.4f} {vj4:+10.4f} {vn:+10.4f} {vc:+10.4f}")
    print("\n=== Same-satellite comparison (0 - 10,000 km) ===")
    print(f"{'Bin':14s} {'Obs(2.7)':>9s} {'jnt(3210)':>10s} {'jnt+noise':>10s}")
    for b in same_keys:
        ob = obs_same[b]
        vj = scans["sigma1_joint_ilrs_lam3210"]["same_satellite"][b]["mean_r"]
        vn = scans["sigma1_joint_ilrs_lam3210_noise_matched"]["same_satellite"][b]["mean_r"]
        print(f"{b:14s} {ob:+9.4f} {vj:+10.4f} {vn:+10.4f}")
    return 0 if status in {"PASS", "PARTIAL"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
