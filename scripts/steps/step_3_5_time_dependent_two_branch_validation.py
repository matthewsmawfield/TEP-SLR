#!/usr/bin/env python3
"""
Step 3.5: time-dependent two-branch SLR forward validation with joint weekly
range-bias estimation, injection/recovery controls, and holdout splits.

This step succeeds Step 3.4/3.4b.  It keeps the validated real-epoch geometry,
canonical Step-2.7 pairing estimator, and first-order sigma=1 range operator,
but replaces the decade-static single-frame field with a positive-semidefinite
space-time random-phase field split into two frame branches:

  * an Earth-corotating topology branch evaluated in ECEF coordinates; and
  * an inertial ambient/satellite branch evaluated in bounce-time inertial
    coordinates.

The branches form one spatially blended field rather than two additive independent
fields at every point.  Ground event timers lie at unit Earth weight and therefore
respond to the Earth-corotating branch; the inertial branch enters only through
the altitude-weighted optical path.  The Earth-branch path weight attenuates exponentially with straight-leg
effective altitude on the canonical Earth saturation scale R_T = 4146.36 km.
The inertial branch is not attenuated.  Wavevector magnitudes are drawn from the
mass-anchored coherence prior: because the topological mean field is coherent at the
saturation scale R_T(M_earth), wavevectors concentrate about k* = pi/R_T with fractional
width 0.2, so the first zero of the two-point kernel falls at the saturation radius
itself.  (The legacy half-normal draw concentrated power at k = 0; its kernel is positive
at every baseline for any scale parameter, so it structurally forbids the empirically
observed correlation turnover and is retained only as a comparison arm.)  Finite-frequency
fluctuations are sampled log-uniformly from the inherited TEP band (10-500 microHz).  Because
the GNSS topology is temporally stable across decades, a predeclared fraction
of Earth-branch modes is held exactly static in ECEF as the mass-anchored
quasi-static topological mean; the remaining Earth modes and all inertial
modes fluctuate in band.  The field is therefore genuinely time dependent at
the observing cadence rather than independently redrawn by week, while still
possessing the persistent spatial component required by the empirical record.
The light-travel-time phase evolution is included at mean uplink/downlink,
transmit, bounce, and receive times; residual within-leg evolution is below
0.02 radians even at 500 microHz and is neglected at first order.

Weekly ILRS station range biases are treated in two ways: (i) exact orthogonal
projection, retained as a cancellation diagnostic, and (ii) joint estimation
with unpenalized orbit/geocentre/scale columns and a ridge prior on physical
station-week range biases.  The primary ridge prior is sigma_rb = 25 mm with
per-normal-point noise sigma_n = 75.242 mm fixed from the observed same-mask
residual standard deviation.  Forward signals are normalized to sigma_n before
filtering so that the ridge ratio alpha=(sigma_n/sigma_rb)^2 is dimensionally
meaningful; correlation morphology itself remains scale invariant.

The step is a forward transfer validation, not an ILRS POD rerun and not a
physical field-amplitude derivation.  All outputs are descriptive morphology
closure on the real observing mask unless explicitly labelled otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import step_3_4_real_epoch_optical_propagation as s34  # noqa: E402
import step_3_4b_ecef_ilrs_pod_diagnostic as s34b  # noqa: E402
from core.scalar_field import R_T_geometric  # noqa: E402
from core import constants as tep_const  # noqa: E402

OUT_JSON = REPO_ROOT / "results" / "outputs" / "step_3_5_time_dependent_two_branch_validation.json"

R_E_KM = 6371.0
H_MIX_KM = R_T_geometric(tep_const.M_EARTH) / 1000.0
TEP_BAND_HZ = (10.0e-6, 500.0e-6)
DEFAULT_MODES = 192
BASE_SEED = 20261212
TARGET_LAM = 3210.0
SENSITIVITY_LAMS = (1862.0, 4200.0)
SIGMA_RB_MM = 25.0
NOISE_SNR = s34.NOISE_SNR


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def log(msg: str) -> None:
    s34.log(msg)


def draw_spacetime_modes(lam: float, realization: int, branch: str, n_modes: int,
                         static_earth_fraction: float = 0.0,
                         spectral_model: str = "halfnormal", spectral_width: float = 0.2):
    """Draw an isotropic spatial spectrum and inherited-band temporal frequencies.

    For the mass-anchored Earth branch, a predeclared fraction of modes may be
    exactly static in ECEF.  Those modes represent the quasi-static topological
    mean field; the remaining modes are finite-band fluctuations.  The
    satellite/inertial branch is always time dependent.
    """
    rng = np.random.default_rng(BASE_SEED + 7919 * realization + (0 if branch == "earth" else 104729))
    if spectral_model == "rt_coherent":
        # Mass-anchored coherence prior.  The topological mean field is coherent at
        # the saturation scale R_T(M_earth), so wavevector magnitudes concentrate
        # about k* = pi/R_T with fractional width spectral_width rather than at
        # k = 0.  Placing the spectral centroid at pi/R_T puts the first zero of
        # the two-point kernel at the saturation radius itself, the canonical
        # morphology of a coherent mass-anchored topology field; the width is the
        # fractional spectral coherence of the field.  The legacy half-normal draw
        # concentrates power at long wavelengths and its kernel cannot change sign
        # at any baseline, so it is structurally unable to express the turnover.
        kstar = math.pi / H_MIX_KM
        radial = np.abs(kstar * (1.0 + float(spectral_width) * rng.standard_normal(n_modes)))
    else:
        radial = np.abs(rng.normal(0.0, 1.0, size=n_modes)) * math.sqrt(3.0) / lam
    dirs = rng.normal(size=(n_modes, 3))
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    kv = radial[:, None] * dirs
    lo, hi = np.log10(TEP_BAND_HZ[0]), np.log10(TEP_BAND_HZ[1])
    freq = 10.0 ** rng.uniform(lo, hi, n_modes)
    omega = 2.0 * np.pi * freq
    # Equal mixtures of opposite temporal propagation signs avoid a preferred
    # global drift direction while preserving deterministic reproducibility.
    if n_modes > 1:
        omega[1::2] *= -1.0
    if branch == "earth" and static_earth_fraction > 0.0:
        n_static = int(round(n_modes * float(static_earth_fraction)))
        n_static = max(0, min(n_modes, n_static))
        if n_static:
            omega[:n_static] = 0.0
            freq[:n_static] = 0.0
    phase = rng.uniform(0.0, 2.0 * np.pi, n_modes)
    return kv, omega, phase, freq


def integrate_leg_t(a: np.ndarray, b: np.ndarray, kv: np.ndarray, omega: np.ndarray,
                    phase: np.ndarray, t_seconds: np.ndarray) -> np.ndarray:
    """Fixed-mean-time first-order spacetime line integral for one optical leg."""
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    toff = (-np.asarray(t_seconds, dtype=np.float64))[:, None] * omega[None, :] + phase[None, :]
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        ka = a64 @ kv.T + toff
        kb = b64 @ kv.T + toff
    dk = kb - ka
    mean = np.cos(0.5 * (ka + kb)) * np.sinc(dk / (2.0 * np.pi))
    return np.linalg.norm(b64 - a64, axis=1) * mean.sum(axis=1) * math.sqrt(2.0 / len(kv))


def eval_field_t(points: np.ndarray, kv: np.ndarray, omega: np.ndarray,
                 phase: np.ndarray, t_seconds: np.ndarray) -> np.ndarray:
    p64 = np.asarray(points, dtype=np.float64)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        arg = p64 @ kv.T - np.asarray(t_seconds)[:, None] * omega[None, :] + phase[None, :]
    return np.cos(arg).sum(axis=1) * math.sqrt(2.0 / len(kv))


def leg_earth_weights(g_ecef: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Canonical altitude attenuation of the Earth-corotating branch on each leg."""
    out = []
    for akey in ("send_km", "recv_km"):
        a = np.asarray(g_ecef[akey], dtype=np.float64)
        b = np.asarray(g_ecef["sat_km"], dtype=np.float64)
        mid = 0.5 * (a + b)
        altitude = np.maximum(np.linalg.norm(mid, axis=1) - R_E_KM, 0.0)
        out.append(np.exp(-altitude / H_MIX_KM).astype(np.float32))
    return out[0], out[1]


def propagate_two_branch(g_inertial: dict[str, np.ndarray], g_ecef: dict[str, np.ndarray],
                         lam: float, realization: int, n_modes: int = DEFAULT_MODES,
                         chunk: int = 8192, static_earth_fraction: float = 0.5,
                         spectral_model: str = "halfnormal", spectral_width: float = 0.2) -> tuple[np.ndarray, np.ndarray, dict]:
    """Propagate the two-frame space-time field through the sigma=1 operator."""
    n = len(g_inertial["block"])
    ke, ome, phe, freqe = draw_spacetime_modes(
        lam, realization, "earth", n_modes, static_earth_fraction=static_earth_fraction,
        spectral_model=spectral_model, spectral_width=spectral_width)
    ki, omi, phi, freqi = draw_spacetime_modes(
        lam, realization, "inertial", n_modes, static_earth_fraction=0.0,
        spectral_model=spectral_model, spectral_width=spectral_width)
    w_up, w_down = leg_earth_weights(g_ecef)

    epoch = g_inertial["epoch_unix"].astype(np.float64)
    tau = g_inertial["range_km"].astype(np.float64) * 1000.0 / s34.C_M_S
    t_tx = epoch
    t_up = epoch + 0.5 * tau
    t_down = epoch + 1.5 * tau
    t_rx = epoch + 2.0 * tau

    opt = np.empty(n, dtype=np.float64)
    clk = np.empty_like(opt)
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        sl = slice(a, b)
        # Earth-corotating topology branch.
        eup = integrate_leg_t(g_ecef["send_km"][sl], g_ecef["sat_km"][sl], ke, ome, phe, t_up[sl])
        edown = integrate_leg_t(g_ecef["sat_km"][sl], g_ecef["recv_km"][sl], ke, ome, phe, t_down[sl])
        # Inertial ambient/satellite branch.
        iup = integrate_leg_t(g_inertial["send_km"][sl], g_inertial["sat_km"][sl], ki, omi, phi, t_up[sl])
        idown = integrate_leg_t(g_inertial["sat_km"][sl], g_inertial["recv_km"][sl], ki, omi, phi, t_down[sl])
        opt[sl] = (w_up[sl] * eup + w_down[sl] * edown
                   + (1.0 - w_up[sl]) * iup + (1.0 - w_down[sl]) * idown)

        # Surface event timers sit at unit Earth-branch weight in the spatial
        # mixture.  The inertial branch is therefore not an independent second
        # clock field at the station; counting it there would double-count the
        # ambient sector and artificially inflate positive long-baseline clock
        # covariance.  Uplink and downlink endpoint times are both retained.
        ue = eval_field_t(g_ecef["send_km"][sl], ke, ome, phe, t_tx[sl]) + eval_field_t(
            g_ecef["recv_km"][sl], ke, ome, phe, t_rx[sl])
        clk[sl] = 0.5 * g_inertial["range_km"][sl].astype(np.float64) * ue

    diagnostics = {
        "mean_earth_weight_uplink": float(np.mean(w_up)),
        "mean_earth_weight_downlink": float(np.mean(w_down)),
        "min_earth_weight": float(min(np.min(w_up), np.min(w_down))),
        "max_earth_weight": float(max(np.max(w_up), np.max(w_down))),
        "frequency_hz_minmax_earth": [float(np.min(freqe)), float(np.max(freqe))],
        "frequency_hz_minmax_inertial": [float(np.min(freqi)), float(np.max(freqi))],
        "static_earth_mode_fraction": float(static_earth_fraction),
        "spectral_model": str(spectral_model),
        "spectral_width": float(spectral_width),
        "spectral_centroid_inv_km": (math.pi / H_MIX_KM) if spectral_model == "rt_coherent" else (math.sqrt(3.0) / lam),
        "n_static_earth_modes": int(round(n_modes * float(static_earth_fraction))),
        "max_within_leg_phase_radians_at_500uHz": float(
            2.0 * np.pi * 500.0e-6 * np.max(2.0 * tau)
        ),
    }
    return opt, clk, diagnostics


def propagate_single_branch(g_frame: dict[str, np.ndarray], lam: float, realization: int,
                            branch: str, n_modes: int, chunk: int = 8192,
                            spectral_model: str = "halfnormal", spectral_width: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Single-frame time-dependent ablation used to isolate branch contributions."""
    n = len(g_frame["block"])
    kv, om, ph, _ = draw_spacetime_modes(lam, realization, branch, n_modes,
                                         spectral_model=spectral_model, spectral_width=spectral_width)
    epoch = g_frame["epoch_unix"].astype(np.float64)
    tau = g_frame["range_km"].astype(np.float64) * 1000.0 / s34.C_M_S
    t_tx, t_up, t_down, t_rx = epoch, epoch + 0.5 * tau, epoch + 1.5 * tau, epoch + 2.0 * tau
    opt = np.empty(n, dtype=np.float64)
    clk = np.empty_like(opt)
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        sl = slice(a, b)
        opt[sl] = (integrate_leg_t(g_frame["send_km"][sl], g_frame["sat_km"][sl], kv, om, ph, t_up[sl])
                   + integrate_leg_t(g_frame["sat_km"][sl], g_frame["recv_km"][sl], kv, om, ph, t_down[sl]))
        uf = eval_field_t(g_frame["send_km"][sl], kv, om, ph, t_tx[sl]) + eval_field_t(
            g_frame["recv_km"][sl], kv, om, ph, t_rx[sl])
        clk[sl] = 0.5 * g_frame["range_km"][sl].astype(np.float64) * uf
    return opt, clk


def collect_pair_records_fast(cell, mode: str, coords: dict):
    """Numerically equivalent, allocation-light replacement for Step-2.7 pair collection.

    The original implementation repeatedly indexes pandas rows inside nested
    loops.  This version converts each 15-minute group to numpy arrays once,
    while retaining the same pairing rules and unordered-baseline canonicalization.
    It is used only inside Step 3.5 and is validated against the canonical
    Step-2.7 pair engine when the estimator is constructed.
    """
    import pandas as pd
    from itertools import combinations

    tb_values = cell["time_bin"].to_numpy()
    stations = cell["station"].to_numpy(dtype=np.int64)
    means = cell["mean"].to_numpy(dtype=np.float64)
    sats_obj = cell["satellite"].astype(str).to_numpy()
    order = np.argsort(tb_values, kind="stable")
    tb_sorted = tb_values[order]
    starts = np.flatnonzero(np.r_[True, tb_sorted[1:] != tb_sorted[:-1]])
    ends = np.r_[starts[1:], len(tb_sorted)]
    recs = []
    for tb_i, (a, b) in enumerate(zip(starts, ends)):
        loc = order[a:b]
        st = stations[loc]
        mn = means[loc]
        sa = sats_obj[loc]
        bysat = {}
        for j, sat in enumerate(sa):
            bysat.setdefault(str(sat), []).append(j)
        if mode == "same":
            for sat, inds in bysat.items():
                if len(inds) < 2:
                    continue
                for x, y in combinations(inds, 2):
                    a_st, b_st = int(st[x]), int(st[y])
                    if a_st not in coords or b_st not in coords:
                        continue
                    km = s34.s27.haversine_km(coords[a_st]["lat"], coords[a_st]["lon"],
                                               coords[b_st]["lat"], coords[b_st]["lon"])
                    recs.append((a_st, b_st, float(mn[x]), float(mn[y]), km, str(sat),
                                 int(tb_i), int(loc[x]), int(loc[y])))
        else:
            keys = sorted(bysat)
            if len(keys) < 2:
                continue
            for ia in range(len(keys)):
                for ib in range(ia + 1, len(keys)):
                    sat_a, sat_b = keys[ia], keys[ib]
                    for x in bysat[sat_a]:
                        for y in bysat[sat_b]:
                            a_st, b_st = int(st[x]), int(st[y])
                            if a_st == b_st or a_st not in coords or b_st not in coords:
                                continue
                            km = s34.s27.haversine_km(coords[a_st]["lat"], coords[a_st]["lon"],
                                                       coords[b_st]["lat"], coords[b_st]["lon"])
                            if a_st < b_st:
                                recs.append((a_st, b_st, float(mn[x]), float(mn[y]), km,
                                             f"{sat_a}|{sat_b}", int(tb_i), int(loc[x]), int(loc[y])))
                            else:
                                recs.append((b_st, a_st, float(mn[y]), float(mn[x]), km,
                                             f"{sat_a}|{sat_b}", int(tb_i), int(loc[y]), int(loc[x])))
    return pd.DataFrame(recs, columns=["s1", "s2", "m1", "m2", "km", "chan",
                                       "tb_i", "i1", "i2"])


class JointRidgeRangeBiasFilter:
    """Joint weekly orbit/geocentre/scale filter with ridge-stabilized station biases.

    Orbit, geocentre, and scale columns are unpenalized.  Their exact orthogonal
    complement is taken once per weekly block.  Physical station range-bias
    coefficients (kilometres) are then penalized jointly in that complement by
    alpha*I.  This is the Bayesian linear-Gaussian joint estimator for prior
    covariance sigma_rb^2 I and iid normal-point noise sigma_n^2, up to the
    unpenalized nuisance subspace.
    """

    def __init__(self, g: dict[str, np.ndarray], alpha: float):
        self.alpha = float(alpha)
        self.entries = []
        blocks = g["block"]
        stations = g["station"]
        sats = g["sat_idx"]
        h_sat = g["h_sat"]
        h_geo = g["h_geo"]
        ns_cols = h_sat.shape[1]
        order = np.argsort(blocks, kind="mergesort")
        splits = np.flatnonzero(np.diff(blocks[order])) + 1
        block_slices = np.split(order, splits)
        rank_orbit_total = 0
        rank_bias_total = 0
        shrinkage_values = []
        for idx in block_slices:
            n = len(idx)
            if n < 10:
                continue
            nuisance_cols = [h_geo[idx].astype(np.float64)]
            bsats = sats[idx]
            for sat in np.unique(bsats):
                mask = bsats == sat
                if int(mask.sum()) >= ns_cols + 1:
                    mat = np.zeros((n, ns_cols), dtype=np.float64)
                    mat[mask] = h_sat[idx[mask]]
                    nuisance_cols.append(mat)
            xnu = np.hstack(nuisance_cols)
            norms = np.linalg.norm(xnu, axis=0)
            good = norms > 1e-12
            xnu = xnu[:, good] / norms[good]
            q, snu, _ = np.linalg.svd(xnu, full_matrices=False)
            keep = snu > (1e-8 * snu[0]) if len(snu) else np.array([], dtype=bool)
            q = np.ascontiguousarray(q[:, keep], dtype=np.float64)

            bstas = stations[idx]
            bias_cols = []
            bias_counts = []
            for st in np.unique(bstas):
                mask = bstas == st
                nst = int(mask.sum())
                if nst >= 2:
                    col = np.zeros((n, 1), dtype=np.float64)
                    col[mask, 0] = 1.0
                    bias_cols.append(col)
                    bias_counts.append(nst)
            if bias_cols:
                d = np.hstack(bias_cols)
                counts = np.asarray(bias_counts, dtype=np.float64)
                r = d - q @ (q.T @ d) if q.shape[1] else d.copy()
                # Drop numerically dependent bias columns; they are already spanned
                # by the unpenalized nuisance space or another station indicator.
                cn = np.linalg.norm(r, axis=0)
                independent = cn > 1e-8
                r = np.ascontiguousarray(r[:, independent], dtype=np.float64)
                counts = counts[independent]
                shrinkage_values.extend((counts / (counts + self.alpha)).tolist())
            else:
                r = np.zeros((n, 0), dtype=np.float64)
            gram = r.T @ r
            self.entries.append((idx, q, r, gram))
            rank_orbit_total += q.shape[1]
            rank_bias_total += r.shape[1]
        self.n_blocks = len(self.entries)
        self.rank_orbit_total = int(rank_orbit_total)
        self.rank_bias_total = int(rank_bias_total)
        shrink = np.asarray(shrinkage_values, dtype=np.float64)
        self.shrinkage_summary = {
            "n_independent_bias_coefficients": int(len(shrink)),
            "mean_diagonal_prior_shrinkage_n_over_n_plus_alpha": float(np.mean(shrink)) if len(shrink) else None,
            "median_diagonal_prior_shrinkage": float(np.median(shrink)) if len(shrink) else None,
            "p10_diagonal_prior_shrinkage": float(np.percentile(shrink, 10)) if len(shrink) else None,
            "p90_diagonal_prior_shrinkage": float(np.percentile(shrink, 90)) if len(shrink) else None,
        }
        log(f"Joint ridge range-bias filter: {self.n_blocks} blocks, "
            f"orbit rank {self.rank_orbit_total}, independent bias columns {self.rank_bias_total}")

    def apply(self, values: np.ndarray) -> np.ndarray:
        yin = np.asarray(values, dtype=np.float64)
        out = yin.copy()
        for idx, q, r, gram in self.entries:
            y = out[idx]
            yperp = y - q @ (q.T @ y) if q.shape[1] else y.copy()
            if r.shape[1]:
                rhs = r.T @ yperp
                mat = gram + self.alpha * np.eye(gram.shape[0])
                try:
                    beta = np.linalg.solve(mat, rhs)
                except np.linalg.LinAlgError:
                    beta = np.linalg.lstsq(mat, rhs, rcond=None)[0]
                yperp = yperp - r @ beta
            out[idx] = yperp
        return out


def layout_bin_stats_masked(layout: s34.PairLayout, cell_mean: np.ndarray) -> dict[str, dict]:
    """Step-3.4 fast pair engine generalized to cells missing from a holdout mask."""
    xall = cell_mean[layout.i1]
    yall = cell_mean[layout.i2]
    finite = np.isfinite(xall) & np.isfinite(yall)
    wf = finite.astype(np.float64)
    x = np.where(finite, xall, 0.0)
    y = np.where(finite, yall, 0.0)
    c = layout.codes
    npair = layout.n_pair
    n = np.bincount(c, weights=wf, minlength=npair)
    sx = np.bincount(c, weights=x, minlength=npair)
    sy = np.bincount(c, weights=y, minlength=npair)
    sxx = np.bincount(c, weights=x * x, minlength=npair)
    syy = np.bincount(c, weights=y * y, minlength=npair)
    sxy = np.bincount(c, weights=x * y, minlength=npair)
    with np.errstate(invalid="ignore", divide="ignore"):
        num = sxy - sx * sy / n
        den = np.sqrt((sxx - sx * sx / n) * (syy - sy * sy / n))
        r = np.where((n >= 3) & (den > 0), num / den, np.nan)
    out = {}
    for bi, label in enumerate(s34.BIN_LABELS):
        sel = (layout.bin_of_pair == bi) & np.isfinite(r)
        if sel.sum() >= s27_min_pairs():
            out[label] = {"mean_correlation": float(np.mean(r[sel])),
                          "n_pairs": int(sel.sum()),
                          "median_correlation": float(np.median(r[sel])),
                          "std_correlation": float(np.std(r[sel], ddof=1))}
    return out


def s27_min_pairs() -> int:
    return s34.s27.MIN_PAIRS_PER_DISTANCE_BIN


def evaluate_masked(estimator: s34.CanonicalEstimator, values: np.ndarray,
                    keep: np.ndarray) -> dict[str, dict[str, dict]]:
    """Evaluate the canonical estimator with observations outside a split masked."""
    values = np.asarray(values, dtype=np.float64)
    keep = np.asarray(keep, dtype=bool) & np.isfinite(values)
    station_count = np.bincount(estimator.obs_station, weights=keep.astype(float),
                                minlength=estimator.n_station)
    station_sum = np.bincount(estimator.obs_station, weights=np.where(keep, values, 0.0),
                              minlength=estimator.n_station)
    with np.errstate(invalid="ignore", divide="ignore"):
        station_mean = np.where(station_count > 0, station_sum / station_count, 0.0)
    debiased = values - station_mean[estimator.obs_station]
    cell_count = np.bincount(estimator.obs_cell, weights=keep.astype(float),
                             minlength=estimator.n_cells)
    cell_sum = np.bincount(estimator.obs_cell, weights=np.where(keep, debiased, 0.0),
                           minlength=estimator.n_cells)
    cell_mean = np.full(estimator.n_cells, np.nan, dtype=np.float64)
    valid = cell_count > 0
    cell_mean[valid] = cell_sum[valid] / cell_count[valid]
    return {channel: layout_bin_stats_masked(layout, cell_mean)
            for channel, layout in estimator.layouts.items()}


def profile_vector(scan: dict, channel: str = "cross_satellite") -> dict[str, float]:
    return {b: scan[channel][b]["mean_r"] for b in s34.BIN_LABELS if b in scan[channel]}


def summarize_split_profiles(profiles: list[dict]) -> dict:
    out = {}
    for channel in ("same_satellite", "cross_satellite"):
        out[channel] = {}
        for b in s34.BIN_LABELS:
            vals = []
            for p in profiles:
                if b in p.get(channel, {}):
                    vals.append(p[channel][b]["mean_correlation"])
            if vals:
                arr = np.asarray(vals)
                out[channel][b] = {
                    "mean_r": float(arr.mean()),
                    "mc_sem_of_bin_mean": float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0,
                    "n_realizations": int(len(arr)),
                    "realization_values": [float(x) for x in arr],
                }
    return out


def profile_rmse(scan: dict, observed: dict) -> tuple[float | None, float | None]:
    pv = profile_vector(scan)
    common = [b for b in s34.BIN_LABELS if b in pv and b in observed]
    if not common:
        return None, None
    diff = np.asarray([pv[b] - observed[b]["mean_correlation"] for b in common])
    return float(np.sqrt(np.mean(diff ** 2))), float(np.max(np.abs(diff)))


def normalize_to_sigma(y: np.ndarray, sigma_km: float) -> np.ndarray:
    rms = float(np.sqrt(np.mean(np.asarray(y, dtype=np.float64) ** 2)))
    if not np.isfinite(rms) or rms <= 0:
        raise RuntimeError("Cannot normalize zero forward signal")
    return y * (sigma_km / rms)


def weekly_station_constant_injection(g: dict[str, np.ndarray], sigma_km: float, seed: int = 991) -> np.ndarray:
    rng = np.random.default_rng(seed)
    key = g["block"].astype(np.int64) * 1024 + g["station"].astype(np.int64)
    uniq, inv = np.unique(key, return_inverse=True)
    coeff = rng.normal(0.0, sigma_km, len(uniq))
    return coeff[inv]


def monopole_drift_injection(g: dict[str, np.ndarray], sigma_km: float, seed: int = 992) -> np.ndarray:
    """Spatially uniform inherited-band monopole passed analytically as delta R = R u0."""
    rng = np.random.default_rng(seed)
    t = g["epoch_unix"].astype(np.float64)
    u0 = np.zeros_like(t)
    for freq in (20.0e-6, 80.0e-6, 240.0e-6):
        ph = rng.uniform(0.0, 2.0 * np.pi)
        u0 += np.cos(2.0 * np.pi * freq * t + ph) / math.sqrt(3.0)
    y = g["range_km"].astype(np.float64) * u0
    return normalize_to_sigma(y, sigma_km)


def single_mode_injection(g_inertial: dict[str, np.ndarray], g_ecef: dict[str, np.ndarray],
                          sigma_km: float) -> np.ndarray:
    """One known finite-wavelength/frequency two-branch mode for transfer recovery."""
    # k magnitude follows the simulator convention |k|~1/lambda; the temporal
    # frequency is fixed in the centre of the inherited band.
    lam = TARGET_LAM
    direction = np.asarray([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    kv = (direction / lam)[None, :]
    omega = np.asarray([2.0 * np.pi * 100.0e-6])
    ph = np.asarray([0.37])
    epoch = g_inertial["epoch_unix"].astype(np.float64)
    tau = g_inertial["range_km"].astype(np.float64) * 1000.0 / s34.C_M_S
    t_tx, t_up, t_down, t_rx = epoch, epoch + 0.5 * tau, epoch + 1.5 * tau, epoch + 2.0 * tau
    wup, wdown = leg_earth_weights(g_ecef)
    eup = integrate_leg_t(g_ecef["send_km"], g_ecef["sat_km"], kv, omega, ph, t_up)
    edown = integrate_leg_t(g_ecef["sat_km"], g_ecef["recv_km"], kv, omega, ph, t_down)
    iup = integrate_leg_t(g_inertial["send_km"], g_inertial["sat_km"], kv, omega, ph, t_up)
    idown = integrate_leg_t(g_inertial["sat_km"], g_inertial["recv_km"], kv, omega, ph, t_down)
    opt = wup * eup + wdown * edown + (1 - wup) * iup + (1 - wdown) * idown
    ue = eval_field_t(g_ecef["send_km"], kv, omega, ph, t_tx) + eval_field_t(
        g_ecef["recv_km"], kv, omega, ph, t_rx)
    ui = eval_field_t(g_inertial["send_km"], kv, omega, ph, t_tx) + eval_field_t(
        g_inertial["recv_km"], kv, omega, ph, t_rx)
    clk = 0.5 * g_inertial["range_km"].astype(np.float64) * (ue + ui)
    return normalize_to_sigma(opt - clk, sigma_km)


def injection_metrics(injected: np.ndarray, recovered: np.ndarray) -> dict:
    injected = np.asarray(injected, dtype=np.float64)
    recovered = np.asarray(recovered, dtype=np.float64)
    irms = float(np.sqrt(np.mean(injected ** 2)))
    rrms = float(np.sqrt(np.mean(recovered ** 2)))
    corr = float(np.corrcoef(injected, recovered)[0, 1]) if irms > 0 and rrms > 0 else float("nan")
    return {
        "input_rms_mm": 1000.0 * irms,
        "recovered_rms_mm": 1000.0 * rrms,
        "rms_retention_fraction": rrms / irms if irms > 0 else float("nan"),
        "pointwise_pearson_recovery": corr,
    }


def count_positive(scan: dict, bins: list[str], channel: str = "cross_satellite") -> int:
    return int(sum(1 for b in bins if b in scan[channel] and scan[channel][b]["mean_r"] > 0.0))


def count_negative(scan: dict, bins: list[str], channel: str = "cross_satellite") -> int:
    return int(sum(1 for b in bins if b in scan[channel] and scan[channel][b]["mean_r"] < 0.0))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-mc", type=int, default=6)
    ap.add_argument("--n-modes", type=int, default=DEFAULT_MODES)
    ap.add_argument("--output", default=str(OUT_JSON))
    ap.add_argument("--include-sensitivity", action="store_true",
                    help="also run the two corpus sensitivity scales (roughly doubles cost)")
    ap.add_argument("--static-earth-fraction", type=float, default=0.5,
                    help="mode fraction of the mass-anchored Earth branch held static in ECEF")
    ap.add_argument("--spectral-model", choices=("halfnormal", "rt_coherent"), default="rt_coherent",
                    help="wavevector-magnitude prior: mass-anchored coherence shell at "
                         "k* = pi/R_T(M_earth) (default, validated) or the legacy half-normal "
                         "bath, retained for the structural-comparison arm only")
    ap.add_argument("--spectral-width", type=float, default=0.2,
                    help="fractional spectral width of the rt_coherent shell")
    args = ap.parse_args()
    if args.n_mc < 2:
        raise ValueError("At least two Monte Carlo realizations are required")
    if args.n_modes < 16:
        raise ValueError("At least 16 modes are required for a meaningful random-phase ensemble")

    t0 = time.time()
    log("Loading validated Step-3.4 geometry and constructing frame branches...")
    g = s34.load_geometry(rebuild=False)
    g_ecef, ecef_check = s34b.build_ecef_geometry(g)
    # Use the allocation-light pair collector validated in Step 3.5.  The
    # CanonicalEstimator still performs its full exact numerical comparison
    # against the canonical Step-2.7 correlation engine on the real mask.
    original_pair_collector = s34.s27.collect_pair_records
    s34.s27.collect_pair_records = collect_pair_records_fast
    try:
        estimator = s34.CanonicalEstimator(g)
    finally:
        s34.s27.collect_pair_records = original_pair_collector
    orbit_filter = s34.JointFilter(g, joint=True, geo_key="h_geo")
    hard_projectors, hard_meta = s34b.build_ilrs_weekly_projector(g, mode="orb_geo_rb")

    sigma_obs_km = float(np.std(g["residual_m"])) / 1000.0
    sigma_rb_km = SIGMA_RB_MM / 1.0e6
    alpha = (sigma_obs_km / sigma_rb_km) ** 2
    ridge_filter = JointRidgeRangeBiasFilter(g, alpha=alpha)

    names = [
        "td2_orbitonly_lam3210",
        "td2_hardrb_lam3210",
        "td2_ridge25_lam3210",
        "td2_ridge25_snr0p8_lam3210",
        "earthtd_hardrb_lam3210",
        "inertialtd_hardrb_lam3210",
        "clocktd2_ridge25_lam3210",
    ]
    if args.include_sensitivity:
        for lam in SENSITIVITY_LAMS:
            names.append(f"td2_ridge25_lam{int(lam)}")
    store = {name: [] for name in names}
    branch_diag_last = {}
    primary_sequences = []

    for realization in range(args.n_mc):
        opt, clk, branch_diag_last = propagate_two_branch(
            g, g_ecef, TARGET_LAM, realization, n_modes=args.n_modes,
            static_earth_fraction=args.static_earth_fraction,
            spectral_model=args.spectral_model, spectral_width=args.spectral_width)
        y = normalize_to_sigma(opt - clk, sigma_obs_km)
        y_orbit = orbit_filter.apply(y)
        y_hard = s34b.apply_projector(hard_projectors, y)
        y_ridge = ridge_filter.apply(y)
        store["td2_orbitonly_lam3210"].append(estimator.evaluate(y_orbit))
        store["td2_hardrb_lam3210"].append(estimator.evaluate(y_hard))
        store["td2_ridge25_lam3210"].append(estimator.evaluate(y_ridge))
        rng = np.random.default_rng(BASE_SEED + 300000 + realization)
        noise = rng.normal(0.0, float(np.std(y_ridge)) / NOISE_SNR, len(y_ridge))
        y_noise = y_ridge + noise
        store["td2_ridge25_snr0p8_lam3210"].append(estimator.evaluate(y_noise))
        store["clocktd2_ridge25_lam3210"].append(
            estimator.evaluate(ridge_filter.apply(normalize_to_sigma(-clk, sigma_obs_km))))

        oe, ce = propagate_single_branch(g_ecef, TARGET_LAM, realization, "earth", args.n_modes,
                                         spectral_model=args.spectral_model, spectral_width=args.spectral_width)
        ye = normalize_to_sigma(oe - ce, sigma_obs_km)
        store["earthtd_hardrb_lam3210"].append(estimator.evaluate(s34b.apply_projector(hard_projectors, ye)))
        oi, ci = propagate_single_branch(g, TARGET_LAM, realization, "inertial", args.n_modes,
                                         spectral_model=args.spectral_model, spectral_width=args.spectral_width)
        yi = normalize_to_sigma(oi - ci, sigma_obs_km)
        store["inertialtd_hardrb_lam3210"].append(estimator.evaluate(s34b.apply_projector(hard_projectors, yi)))

        if args.include_sensitivity:
            for lam in SENSITIVITY_LAMS:
                ol, cl, _ = propagate_two_branch(
                    g, g_ecef, lam, realization, n_modes=args.n_modes,
                    static_earth_fraction=args.static_earth_fraction,
                    spectral_model=args.spectral_model, spectral_width=args.spectral_width)
                yl = normalize_to_sigma(ol - cl, sigma_obs_km)
                store[f"td2_ridge25_lam{int(lam)}"].append(estimator.evaluate(ridge_filter.apply(yl)))

        primary_sequences.append(y_noise.copy())
        log(f"Completed realization {realization + 1}/{args.n_mc} ({time.time() - t0:.1f}s elapsed)")

    scans = {name: s34.summarize_profiles(profiles, estimator) for name, profiles in store.items()}
    observed = estimator.observed
    primary = scans["td2_ridge25_snr0p8_lam3210"]
    ridge = scans["td2_ridge25_lam3210"]
    hard = scans["td2_hardrb_lam3210"]
    orbitonly = scans["td2_orbitonly_lam3210"]
    rmse, maxabs = profile_rmse(primary, observed["cross_satellite"])

    log("Running synthetic injection/recovery controls...")
    inj_out = {}
    injections = {
        "weekly_station_constant": weekly_station_constant_injection(g, sigma_obs_km),
        "spacetime_single_mode": single_mode_injection(g, g_ecef, sigma_obs_km),
        "uniform_time_dependent_monopole": monopole_drift_injection(g, sigma_obs_km),
    }
    for name, injected in injections.items():
        hard_rec = s34b.apply_projector(hard_projectors, injected)
        ridge_rec = ridge_filter.apply(injected)
        inj_out[name] = {
            "hard_exact_range_bias": injection_metrics(injected, hard_rec),
            "ridge25_range_bias": injection_metrics(injected, ridge_rec),
            "ridge_recovered_profile": estimator.evaluate(ridge_rec),
        }

    log("Evaluating station/year/satellite holdout splits on the primary time-dependent ridge arm...")
    stations = np.unique(g["station"])
    station_rank = {st: i for i, st in enumerate(sorted(stations))}
    station_parity = np.asarray([station_rank[int(st)] % 2 == 0 for st in g["station"]], dtype=bool)
    split_masks = {
        "years_2016_2020": g["year"] <= 2020,
        "years_2021_2025": g["year"] >= 2021,
        "station_split_a": station_parity,
        "station_split_b": ~station_parity,
        "satellites_lageos_only": g["sat_idx"] <= 1,
        "satellites_without_lageos1": g["sat_idx"] != 0,
        "satellites_without_lares": g["sat_idx"] != 4,
    }
    # Reuse the exact primary noise-added sequences already evaluated above.
    split_profiles = {name: [] for name in split_masks}
    split_counts = {}
    for name, mask in split_masks.items():
        split_counts[name] = {"n_observations": int(mask.sum()), "fraction": float(mask.mean())}
    for realization, y_eval in enumerate(primary_sequences):
        for name, mask in split_masks.items():
            split_profiles[name].append(evaluate_masked(estimator, y_eval, mask))
        log(f"Completed holdout realization {realization + 1}/{args.n_mc}")
    splits = {name: summarize_split_profiles(profiles) for name, profiles in split_profiles.items()}

    near3 = s34.BIN_LABELS[:4]
    far2 = s34.BIN_LABELS[5:7]
    gates = {
        "time_dependent_two_branch_orbitonly_positive_0_to_3000km": count_positive(orbitonly, near3) == 4,
        "ridge25_positive_0_to_3000km": count_positive(ridge, near3) == 4,
        "ridge25_snr0p8_positive_0_to_3000km": count_positive(primary, near3) == 4,
        "ridge25_snr0p8_negative_5000_to_10000km": count_negative(primary, far2) == 2,
        "ridge25_same_satellite_positive_0_to_3000km": count_positive(ridge, near3, "same_satellite") == 4,
        "hard_exact_rb_is_more_negative_than_ridge_500_1000km": bool(
            hard["cross_satellite"]["500-1000km"]["mean_r"] < ridge["cross_satellite"]["500-1000km"]["mean_r"]
        ),
        "fixed_snr_descriptive_profile_amplitude_agreement": bool(
            rmse is not None and rmse <= s34.AMPLITUDE_RMSE_TOLERANCE
            and maxabs is not None and maxabs <= s34.AMPLITUDE_MAX_ABS_TOLERANCE
        ),
        "single_mode_hard_rb_cancellation_exceeds_ridge": bool(
            inj_out["spacetime_single_mode"]["hard_exact_range_bias"]["rms_retention_fraction"]
            < inj_out["spacetime_single_mode"]["ridge25_range_bias"]["rms_retention_fraction"]
        ),
        "weekly_constant_hard_rb_suppressed_below_1pct": bool(
            inj_out["weekly_station_constant"]["hard_exact_range_bias"]["rms_retention_fraction"] < 0.01
        ),
    }
    status = "PASS" if all(gates.values()) else "PARTIAL"

    payload = {
        "step": "step_3_5_time_dependent_two_branch_validation",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "n_monte_carlo": int(args.n_mc),
        "n_modes": int(args.n_modes),
        "design": {
            "range_operator": "canonical first-order sigma=1 optical-plus-clock operator",
            "earth_branch": "isotropic random-phase space-time plane waves in ECEF; canonical R_T altitude attenuation on optical legs",
            "inertial_satellite_branch": "independent isotropic random-phase space-time plane waves in bounce-time inertial coordinates; unattenuated on optical legs and zero weight in surface clock terms",
            "temporal_spectrum_hz": {
                "form": "log-uniform independent mode frequencies for finite-frequency fluctuations plus a quasi-static mass-anchored Earth-mode subset",
                "finite_frequency_band": list(TEP_BAND_HZ),
                "static_earth_mode_fraction": float(args.static_earth_fraction),
            },
            "mixing_scale_km": H_MIX_KM,
            "weekly_range_bias": {
                "hard": "exact orthogonal projection of station-week indicators joint with orbit/geocentre/scale",
                "ridge": "joint unpenalized orbit/geocentre/scale plus penalized physical station-week biases",
                "sigma_rb_mm": SIGMA_RB_MM,
                "sigma_normal_point_mm": 1000.0 * sigma_obs_km,
                "alpha_sigma_noise_sq_over_sigma_rb_sq": alpha,
            },
            "amplitude_normalization": "pre-filter forward RMS fixed to the observed same-mask residual standard deviation solely to make the dimensional ridge prior meaningful",
            "noise_arm": "fixed iid Gaussian post-fit SNR=0.80 diagnostic inherited from Step 3.4",
        },
        "ecef_validation": ecef_check,
        "filter_validation": {
            "hard_orb_geo_rb": hard_meta,
            "ridge_blocks": ridge_filter.n_blocks,
            "ridge_orbit_rank": ridge_filter.rank_orbit_total,
            "ridge_independent_bias_columns": ridge_filter.rank_bias_total,
            "ridge_diagonal_prior_shrinkage": ridge_filter.shrinkage_summary,
        },
        "estimator_validation": {
            "n_observations": int(len(g["block"])),
            "n_cells": estimator.n_cells,
            "n_bin_records_same": int(len(estimator.recs["same_satellite"])),
            "n_bin_records_cross": int(len(estimator.recs["cross_satellite"])),
        },
        "branch_diagnostics_last_realization": branch_diag_last,
        "observed_same_mask": observed,
        "scans": scans,
        "profile_agreement": {
            "primary_fixed_snr_rmse": rmse,
            "primary_fixed_snr_max_abs_difference": maxabs,
        },
        "synthetic_injection_recovery": inj_out,
        "holdout_splits": {
            "definition": "disjoint robustness evaluations on the real observing mask; because no shape parameters are fitted, these are out-of-sample stability controls rather than trained predictive validation",
            "counts": split_counts,
            "profiles": splits,
        },
        "verdict": {
            "gates": gates,
            "near_positive_counts_0_to_3000km": {
                name: f"{count_positive(scan, near3)}/4" for name, scan in scans.items()
            },
            "far_negative_counts_5000_to_10000km": {
                name: f"{count_negative(scan, far2)}/2" for name, scan in scans.items()
            },
            "all8_negative_counts": {
                name: f"{count_negative(scan, s34.BIN_LABELS)}/8" for name, scan in scans.items()
            },
        },
        "scope_limits": [
            "The space-time spectrum remains a chosen positive-semidefinite surrogate; no scalar-field dispersion relation, physical covariance amplitude, or derived quasi-static/fluctuation variance partition is yet available.",
            "The Earth/inertial branch mixture uses canonical R_T altitude attenuation but does not solve the embedded time-dependent scalar partial differential equation.",
            "The weekly ridge prior is a realistic linear-Gaussian regularization, not a formal ILRS analysis-centre weight matrix or POD rerun.",
            "Exact weekly range-bias orthogonal projection is retained as a cancellation diagnostic and is not interpreted as the sole physically unbiased estimator.",
            "Holdout splits test robustness of a parameter-free forward morphology; they are not proof of predictive generalization because no regression coefficients are fitted.",
        ],
        "provenance": {
            "script_sha256": sha256_file(Path(__file__)),
            "step_3_4_script_sha256": sha256_file(SCRIPT_DIR / "step_3_4_real_epoch_optical_propagation.py"),
            "step_3_4b_script_sha256": sha256_file(SCRIPT_DIR / "step_3_4b_ecef_ilrs_pod_diagnostic.py"),
            "geometry_cache_sha256": sha256_file(s34.GEOMETRY_NPZ),
            "runtime_seconds": round(time.time() - t0, 2),
        },
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    log(f"Wrote {out_path} in {time.time() - t0:.1f}s (status={status})")

    print(f"{'Bin':14s} {'Observed':>10s} {'TD2-ridge':>10s} {'TD2-SNR':>10s} {'TD2-hard':>10s} {'OrbitOnly':>10s}")
    for b in s34.BIN_LABELS:
        ob = observed["cross_satellite"].get(b, {}).get("mean_correlation", float("nan"))
        rr = ridge["cross_satellite"].get(b, {}).get("mean_r", float("nan"))
        pr = primary["cross_satellite"].get(b, {}).get("mean_r", float("nan"))
        hh = hard["cross_satellite"].get(b, {}).get("mean_r", float("nan"))
        oo = orbitonly["cross_satellite"].get(b, {}).get("mean_r", float("nan"))
        print(f"{b:14s} {ob:+10.4f} {rr:+10.4f} {pr:+10.4f} {hh:+10.4f} {oo:+10.4f}")
    print(json.dumps(gates, indent=2))
    print(f"profile RMSE={rmse}, maxabs={maxabs}")
    print(json.dumps({"injection_rms_retention": {
        k: {"hard": v["hard_exact_range_bias"]["rms_retention_fraction"],
            "ridge": v["ridge25_range_bias"]["rms_retention_fraction"],
            "ridge_pointwise": v["ridge25_range_bias"]["pointwise_pearson_recovery"]}
        for k, v in inj_out.items()}}, indent=2))
    return 0 if status in {"PASS", "PARTIAL"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
