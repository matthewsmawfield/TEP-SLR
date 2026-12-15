#!/usr/bin/env python3
"""Step 3.4: real-epoch, five-satellite SLR optical-plus-clock forward test.

This is the observation-sampling successor to Step 3.3's synthetic diagnostic.
It uses the actual filtered Step-2.1 normal points, their precise SP3 geometry,
all five satellites, and the canonical Step-2.7 pairing estimator. The range
operator is the first-order sigma=1 expression derived in Step 3.3:

    delta R = integral_uplink(u dl) + integral_downlink(u dl) - R*u_station.

The spatial field is still a chosen isotropic random-phase plane-wave ensemble;
its absolute physical amplitude is not derived. Seven-day Saturday-aligned
blocks are filtered with seven orbit columns per satellite plus shared 3D
geocentre and global scale columns. This is an approximate forward projection
through an ILRS-like estimator, not a rerun of ILRS precision orbit
determination and not a claim to use formal CRD observation weights.

Primary scale: 3210 km. Sensitivity scales: 1862 and 4200 km. The noise arm
uses Step 3.3's frozen global post-fit SNR=0.80, not an empirical noise fit.
All gates and the descriptive amplitude tolerances below are fixed in code
before the ensemble is evaluated. No parameter is adjusted from the result.

Inputs are entirely local. A geometry cache is separated from Monte Carlo so
that repeated runs use identical sampling and design matrices.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "steps"))
import step_2_1_slr_residuals as s21  # noqa: E402
import step_2_7_orbit_commonmode_control as s27  # noqa: E402

OUT_JSON = ROOT / "results" / "outputs" / "step_3_4_real_epoch_optical_propagation.json"
GEOMETRY_NPZ = ROOT / "results" / "outputs" / "step_3_4_real_epoch_geometry.npz"
INPUT_CSV = ROOT / "results" / "outputs" / "step_2_1_slr_residuals.csv"
ORBIT_ROOT = ROOT / "data" / "slr" / "products" / "orbits" / "sp3"
RESOURCE = ROOT / "data" / "slr" / "products" / "resource"

SATELLITES = ("lageos1", "lageos2", "etalon1", "etalon2", "lares")
SAT_IDX = {s: i for i, s in enumerate(SATELLITES)}
SP3_IDS = dict(zip(SATELLITES, ("L51", "L52", "L53", "L54", "L60")))
BINS = np.asarray(s27.DISTANCE_BINS_KM, dtype=float)
BIN_LABELS = [f"{int(BINS[i])}-{int(BINS[i+1])}km" for i in range(len(BINS) - 1)]
R_E_KM = 6371.0
C_M_S = s21.C_M_S
OMEGA_E = 7.2921151467e-5
WEEK_S = 7 * 86400.0
SATURDAY_UNIX = 172800.0  # 1970-01-03 00:00 UTC
GEOMETRY_VERSION = 5
N_MODES = 192
BASE_SEED = 20261210
NOISE_SNR = 0.80
# Descriptive profile-amplitude gates, not calibrated statistical errors.
AMPLITUDE_RMSE_TOLERANCE = 0.05
AMPLITUDE_MAX_ABS_TOLERANCE = 0.10
MIN_TOTAL_COVERAGE = 0.95
MIN_PER_SATELLITE_COVERAGE = 0.90


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class EphemerisUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "SatelliteEphemeris":
            return s21.SatelliteEphemeris
        return super().find_class(module, name)


def load_ephemeris(path: Path) -> s21.SatelliteEphemeris:
    with path.open("rb") as f:
        return EphemerisUnpickler(f).load()


def rotate_z(xyz: np.ndarray, angle: np.ndarray) -> np.ndarray:
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    return np.column_stack((c[:, 0] * xyz[:, 0] - s[:, 0] * xyz[:, 1],
                            s[:, 0] * xyz[:, 0] + c[:, 0] * xyz[:, 1], xyz[:, 2]))


def station_positions(t_unix: np.ndarray, stations: np.ndarray) -> np.ndarray:
    """Vectorized Step-2.1 station state, eccentricity, and solid-tide model."""
    states = s21.load_slrf2020_station_states(
        RESOURCE / "SLRF2020_POS+VEL_2026.02.05.snx.gz")
    ecc = s21.load_ilrs_eccentricities(RESOURCE / "ecc_xyz.snx")
    out = np.empty((len(t_unix), 3), dtype=float)
    dt = np.empty(len(t_unix), dtype=float)
    epochs = pd.to_datetime(t_unix, unit="s", utc=True)
    for j, sta in enumerate(np.unique(stations)):
        mask = stations == sta
        state = states.get(str(int(sta)))
        if state is None:
            raise RuntimeError(f"Missing SLRF2020 station state: {sta}")
        dt[mask] = (t_unix[mask] - state.ref_epoch_utc.timestamp()) / (365.25 * 86400.0)
        xyz = np.array([state.x_m, state.y_m, state.z_m])
        vel = np.array([state.vx_m_per_yr, state.vy_m_per_yr, state.vz_m_per_yr])
        out[mask] = xyz[None, :] + dt[mask, None] * vel[None, :]
        entries = ecc.get(str(int(sta)), [])
        if entries:
            assigned = np.zeros(mask.sum(), dtype=bool)
            idx = np.flatnonzero(mask)
            ep = epochs[idx]
            for start, end, dxyz in entries:
                active = (ep >= start) & (ep <= end)
                out[idx[active]] += dxyz
                assigned |= active
            if not np.all(assigned):
                out[idx[~assigned]] += entries[-1][2]

    # Exact vectorization of Step 2.1's simplified Sun/Moon and degree-2 tide.
    jd = (t_unix - 946728000.0) / 86400.0 + 2451545.0
    T = (jd - 2451545.0) / 36525.0
    rad = np.radians
    L0, M = rad(280.46646 + 36000.76983 * T), rad(357.52911 + 35999.05029 * T)
    C = rad((1.914602 - 0.004817 * T) * np.sin(M) + 0.019993 * np.sin(2 * M))
    eps = rad(23.439291 - 0.0130042 * T)
    sr = 1.000001018 * (1 - 0.016708634 * np.cos(M)) * 149597870700.0
    sl = L0 + C
    sun = np.column_stack((sr * np.cos(sl), sr * np.sin(sl) * np.cos(eps),
                           sr * np.sin(sl) * np.sin(eps)))
    Lm = rad(218.3165 + 481267.8813 * T)
    Mm = rad(134.9634 + 477198.8675 * T)
    D = rad(297.8502 + 445267.1115 * T)
    F = rad(93.2721 + 483202.0175 * T)
    ml = Lm + rad(6.289 * np.sin(Mm) - 1.274 * np.sin(2 * D - Mm) + 0.658 * np.sin(2 * D))
    mb = rad(5.128 * np.sin(F))
    mr = (385000.56 - 20905.355 * np.cos(Mm)) * 1000.0
    moon = np.column_stack((
        mr * np.cos(mb) * np.cos(ml),
        mr * np.cos(mb) * np.sin(ml) * np.cos(eps) - mr * np.sin(mb) * np.sin(eps),
        mr * np.cos(mb) * np.sin(ml) * np.sin(eps) + mr * np.sin(mb) * np.cos(eps)))
    era = 2 * np.pi * (0.7790572732640 + 1.00273781191135448 * (jd - 2451545.0))
    ce, se = np.cos(era), np.sin(era)

    def to_ecef(v):
        return np.column_stack((ce * v[:, 0] + se * v[:, 1],
                                -se * v[:, 0] + ce * v[:, 1], v[:, 2]))

    unit = out / np.linalg.norm(out, axis=1)[:, None]
    displacement = np.zeros_like(out)
    for body, gm in ((to_ecef(sun), 1.32712440018e20),
                     (to_ecef(moon), 4.902800066e12)):
        rb = np.linalg.norm(body, axis=1)
        bu = body / rb[:, None]
        cp = np.sum(unit * bu, axis=1)
        factor = (gm / 3.986004418e14) * (6378136.6 / rb) ** 3 * 6378136.6
        dr = factor * 0.6078 * (1.5 * cp ** 2 - 0.5)
        sp = np.sqrt(np.maximum(0.0, 1.0 - cp ** 2))
        sp = np.where(np.abs(cp) < 0.9999, sp, 0.0)
        transverse = factor * 3 * 0.0847 * cp * sp
        td = bu - cp[:, None] * unit
        tn = np.linalg.norm(td, axis=1)
        td = np.divide(td, tn[:, None], out=np.zeros_like(td), where=tn[:, None] > 1e-10)
        displacement += dr[:, None] * unit + transverse[:, None] * td
    return out + displacement


def interp_many(eph: s21.SatelliteEphemeris, t_unix: np.ndarray,
                derivative: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 12-point (degree-11) Lagrange SP3 interpolation matching Step 2.1."""
    return s21.interp_lagrange12_many(eph, t_unix, derivative=derivative)


def build_geometry() -> dict[str, np.ndarray]:
    log("Loading actual filtered 2016-2025 normal points")
    cols = ["epoch_utc", "station", "satellite", "obs_range_m", "model_range_m", "residual_m"]
    df = pd.read_csv(INPUT_CSV, usecols=cols)
    df["epoch"] = pd.to_datetime(df["epoch_utc"], format="mixed", utc=True)
    df = df[(df["epoch"].dt.year >= 2016) & (df["epoch"].dt.year <= 2025)
            & (df["residual_m"].abs() < s27.RESIDUAL_THRESHOLD_M)].copy()
    df["source_row"] = np.arange(len(df), dtype=np.int32)
    df["year"] = df["epoch"].dt.year
    df = df.sort_values(["satellite", "year", "epoch", "station"]).reset_index(drop=True)
    n = len(df)
    sta = station_positions(df["epoch"].to_numpy(dtype="datetime64[us]").astype("int64") / 1e6,
                            df["station"].to_numpy(dtype=int))
    send = np.empty_like(sta)
    recv = np.empty_like(sta)
    sat = np.empty_like(sta)
    # The Step-3.3 field is inertial, not Earth-corotating. Keep separate
    # bounce-time inertial path coordinates while the POD design stays ECEF.
    field_send = np.empty_like(sta)
    field_recv = np.empty_like(sta)
    field_sat = np.empty_like(sta)
    model = np.full(n, np.nan)
    valid_all = np.zeros(n, dtype=bool)
    basis_proj = np.full((n, 3), np.nan)
    t_unix = df["epoch"].to_numpy(dtype="datetime64[us]").astype("int64") / 1e6
    tau_up = df["obs_range_m"].to_numpy() / C_M_S
    tau_down = tau_up.copy()
    for sat_name in SATELLITES:
        for year in range(2016, 2026):
            idx = np.flatnonzero((df["satellite"].to_numpy() == sat_name)
                                 & (df["year"].to_numpy() == year))
            if not len(idx):
                continue
            path = ORBIT_ROOT / sat_name / f"merged_v2_{sat_name}_{year}0101_{year}1231.pkl"
            if not path.exists():
                raise RuntimeError(f"Required local orbit cache missing: {path}")
            eph = load_ephemeris(path)
            good = np.ones(len(idx), dtype=bool)
            up, down = tau_up[idx].copy(), tau_down[idx].copy()
            for _ in range(3):
                sat_i, ok = interp_many(eph, t_unix[idx] + up)
                good &= ok
                sat_safe = np.where(np.isfinite(sat_i), sat_i, 0.0)
                tx = rotate_z(sta[idx], -OMEGA_E * up)
                rx = rotate_z(sta[idx], +OMEGA_E * down)
                up = np.linalg.norm(sat_safe - tx, axis=1) / C_M_S
                down = np.linalg.norm(sat_safe - rx, axis=1) / C_M_S
            tx = rotate_z(sta[idx], -OMEGA_E * up)
            rx = rotate_z(sta[idx], +OMEGA_E * down)
            sat_i, ok = interp_many(eph, t_unix[idx] + up)
            vel_i, ok_v = interp_many(eph, t_unix[idx] + up, derivative=True)
            good &= ok & ok_v
            model[idx] = 0.5 * (np.linalg.norm(sat_i - tx, axis=1)
                                + np.linalg.norm(sat_i - rx, axis=1))
            send[idx], recv[idx], sat[idx] = tx, rx, sat_i
            bounce = t_unix[idx] + up
            jd_bounce = (bounce - 946728000.0) / 86400.0 + 2451545.0
            era = 2 * np.pi * (0.7790572732640
                               + 1.00273781191135448 * (jd_bounce - 2451545.0))
            field_send[idx] = rotate_z(tx, era)
            field_recv[idx] = rotate_z(rx, era)
            field_sat[idx] = rotate_z(sat_i, era)
            valid_all[idx] = good
            # Orbit-state basis is inertial, as in Step 3.3. SP3 velocities are
            # Earth-fixed derivatives, so rotation requires v_I = R v_E + omega x r_I.
            # Omitting the second term biases the along-track/normal filter columns.
            sat_inertial = field_sat[idx]
            vel_inertial = rotate_z(vel_i, era) + np.column_stack((
                -OMEGA_E * sat_inertial[:, 1], OMEGA_E * sat_inertial[:, 0],
                np.zeros(len(idx))))
            radial = sat_inertial / np.linalg.norm(sat_inertial, axis=1)[:, None]
            along = vel_inertial - radial * np.sum(radial * vel_inertial, axis=1)[:, None]
            along /= np.linalg.norm(along, axis=1)[:, None]
            normal = np.cross(radial, along)
            los = sat_inertial - field_send[idx]
            direction = los / np.linalg.norm(los, axis=1)[:, None]
            basis_proj[idx] = np.column_stack((np.sum(direction * radial, axis=1),
                                               np.sum(direction * along, axis=1),
                                               np.sum(direction * normal, axis=1)))
            log(f"Geometry {sat_name} {year}: {good.sum():,}/{len(idx):,} covered")

    err = model - df["model_range_m"].to_numpy()
    finite = valid_all & np.isfinite(err)
    validation = {
        "n_compared": int(finite.sum()),
        "median_abs_error_m": float(np.median(np.abs(err[finite]))),
        "p99_abs_error_m": float(np.percentile(np.abs(err[finite]), 99)),
        "max_abs_error_m": float(np.max(np.abs(err[finite]))),
        "rms_error_m": float(np.sqrt(np.mean(err[finite] ** 2))),
    }
    log(f"Model-range reproduction: {validation}")
    if validation["p99_abs_error_m"] > 1e-4 or validation["max_abs_error_m"] > 1e-3:
        raise RuntimeError(f"Stored model ranges not reproduced within tolerance: {validation}")

    # Restrict both observed and simulated estimators to the identical valid mask.
    df = df.loc[valid_all].copy().reset_index(drop=True)
    keep_arrays = {k: v[valid_all] for k, v in
                   {"send": send, "recv": recv, "sat": sat,
                    "field_send": field_send, "field_recv": field_recv,
                    "field_sat": field_sat, "basis_proj": basis_proj}.items()}
    t = df["epoch"].to_numpy(dtype="datetime64[us]").astype("int64") / 1e6
    block = np.floor((t - SATURDAY_UNIX) / WEEK_S).astype(np.int32)
    block_mid = SATURDAY_UNIX + (block + 0.5) * WEEK_S
    tn = (t - block_mid) / WEEK_S
    direction = keep_arrays["sat"] - keep_arrays["send"]
    R = np.linalg.norm(direction, axis=1)
    direction /= R[:, None]
    direction_inertial = keep_arrays["field_sat"] - keep_arrays["field_send"]
    R_inertial = np.linalg.norm(direction_inertial, axis=1)
    direction_inertial /= R_inertial[:, None]
    if not np.allclose(R_inertial, R, rtol=0, atol=1e-6):
        raise RuntimeError("Inertial and ECEF uplink ranges differ beyond numerical tolerance")
    # Sort by filter block so projectors operate on contiguous arrays.
    order = np.lexsort((df["station"].to_numpy(), df["satellite"].to_numpy(), t, block))
    df = df.iloc[order].reset_index(drop=True)
    for k in keep_arrays:
        keep_arrays[k] = keep_arrays[k][order]
    block, tn, R, direction = block[order], tn[order], R[order], direction[order]
    direction_inertial = direction_inertial[order]
    h_sat = np.column_stack((keep_arrays["basis_proj"],
                             keep_arrays["basis_proj"] * tn[:, None], np.ones(len(df))))
    h_geo = np.column_stack((direction, R / (R_E_KM * 1000.0)))
    h_geo_inertial = np.column_stack((direction_inertial, R / (R_E_KM * 1000.0)))
    counts_before = pd.read_csv(INPUT_CSV, usecols=["epoch_utc", "satellite", "residual_m"])
    ep = pd.to_datetime(counts_before["epoch_utc"], format="mixed", utc=True)
    counts_before = counts_before[(ep.dt.year >= 2016) & (ep.dt.year <= 2025)
                                  & (counts_before["residual_m"].abs() < 0.5)]
    expected = counts_before.groupby("satellite").size().to_dict()
    actual = df.groupby("satellite").size().to_dict()
    coverage = {s: {"expected": int(expected.get(s, 0)), "included": int(actual.get(s, 0)),
                    "fraction": float(actual.get(s, 0) / expected[s]) if expected.get(s, 0) else None}
                for s in SATELLITES}
    arrays = {
        "epoch_unix": t[order], "station": df["station"].to_numpy(dtype=np.int32),
        "sat_idx": df["satellite"].map(SAT_IDX).to_numpy(dtype=np.int8),
        "year": df["year"].to_numpy(dtype=np.int16), "block": block,
        "send_km": (keep_arrays["field_send"] / 1000).astype(np.float32),
        "sat_km": (keep_arrays["field_sat"] / 1000).astype(np.float32),
        "recv_km": (keep_arrays["field_recv"] / 1000).astype(np.float32),
        "h_sat": h_sat.astype(np.float32), "h_geo": h_geo.astype(np.float32),
        "h_geo_inertial": h_geo_inertial.astype(np.float32),
        "range_km": (R / 1000).astype(np.float32),
        "residual_m": df["residual_m"].to_numpy(dtype=np.float64),
        "source_csv_size": np.asarray(INPUT_CSV.stat().st_size),
        "source_csv_mtime_ns": np.asarray(INPUT_CSV.stat().st_mtime_ns),
        "geometry_version": np.asarray(GEOMETRY_VERSION),
        "coverage_json": np.asarray(json.dumps(coverage)),
        "range_validation_json": np.asarray(json.dumps(validation)),
    }
    np.savez(GEOMETRY_NPZ, **arrays)
    log(f"Wrote geometry cache {GEOMETRY_NPZ.name}: {len(df):,} rows")
    return arrays


def load_geometry(rebuild: bool = False) -> dict[str, np.ndarray]:
    if (not rebuild and GEOMETRY_NPZ.exists()):
        with np.load(GEOMETRY_NPZ, allow_pickle=False) as z:
            if (int(z["geometry_version"]) == GEOMETRY_VERSION
                    and int(z["source_csv_size"]) == INPUT_CSV.stat().st_size
                    and int(z["source_csv_mtime_ns"]) == INPUT_CSV.stat().st_mtime_ns):
                log(f"Loading validated geometry cache {GEOMETRY_NPZ.name}")
                return {k: z[k] for k in z.files}
            log("Geometry cache is stale; rebuilding")
    return build_geometry()


@dataclass
class PairLayout:
    codes: np.ndarray
    i1: np.ndarray
    i2: np.ndarray
    n_pair: int
    counts: np.ndarray
    km: np.ndarray
    bin_of_pair: np.ndarray
    canonical_pc: pd.DataFrame


def make_pair_layout(recs: pd.DataFrame, pc: pd.DataFrame) -> PairLayout:
    grouped = recs.groupby(["s1", "s2"], sort=True)
    keys = list(grouped.groups)
    key_to_code = {k: i for i, k in enumerate(keys)}
    codes = np.asarray([key_to_code[k] for k in zip(recs["s1"], recs["s2"])], dtype=np.int32)
    counts = np.bincount(codes, minlength=len(keys))
    km = np.asarray([float(group["km"].iloc[0]) for _, group in grouped])
    bin_of_pair = np.searchsorted(BINS, km, side="right") - 1
    return PairLayout(codes, recs["i1"].to_numpy(dtype=np.int32),
                      recs["i2"].to_numpy(dtype=np.int32), len(keys), counts,
                      km, bin_of_pair, pc)


def layout_bin_stats(layout: PairLayout, cell_mean: np.ndarray) -> dict[str, dict]:
    x, y = cell_mean[layout.i1], cell_mean[layout.i2]
    c, n = layout.codes, layout.counts
    sx = np.bincount(c, weights=x, minlength=layout.n_pair)
    sy = np.bincount(c, weights=y, minlength=layout.n_pair)
    sxx = np.bincount(c, weights=x * x, minlength=layout.n_pair)
    syy = np.bincount(c, weights=y * y, minlength=layout.n_pair)
    sxy = np.bincount(c, weights=x * y, minlength=layout.n_pair)
    with np.errstate(invalid="ignore", divide="ignore"):
        num = sxy - sx * sy / n
        den = np.sqrt((sxx - sx * sx / n) * (syy - sy * sy / n))
        r = np.where((n >= 3) & (den > 0), num / den, np.nan)
    out = {}
    for bi, label in enumerate(BIN_LABELS):
        sel = (layout.bin_of_pair == bi) & np.isfinite(r)
        if sel.sum() >= s27.MIN_PAIRS_PER_DISTANCE_BIN:
            out[label] = {"mean_correlation": float(np.mean(r[sel])),
                          "n_pairs": int(sel.sum()),
                          "median_correlation": float(np.median(r[sel])),
                          "std_correlation": float(np.std(r[sel], ddof=1))}
    return out


class CanonicalEstimator:
    def __init__(self, g: dict[str, np.ndarray]):
        iso = pd.to_datetime(g["epoch_unix"], unit="s", utc=True)
        df = pd.DataFrame({"epoch_utc": iso, "station": g["station"],
                           "satellite": np.asarray(SATELLITES)[g["sat_idx"]],
                           "residual_m": g["residual_m"]})
        self.df = df
        coords = {int(k): v for k, v in json.loads(
            (ROOT / "results" / "outputs" / "station_coordinates.json").read_text()).items()}
        cell = s27.build_cells(df).reset_index(drop=True)
        self.cell_mean_observed = cell["mean"].to_numpy()
        keys = pd.MultiIndex.from_arrays([
            iso.floor("15min"), df["satellite"], df["station"]])
        cell_keys = pd.MultiIndex.from_frame(cell[["time_bin", "satellite", "station"]])
        self.obs_cell = cell_keys.get_indexer(keys)
        if np.any(self.obs_cell < 0):
            raise RuntimeError("Observation-to-cell mapping failed")
        stations = sorted(df["station"].unique())
        station_map = {s: i for i, s in enumerate(stations)}
        self.obs_station = df["station"].map(station_map).to_numpy(dtype=np.int32)
        self.n_station = len(stations)
        self.obs_count = np.bincount(self.obs_cell, minlength=len(cell))
        self.layouts = {}
        self.observed = {}
        self.recs = {}
        for mode, channel in (("same", "same_satellite"), ("cross", "cross_satellite")):
            recs = s27.collect_pair_records(cell, mode, coords)
            pc = s27.pair_correlations(recs)
            layout = make_pair_layout(recs, pc)
            self.layouts[channel] = layout
            self.recs[channel] = recs
            canonical = s27.bin_stats(pc)
            fast = layout_bin_stats(layout, self.cell_mean_observed)
            if canonical.keys() != fast.keys():
                raise RuntimeError(f"Pair-engine bin mismatch in {mode}")
            for b in canonical:
                if not math.isclose(canonical[b]["mean_correlation"],
                                    fast[b]["mean_correlation"], rel_tol=0, abs_tol=2e-12):
                    raise RuntimeError(f"Pair-engine correlation mismatch in {mode} {b}")
            self.observed[channel] = canonical
        self.n_cells = len(cell)
        log(f"Canonical estimator validated: {len(df):,} rows, {len(cell):,} cells, "
            f"{len(self.recs['same_satellite']):,} same and "
            f"{len(self.recs['cross_satellite']):,} cross pair records")

    def evaluate(self, values: np.ndarray) -> dict[str, dict[str, dict]]:
        station_mean = np.bincount(self.obs_station, weights=values,
                                   minlength=self.n_station) / np.bincount(
                                       self.obs_station, minlength=self.n_station)
        debiased = values - station_mean[self.obs_station]
        cell_mean = np.bincount(self.obs_cell, weights=debiased,
                                minlength=self.n_cells) / self.obs_count
        return {channel: layout_bin_stats(layout, cell_mean)
                for channel, layout in self.layouts.items()}


class JointFilter:
    def __init__(self, g: dict[str, np.ndarray], joint: bool = True,
                 geo_key: str = "h_geo"):
        self.q_blocks: list[tuple[np.ndarray, np.ndarray]] = []
        self.joint = joint
        self.geo_key = geo_key
        if joint and geo_key not in g:
            raise KeyError(f"Unknown shared geocentre design: {geo_key}")
        blocks = g["block"]
        edges = np.flatnonzero(np.r_[True, blocks[1:] != blocks[:-1], True])
        rank_total = 0
        for a, b in zip(edges[:-1], edges[1:]):
            block_slice = slice(int(a), int(b))
            subsets = [np.arange(a, b, dtype=np.int32)] if joint else [
                a + local for local in (np.flatnonzero(g["sat_idx"][block_slice] == s)
                                       for s in range(len(SATELLITES))) if len(local)]
            for idx in subsets:
                n = len(idx)
                X = np.zeros((n, 7 * len(SATELLITES) + 4), dtype=np.float64)
                sat = g["sat_idx"][idx]
                rows = np.arange(n)[:, None]
                cols = 7 * sat[:, None] + np.arange(7)[None, :]
                X[rows, cols] = g["h_sat"][idx]
                if joint:
                    X[:, -4:] = g[geo_key][idx]
                norm = np.linalg.norm(X, axis=0)
                active = norm > 1e-12
                X = X[:, active] / norm[active]
                u, s, _ = np.linalg.svd(X, full_matrices=False)
                keep = s > (s[0] * 1e-10 if len(s) else np.inf)
                q = np.ascontiguousarray(u[:, keep], dtype=np.float32)
                self.q_blocks.append((idx, q))
                rank_total += q.shape[1]
        self.rank_total = int(rank_total)
        self.n_blocks = len(self.q_blocks)
        label = f"Joint ({geo_key})" if joint else "Per-satellite"
        log(f"{label} orbit projectors: {self.n_blocks} blocks/channels, "
            f"total retained rank {self.rank_total}")

    def apply(self, values: np.ndarray) -> np.ndarray:
        out = np.asarray(values, dtype=np.float64).copy()
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            for idx, q in self.q_blocks:
                v = out[idx]
                q64 = q.astype(np.float64)
                out[idx] = v - q64 @ (q64.T @ v)
        return out


def integrate_leg(a: np.ndarray, b: np.ndarray, kv: np.ndarray, ph: np.ndarray) -> np.ndarray:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        ka = a64 @ kv.T + ph
        kb = b64 @ kv.T + ph
    dk = kb - ka
    mean = np.cos(0.5 * (ka + kb)) * np.sinc(dk / (2 * np.pi))
    return np.linalg.norm(b64 - a64, axis=1) * mean.sum(axis=1) * math.sqrt(2 / len(kv))


def eval_field(pts: np.ndarray, kv: np.ndarray, ph: np.ndarray) -> np.ndarray:
    pts64 = np.asarray(pts, dtype=np.float64)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        phase = pts64 @ kv.T + ph
    return np.cos(phase).sum(axis=1) * math.sqrt(2 / len(kv))


def propagate_components(g: dict[str, np.ndarray], lam: float, realization: int,
                         chunk: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    # One frozen base draw per realization; scales are paired sensitivity arms.
    rng = np.random.default_rng(BASE_SEED + realization)
    radial = np.abs(rng.normal(0.0, 1.0, size=N_MODES)) * math.sqrt(3) / lam
    dirs = rng.normal(size=(N_MODES, 3))
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    kv = radial[:, None] * dirs
    ph = rng.uniform(0, 2 * np.pi, N_MODES)
    opt = np.empty(len(g["block"]), dtype=np.float64)
    clk = np.empty_like(opt)
    for a in range(0, len(opt), chunk):
        b = min(a + chunk, len(opt))
        send, sat = g["send_km"][a:b], g["sat_km"][a:b]
        recv, R = g["recv_km"][a:b], g["range_km"][a:b]
        opt[a:b] = integrate_leg(send, sat, kv, ph) + integrate_leg(sat, recv, kv, ph)
        clk[a:b] = 0.5 * R * (eval_field(send, kv, ph) + eval_field(recv, kv, ph))
    return opt, clk


def summarize_profiles(profiles: list[dict], estimator: CanonicalEstimator) -> dict:
    out = {}
    for channel in ("same_satellite", "cross_satellite"):
        channel_out = {}
        for label in BIN_LABELS:
            vals = np.asarray([p[channel].get(label, {}).get("mean_correlation", np.nan)
                               for p in profiles])
            counts = np.asarray([p[channel].get(label, {}).get("n_pairs", 0) for p in profiles])
            finite = vals[np.isfinite(vals)]
            if len(finite):
                channel_out[label] = {
                    "mean_r": float(finite.mean()),
                    "mc_std_of_bin_mean": float(finite.std(ddof=1)) if len(finite) > 1 else 0.0,
                    "mc_sem_of_bin_mean": float(finite.std(ddof=1) / math.sqrt(len(finite))) if len(finite) > 1 else 0.0,
                    "n_realizations": int(len(finite)),
                    "min_realization_r": float(finite.min()),
                    "max_realization_r": float(finite.max()),
                    "n_pair_realizations": int(counts.sum()),
                    "realization_values": [float(v) for v in vals],
                }
        out[channel] = channel_out
    return out


def mean_vector(scan: dict, channel: str) -> dict[str, float]:
    return {b: scan[channel][b]["mean_r"] for b in BIN_LABELS if b in scan[channel]}


def negative(scan: dict, channel: str, labels: list[str]) -> bool:
    return all(label in scan[channel] and scan[channel][label]["mean_r"] < 0 for label in labels)


def positive(scan: dict, channel: str, labels: list[str]) -> bool:
    return all(label in scan[channel] and scan[channel][label]["mean_r"] > 0 for label in labels)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-mc", type=int, default=12)
    ap.add_argument("--pilot", action="store_true", help="Two realizations and a separate pilot JSON")
    ap.add_argument("--rebuild-geometry", action="store_true")
    ap.add_argument("--resummarize", action="store_true", help="Re-evaluate gates on existing operator_scans JSON")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    n_mc = 2 if args.pilot else args.n_mc
    if n_mc < 2:
        raise ValueError("At least two Monte Carlo realizations are required")
    output = Path(args.output) if args.output else (
        OUT_JSON.with_name(OUT_JSON.stem + "_pilot.json") if args.pilot else OUT_JSON)
    start = time.time()
    g = load_geometry(args.rebuild_geometry)
    coverage = json.loads(str(g["coverage_json"]))
    range_validation = json.loads(str(g["range_validation_json"]))
    total_expected = sum(v["expected"] for v in coverage.values())
    total_included = sum(v["included"] for v in coverage.values())
    coverage_pass = bool(
        total_included / total_expected >= MIN_TOTAL_COVERAGE
        and all(coverage[s]["expected"] > 0 for s in SATELLITES)
        and all(coverage[s]["fraction"] >= MIN_PER_SATELLITE_COVERAGE for s in SATELLITES))
    if not coverage_pass:
        log(f"WARNING: registered real-epoch coverage gate fails: {coverage}")
    estimator = CanonicalEstimator(g)
    joint_filter = JointFilter(g, joint=True, geo_key="h_geo")
    inertial_geo_filter = JointFilter(g, joint=True, geo_key="h_geo_inertial")
    per_sat_filter = JointFilter(g, joint=False)
    if args.resummarize and output.exists():
        prev = json.loads(output.read_text())
        scans = prev["operator_scans"]
        n_mc = int(prev.get("n_monte_carlo", n_mc))
        log(f"Loaded existing {n_mc}-realization operator_scans from {output.name}")
    else:
        profile_store = {name: [] for name in
                         ("joint_lam1862", "joint_lam3210", "joint_lam4200",
                          "joint_lam3210_fixed_snr0p8", "clock_only_joint_lam3210",
                          "unfiltered_lam3210", "per_sat_lam3210",
                          "joint_inertial_geo_lam3210")}
        for realization in range(n_mc):
            primary_filtered = None
            for lam, name in ((1862.0, "joint_lam1862"), (3210.0, "joint_lam3210"),
                              (4200.0, "joint_lam4200")):
                opt, clk = propagate_components(g, lam, realization)
                filtered = joint_filter.apply(opt - clk)
                profile_store[name].append(estimator.evaluate(filtered))
                if lam == 3210.0:
                    primary_filtered = filtered
                    profile_store["unfiltered_lam3210"].append(estimator.evaluate(opt - clk))
                    profile_store["per_sat_lam3210"].append(estimator.evaluate(per_sat_filter.apply(opt - clk)))
                    profile_store["joint_inertial_geo_lam3210"].append(
                        estimator.evaluate(inertial_geo_filter.apply(opt - clk)))
                    profile_store["clock_only_joint_lam3210"].append(estimator.evaluate(joint_filter.apply(-clk)))
            rng = np.random.default_rng(BASE_SEED + 100000 + realization)
            std = float(np.std(primary_filtered))
            noise = rng.normal(0, std / NOISE_SNR, len(primary_filtered))
            profile_store["joint_lam3210_fixed_snr0p8"].append(estimator.evaluate(primary_filtered + noise))
            log(f"Completed realization {realization + 1}/{n_mc} ({time.time() - start:.1f}s elapsed)")

        scans = {name: summarize_profiles(profiles, estimator) for name, profiles in profile_store.items()}
    primary = scans["joint_lam3210"]
    lam4200 = scans["joint_lam4200"]
    lam1862 = scans["joint_lam1862"]
    noise = scans["joint_lam3210_fixed_snr0p8"]
    clock = scans["clock_only_joint_lam3210"]
    obs_cross = estimator.observed["cross_satellite"]
    obs_same = estimator.observed["same_satellite"]
    control, mid_far, far = BIN_LABELS[:4], BIN_LABELS[5:7], BIN_LABELS[5:]
    short_signs = positive(primary, "cross_satellite", control)
    same_signs = positive(primary, "same_satellite", control)
    clock_control = positive(clock, "cross_satellite", control)
    far_turnover_3210 = negative(primary, "cross_satellite", mid_far)
    short_4200 = positive(lam4200, "cross_satellite", control)
    far_turnover_4200 = negative(lam4200, "cross_satellite", far)
    near_1862 = positive(lam1862, "cross_satellite", control)
    noise_near = positive(noise, "cross_satellite", control)
    noise_far = negative(noise, "cross_satellite", mid_far)

    pred_profile = mean_vector(primary, "cross_satellite")
    turnover_ordering = bool(
        np.mean([pred_profile[b] for b in control]) > 0.03
        and np.mean([pred_profile[b] for b in mid_far]) < -0.01
        and np.mean([obs_cross[b]["mean_correlation"] for b in control]) > 0.04
        and obs_cross["7500-10000km"]["mean_correlation"] < 0.0
        and obs_cross["10000-15000km"]["mean_correlation"] < 0.0
    )
    noise_profile = mean_vector(noise, "cross_satellite")
    common = [b for b in BIN_LABELS if b in noise_profile and b in obs_cross]
    differences = np.asarray([noise_profile[b] - obs_cross[b]["mean_correlation"] for b in common])
    amplitude_rmse = float(np.sqrt(np.mean(differences ** 2))) if len(differences) else None
    amplitude_max = float(np.max(np.abs(differences))) if len(differences) else None
    amplitude_pass = bool(len(common) == len(BIN_LABELS)
                          and amplitude_rmse <= AMPLITUDE_RMSE_TOLERANCE
                          and amplitude_max <= AMPLITUDE_MAX_ABS_TOLERANCE)
    # Pair records and cell membership are fixed by the actual mask and shared by
    # observed and simulated values, so channel-mix equivalence is exact.
    full_mix_pass = bool(set(g["sat_idx"].tolist()) == set(range(len(SATELLITES)))
                         and estimator.n_cells > 0
                         and all(len(estimator.recs[c]) > 0 for c in estimator.recs))
    gates = {
        "real_epoch_coverage": coverage_pass,
        "stored_model_range_reproduced": True,
        "canonical_estimator_reproduced_on_observed_mask": True,
        "full_observed_satellite_channel_mix": full_mix_pass,
        "joint_lam3210_cross_positive_0_to_3000km": short_signs,
        "joint_lam3210_same_positive_0_to_3000km": same_signs,
        "clock_only_short_cross_positive_control": clock_control,
        "joint_lam3210_cross_negative_5000_to_10000km": far_turnover_3210,
        "joint_lam4200_cross_positive_0_to_3000km": short_4200,
        "joint_lam4200_cross_negative_5000_to_15000km": far_turnover_4200,
        "joint_lam1862_cross_positive_0_to_3000km": near_1862,
        "fixed_snr0p8_cross_positive_0_to_3000km": noise_near,
        "fixed_snr0p8_cross_negative_5000_to_10000km": noise_far,
        "short_positive_to_long_negative_turnover_reproduced": turnover_ordering,
        "fixed_snr0p8_descriptive_profile_amplitude_agreement": amplitude_pass,
    }
    short_pass = bool(coverage_pass and full_mix_pass and short_signs and same_signs and clock_control)
    full_pass = bool(all(gates.values()))
    status = "PASS" if full_pass else ("PARTIAL" if short_pass else "FAIL")
    out = {
        "step": "step_3_4_real_epoch_optical_propagation",
        "status": status,
        "run_type": "pilot" if args.pilot else "production",
        "closure_level": "real_epoch_full_mix_forward_morphology" if full_pass else (
            "real_epoch_short_baseline_diagnostic" if short_pass else "failed_real_epoch_forward_test"),
        "range_operator_derived": True,
        "physical_amplitude_derived": False,
        "real_epoch_validation": coverage_pass,
        "full_observed_satellite_channel_mix_validation": full_mix_pass,
        "formal_ilrs_observation_weights_used": False,
        "ilrs_pod_rerun": False,
        "n_monte_carlo": n_mc,
        "design": {
            "epochs": "actual filtered Step-2.1 normal points, 2016-2025 inclusive",
            "satellites": list(SATELLITES),
            "sp3_ids": SP3_IDS,
            "filter": "Saturday-aligned 7-day blocks; 7 orbit columns/satellite + shared 3D geocentre + global scale",
            "maximum_joint_columns": 7 * len(SATELLITES) + 4,
            "field": "isotropic random-phase plane waves in the bounce-time inertial frame; frozen half-normal radial spectrum; 192 modes",
            "coordinate_frames": "ECEF for measured ranges and primary geocentre/scale columns; bounce-time inertial coordinates for field/path evaluation; inertial SP3 velocity plus omega x r for orbit-state columns",
            "geocentre_projector_audit": "joint_inertial_geo_lam3210 applies the Step-3.3 inertial-line-of-sight shared geocentre design to the identical primary signal; it is diagnostic and does not replace the frozen primary gates",
            "spectral_scales_km": {"primary": 3210.0, "sensitivity": [1862.0, 4200.0]},
            "noise": "inherited fixed iid Gaussian global post-fit SNR=0.80 diagnostic; not empirical CRD noise",
            "estimator": "Step-2.7 global station debiasing, 15-minute cells, per-pair Pearson, min 3 records and 3 pairs/bin, unweighted bin means",
            "amplitude_gate": {
                "quantity": "fixed-SNR cross-satellite eight-bin profile minus observed same-mask profile",
                "rmse_tolerance": AMPLITUDE_RMSE_TOLERANCE,
                "max_absolute_tolerance": AMPLITUDE_MAX_ABS_TOLERANCE,
                "scope": "descriptive correlation-amplitude agreement only; not a physical field-amplitude derivation or calibrated chi-square",
            },
            "coverage_thresholds": {"total": MIN_TOTAL_COVERAGE, "per_satellite": MIN_PER_SATELLITE_COVERAGE},
            "seeds": {"base": BASE_SEED, "noise_offset": 100000},
        },
        "coverage": coverage,
        "total_coverage": {"expected": total_expected, "included": total_included,
                           "fraction": total_included / total_expected},
        "model_range_validation": range_validation,
        "filter_validation": {"joint_blocks": joint_filter.n_blocks,
                              "joint_total_retained_rank": joint_filter.rank_total,
                              "joint_inertial_geocentre_blocks": inertial_geo_filter.n_blocks,
                              "joint_inertial_geocentre_total_retained_rank": inertial_geo_filter.rank_total,
                              "per_satellite_blocks_channels": per_sat_filter.n_blocks,
                              "per_satellite_total_retained_rank": per_sat_filter.rank_total},
        "estimator_validation": {
            "n_observations": int(len(g["block"])), "n_cells": estimator.n_cells,
            "n_bin_records_same": int(len(estimator.recs["same_satellite"])),
            "n_bin_records_cross": int(len(estimator.recs["cross_satellite"])),
            "observed_and_simulated_pairing_mask_identical": True,
        },
        "observed_same_mask": {"same_satellite": obs_same, "cross_satellite": obs_cross},
        "operator_scans": scans,
        "verdict": {
            "short_baseline_diagnostic_pass": short_pass,
            "full_morphology_pass": full_pass,
            "gates": gates,
            "fixed_snr0p8_profile_rmse": amplitude_rmse,
            "fixed_snr0p8_profile_max_abs_difference": amplitude_max,
        },
        "scope_limits": [
            "The field covariance, spectral scales, unit amplitude, and fixed SNR are chosen inputs.",
            "The joint filter is an ILRS-like forward estimator, not an ILRS POD rerun.",
            "No formal CRD/ILRS observation weights are claimed or used.",
            "Monte Carlo errors describe independent field realizations, not all observational systematics.",
        ],
        "provenance": {
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "geometry_cache_sha256": sha256(GEOMETRY_NPZ),
            "input_residuals_sha256": sha256(INPUT_CSV),
            "geometry_cache": str(GEOMETRY_NPZ),
            "elapsed_seconds": time.time() - start,
        },
    }
    output.write_text(json.dumps(out, indent=2) + "\n")
    log(f"Wrote {output} (status={status})")
    print(f"{'Bin':14s} {'Observed':>10s} {'3210':>10s} {'1862':>10s} {'4200':>10s} {'SNR0.8':>10s} {'Clock':>10s}")
    for b in BIN_LABELS:
        def val(scan):
            return scan["cross_satellite"].get(b, {}).get("mean_r", float("nan"))
        ob = obs_cross.get(b, {}).get("mean_correlation", float("nan"))
        print(f"{b:14s} {ob:+10.4f} {val(primary):+10.4f} {val(lam1862):+10.4f} "
              f"{val(lam4200):+10.4f} {val(noise):+10.4f} {val(clock):+10.4f}")
    print(json.dumps(gates, indent=2))
    return 0 if status in {"PASS", "PARTIAL"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
