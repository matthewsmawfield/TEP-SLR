#!/usr/bin/env python3
"""Two-leg path/fit diagnostic for the Step 2.7 cross-satellite estimator.

This is a conditional propagation-kernel test, NOT a derivation of an SLR
range perturbation from the conformal TEP action. Null rays are conformally
invariant: a path integral of a conformal field alone is not a physical
flight-time observable. The candidate range kernel below must be replaced
by a derived clock/endpoint/history transfer before it can predict TEP.

For this diagnostic, the field has positive-semidefinite sinc-family spatial
covariance by construction (random plane waves). Its hypothesized range
response is the sum of the retarded uplink and downlink line integrals.
Moving satellite and rotating stations are evaluated at bounce and emission/
reception respectively. A six-column circular-orbit tangent least-squares
fit tests whether shared orbit adjustment produces the observed morphology.
The statistic uses Step 2.7's 15-minute cells, per-station de-biasing,
canonical cross-satellite station-pair Pearson r, and geodesic bins.
"""

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R_E = 6371.0
R_S = 12271.0
C = 299792.458  # km/s
N = math.sqrt(398600.4418 / R_S**3)
OMEGA_E = 7.2921159e-5
BINS = [0, 500, 1000, 2000, 3000, 5000, 7500, 10000, 15000]


def plane_waves(rng, crossing, n_waves=192):
    k = np.abs((math.pi / crossing) *
               (1 + 0.35 * rng.normal(size=n_waves)))
    directions = rng.normal(size=(n_waves, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    return k[:, None] * directions, rng.uniform(0, 2 * math.pi, n_waves)


def integrate_leg(a, b, field):
    """Exact integral of sum cos(k.x+phase) on straight segments in km."""
    kv, phase = field
    ka = np.einsum("ij,kj->ik", a, kv) + phase
    kb = np.einsum("ij,kj->ik", b, kv) + phase
    dk = kb - ka
    # sin difference / dk = cos(midpoint) * sinc(dk/2); stable at dk=0.
    mean = np.cos((ka + kb) / 2) * np.sinc(dk / (2 * np.pi))
    return np.linalg.norm(b - a, axis=-1) * mean.sum(axis=-1) * math.sqrt(2 / len(kv))


def orbit_basis(phase, inclination, node):
    radial = np.array([math.cos(phase), math.sin(phase) * math.cos(inclination),
                       math.sin(phase) * math.sin(inclination)])
    tangent = np.array([-math.sin(phase), math.cos(phase) * math.cos(inclination),
                        math.cos(phase) * math.sin(inclination)])
    normal = np.cross(radial, tangent)
    ct, st = math.cos(node), math.sin(node)
    rot = np.array([[ct, -st, 0], [st, ct, 0], [0, 0, 1]])
    return np.stack([rot @ radial, rot @ tangent, rot @ normal])


def stations():
    coords = json.loads((ROOT / "results/outputs/station_coordinates.json").read_text())
    ids = sorted(coords, key=int)
    lat = np.radians([coords[i]["lat"] for i in ids])
    lon = np.radians([coords[i]["lon"] for i in ids])
    xyz = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon),
                    np.sin(lat)], axis=1)
    return ids, xyz * R_E, lat, lon


def station_position(xyz, t):
    ct, st = math.cos(OMEGA_E * t), math.sin(OMEGA_E * t)
    return np.column_stack([ct * xyz[:, 0] - st * xyz[:, 1],
                            st * xyz[:, 0] + ct * xyz[:, 1], xyz[:, 2]])


def one_realization(rng, xyz, lat, lon, crossing, days, step, fit_orbit):
    field = plane_waves(rng, crossing)
    times = np.arange(0, days * 86400, step)
    per_sat = []
    for inclination in (math.radians(110), math.radians(53), math.radians(70)):
        node, phase0 = rng.uniform(0, 2 * math.pi, 2)
        rows = []
        for t in times:
            basis = orbit_basis(phase0 + N * t, inclination, node)
            sat = R_S * basis[0]
            sta = station_position(xyz, t)
            los = sat - sta
            dist = np.linalg.norm(los, axis=1)
            elev = np.arcsin(np.clip(np.sum(los * sta, axis=1) / (dist * R_E), -1, 1))
            visible = np.flatnonzero(elev > math.radians(20))
            if not len(visible):
                continue
            # Bounce at t; fixed-point light-time correction is O(v/c)^2.
            tau = dist[visible] / C
            send = np.array([station_position(xyz[i:i+1], t - dt)[0]
                             for i, dt in zip(visible, tau)])
            recv = np.array([station_position(xyz[i:i+1], t + dt)[0]
                             for i, dt in zip(visible, tau)])
            ss = np.broadcast_to(sat, send.shape)
            signal = integrate_leg(send, ss, field) + integrate_leg(ss, recv, field)
            direction = los[visible] / dist[visible, None]
            projection = np.einsum("ij,kj->ik", direction, basis)
            h = np.column_stack([projection, projection * ((t - times.mean()) /
                                                            (days * 86400))])
            for i, value, design in zip(visible, signal, h):
                rows.append((int(t), int(i), float(value), design))
        if not rows:
            per_sat.append([])
            continue
        values = np.array([r[2] for r in rows])
        design = np.array([r[3] for r in rows])
        if fit_orbit:
            values -= np.einsum("ij,j->i", design,
                                np.linalg.lstsq(design, values, rcond=1e-10)[0])
        per_sat.append([(r[0], r[1], float(v)) for r, v in zip(rows, values)])

    # Match Step 2.7: subtract one global mean per station, then form cells.
    station_values = defaultdict(list)
    for rows in per_sat:
        for _, i, v in rows:
            station_values[i].append(v)
    biases = {i: float(np.mean(v)) for i, v in station_values.items()}
    cells = defaultdict(list)
    for sat, rows in enumerate(per_sat):
        for t, i, v in rows:
            cells[(t // 900, sat, i)].append(v - biases[i])
    epochs = defaultdict(dict)
    for (epoch, sat, i), values in cells.items():
        epochs[epoch][(sat, i)] = float(np.mean(values))

    # Canonical physical pairs, ordered by satellite label (as Step 2.7).
    pairs = defaultdict(lambda: ([], []))
    for cell in epochs.values():
        sats = defaultdict(list)
        for (sat, i), v in cell.items():
            sats[sat].append((i, v))
        for sa in range(len(per_sat)):
            for sb in range(sa + 1, len(per_sat)):
                for i, va in sats[sa]:
                    for j, vb in sats[sb]:
                        if i == j:
                            continue
                        a, b = (va, vb) if i < j else (vb, va)
                        x, y = pairs[min(i, j), max(i, j)]
                        x.append(a)
                        y.append(b)

    results = defaultdict(list)
    for (i, j), (x, y) in pairs.items():
        if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
            continue
        # Haversine/geodesic, not the chord length used in the early prototype.
        cosang = np.clip(np.sin(lat[i]) * np.sin(lat[j]) +
                         np.cos(lat[i]) * np.cos(lat[j]) * np.cos(lon[i] - lon[j]), -1, 1)
        km = R_E * math.acos(cosang)
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            if lo <= km < hi:
                results[f"{lo}-{hi}km"].append(float(np.corrcoef(x, y)[0, 1]))
                break
    return {key: (float(np.mean(values)), len(values))
            for key, values in results.items() if len(values) >= 3}


def main():
    ids, xyz, lat, lon = stations()
    observed = json.loads((ROOT / "results/outputs/step_2_7_orbit_commonmode_control.json").read_text())
    observed = observed["control_A_cross_satellite_pairing"]["cross_satellite"]["distance_binned"]
    models = {}
    for crossing in (3421.0, 3947.0):
        for fit in (False, True):
            rng = np.random.default_rng(20261208)
            realizations = [one_realization(rng, xyz, lat, lon, crossing, 2, 300, fit)
                            for _ in range(12)]
            key = f"{int(crossing)}km_{'orbit_fit' if fit else 'pre_fit'}"
            models[key] = {}
            for bin_name in observed:
                vals = [r[bin_name][0] for r in realizations if bin_name in r]
                counts = [r[bin_name][1] for r in realizations if bin_name in r]
                models[key][bin_name] = {"mean_r": float(np.mean(vals)) if vals else None,
                                         "sd_realizations": float(np.std(vals)) if vals else None,
                                         "n_realizations": len(vals),
                                         "mean_pairs": float(np.mean(counts)) if counts else 0}
            print(key, {b: round(v["mean_r"], 3) if v["mean_r"] is not None else None
                        for b, v in models[key].items()}, flush=True)
    out = {"status": "conditional_propagation_kernel_diagnostic_not_derived_TEP",
           "caveat": "A purely conformal null ray has no direct open-path delay. This path "
                     "kernel is hypothetical until a clock/endpoint/history coupling is derived.",
           "station_count": len(ids), "days_per_realization": 2, "step_seconds": 300,
           "n_realizations": 12,
           "observed": {b: v["mean_correlation"] for b, v in observed.items()},
           "models": models}
    target = ROOT / "results/outputs/step_3_2_retarded_path.json"
    target.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
