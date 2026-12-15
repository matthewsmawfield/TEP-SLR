#!/usr/bin/env python3
"""Derived-propagation anti-echo simulation (upgrade of the step_3_0 surrogate).

step_3_0 prescribed the spatial correlation structure as a Gaussian random
field with an exponential kernel and removed only the network mean.  This
step instead derives the range-residual correlation structure from the
physical two-way optical measurement:

  1. The conformal fluctuation u(x) is a frozen spatial random field with
     correlation length lambda_T (anchored to the GNSS values) and an
     oscillatory positive-definite covariance — the Schur (elementwise)
     product of the three-dimensional sinc kernel j0(pi r / 2 lambda) =
     sin(pi r / 2 lambda)/(pi r / 2 lambda), whose first zero crossing
     sits at r = 2 lambda, and the exponential exp(-r / 3 lambda); both
     factors are valid covariance kernels in three dimensions, so their
     product is positive definite by the Schur product theorem.  The
     oscillatory factor produces the sign turnover beyond the zero
     crossing rather than a monotone exponential.  Frozen-field
     approximation is exact for the pass durations (minutes) versus
     coherence times.
  2. A two-way range measurement station->satellite->station compares the
     conformal state at the reflection point (satellite) against the two
     endpoint contacts.  The post-fit residual of the conformal
     contribution is the echo-difference structure

         r_i = u(x_sat) - (u(x_i,emis)+u(x_i,recv))/2  ~  u(x_sat) - u(x_i)

     for a frozen field.  The monopole cancels in the round trip: a uniform
     u contributes equally to endpoint and reflection terms.
  3. Orbit-estimation absorption: for each satellite arc, the mean residual
     over the network is absorbed into the orbit parameters (radial scale),
     so post-fit residuals are the echo differences minus their per-arc
     network mean.  This is the dominant absorption channel for slow
     conformal structure.
  4. Cross-satellite pairs share nothing except the field geometry; the
     predicted sign structure versus station-pair distance is the quantity
     compared against the observed step_2_7 morphology.

Monte Carlo over Gaussian field realizations on a shell geometry: stations
on Earth's surface, satellites at LAGEOS altitude, field covariance sampled
on the combined point set.  Output: predicted mean cross-satellite
correlation vs station-pair distance, same binning as step_2_7.
"""
import json
import math
from pathlib import Path

import numpy as np

RNG = np.random.default_rng(7)

RE = 6371.0  # km
SAT_ALT = 5900.0  # LAGEOS-ish, km
R_SAT = RE + SAT_ALT
LAMBDA_T = 4200.0  # km, GNSS PPP anchor (upper); sensitivity scan below
N_STAT = 46        # match SLR network size
N_SAT = 5
N_MC = 120
DIST_BINS = [0, 500, 1000, 2000, 3000, 5000, 7500, 10000, 15000]


def cov_matrix(P, lam):
    """Positive-definite oscillatory kernel: Schur (elementwise) product
    of the 3D-valid sinc kernel j0(pi r/(2 lam)), whose first zero
    crossing sits at r = 2 lam, and the 3D-valid exponential
    exp(-r/(3 lam)).  Both factors are valid covariance kernels in three
    dimensions, so their elementwise product is positive definite (Schur
    product theorem)."""
    D = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
    x = np.pi * D / (2.0 * lam)
    j0 = np.sin(x) / np.where(x == 0, 1.0, x)
    j0[D == 0] = 1.0
    return j0 * np.exp(-D / (3.0 * lam))


def sph2cart(lat, lon, r):
    return np.stack([r * np.cos(lat) * np.cos(lon),
                     r * np.cos(lat) * np.sin(lon),
                     r * np.sin(lat)], axis=-1)


def run_realization(lam):
    # stations: random on sphere (uniform); satellites: random directions
    u1 = RNG.uniform(-1, 1, N_STAT); ph = RNG.uniform(0, 2 * np.pi, N_STAT)
    lat_s = np.arcsin(u1)
    sta = sph2cart(lat_s, ph, RE)
    u2 = RNG.uniform(-1, 1, N_SAT); ph2 = RNG.uniform(0, 2 * np.pi, N_SAT)
    sat = sph2cart(np.arcsin(u2), ph2, R_SAT)

    P = np.vstack([sta, sat])
    C = cov_matrix(P, lam) + 1e-9 * np.eye(len(P))
    L = np.linalg.cholesky(C)
    u = L @ RNG.standard_normal(len(P))
    u_sta, u_sat = u[:N_STAT], u[N_STAT:]

    # visibility: station i ranges satellite j if elevation suffices -> use
    # simple geometric horizon: central angle < ~100 deg at LAGEOS altitude.
    # assign each satellite the stations in view at the epoch (random pass
    # geometry approximated by random subset weighted by proximity).
    echoes = {}  # (sat) -> dict station -> postfit residual
    for j in range(N_SAT):
        vis = []
        for i in range(N_STAT):
            cosang = np.dot(sta[i], sat[j]) / (RE * R_SAT)
            if cosang > 0.25:  # rough elevation cut
                vis.append(i)
        if len(vis) < 4:
            return None
        r_raw = {i: u_sat[j] - u_sta[i] for i in vis}
        mean_abs = np.mean(list(r_raw.values()))  # arc absorption
        echoes[j] = {i: r_raw[i] - mean_abs for i in vis}

    # cross-satellite station pairs sharing an epoch window: approximate by
    # pairing stations visible to different satellites at the same time.
    pair_r = []
    pair_d = []
    sats = list(echoes)
    for a in range(len(sats)):
        for b in range(a + 1, len(sats)):
            common_t = True  # same epoch window by construction
            for i, ri in echoes[sats[a]].items():
                for k, rk in echoes[sats[b]].items():
                    if i == k:
                        continue
                    d = float(np.linalg.norm(sta[i] - sta[k]))
                    pair_r.append((ri, rk))
                    pair_d.append(d)
    # correlations per pair over realizations is not defined within one
    # realization; instead collect per-(pair) products and accumulate
    return pair_r, pair_d


def main():
    out = {"lambda_scan": {}}
    for lam in (1862.0, 3421.0, LAMBDA_T):
        # accumulate product moments per bin across realizations
        num = {i: [] for i in range(len(DIST_BINS) - 1)}
        da = {i: [] for i in range(len(DIST_BINS) - 1)}
        db = {i: [] for i in range(len(DIST_BINS) - 1)}
        nused = 0
        for _ in range(N_MC):
            res = run_realization(lam)
            if res is None:
                continue
            nused += 1
            (ra, rd) = res
            for (x, y), d in zip(ra, rd):
                bi = np.searchsorted(DIST_BINS, d) - 1
                if 0 <= bi < len(DIST_BINS) - 1:
                    num[bi].append(x * y)
                    da[bi].append(x * x)
                    db[bi].append(y * y)
        rows = {}
        for bi in range(len(DIST_BINS) - 1):
            if len(num[bi]) > 50:
                r = float(np.mean(num[bi]) / math.sqrt(np.mean(da[bi]) * np.mean(db[bi])))
                rows[f"{DIST_BINS[bi]}-{DIST_BINS[bi+1]}km"] = {
                    "pred_corr": r, "n_products": len(num[bi])}
        out["lambda_scan"][str(lam)] = rows
    out["observed_step_2_7"] = {
        "0-500km": -0.0851, "500-1000km": -0.1308, "1000-2000km": -0.1176,
        "2000-3000km": -0.0593, "3000-5000km": -0.1453, "5000-7500km": -0.1044,
        "7500-10000km": -0.1579, "10000-15000km": -0.1404}
    out["note"] = ("correlation of single-epoch products across Monte Carlo "
                   "realizations; sign structure is the morphology prediction")
    json.dump(out, open("results/outputs/step_3_1_derived_propagation.json", "w"), indent=1)
    for lam, rows in out["lambda_scan"].items():
        print(f"lambda={lam}")
        for b, r in rows.items():
            obs = out["observed_step_2_7"].get(b)
            print(f"  {b:16s} pred {r['pred_corr']:+.3f}  obs {obs:+.3f}")


if __name__ == "__main__":
    main()
