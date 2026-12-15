#!/usr/bin/env python3
"""Isolate Step 3.3's weekly-pair estimator from Step 2.7's decade-pair estimator.

Both estimators are applied to identical real-epoch signals and observation masks.
The weekly result is a labelled diagnostic, never a replacement for the canonical
observed estimator or the frozen Step 3.4 scientific gates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "steps"))
import step_2_7_orbit_commonmode_control as s27  # noqa: E402
import step_3_4_real_epoch_optical_propagation as s34  # noqa: E402

OUT = ROOT / "results" / "outputs" / "step_3_4_estimator_timescale_audit.json"


class WeeklyPairEstimator:
    """Per-station-pair Pearson within each week, then equal-weight week means."""

    def __init__(self, estimator: s34.CanonicalEstimator):
        cell = s27.build_cells(estimator.df).reset_index(drop=True)
        if len(cell) != estimator.n_cells:
            raise RuntimeError("Weekly audit cell layout differs from canonical estimator")
        times = np.sort(cell["time_bin"].unique())
        time_unix = pd.DatetimeIndex(times).asi8.astype(np.float64) / 1e9
        tb_block = np.floor((time_unix - s34.SATURDAY_UNIX) / s34.WEEK_S).astype(np.int32)
        self.min_block = int(tb_block.min())
        self.n_blocks = int(tb_block.max() - self.min_block + 1)
        self.layouts = {}
        self.validation = {}
        for channel, layout in estimator.layouts.items():
            recs = estimator.recs[channel]
            rec_block = tb_block[recs["tb_i"].to_numpy(dtype=np.int32)] - self.min_block
            self.layouts[channel] = (layout, rec_block)

    def evaluate_cell_means(self, cell_mean: np.ndarray) -> dict[str, dict]:
        output = {}
        for channel, (layout, rec_block) in self.layouts.items():
            x, y = cell_mean[layout.i1], cell_mean[layout.i2]
            pair_code = layout.codes
            composite = pair_code * self.n_blocks + rec_block
            size = layout.n_pair * self.n_blocks
            n = np.bincount(composite, minlength=size)
            sx = np.bincount(composite, weights=x, minlength=size)
            sy = np.bincount(composite, weights=y, minlength=size)
            sxx = np.bincount(composite, weights=x * x, minlength=size)
            syy = np.bincount(composite, weights=y * y, minlength=size)
            sxy = np.bincount(composite, weights=x * y, minlength=size)
            with np.errstate(invalid="ignore", divide="ignore"):
                num = sxy - sx * sy / n
                den = np.sqrt((sxx - sx * sx / n) * (syy - sy * sy / n))
                r = np.where((n >= 3) & (den > 0), num / den, np.nan)
            # Expand record-level pair/block indices to the flattened
            # (pair, week) correlation array indexed by `composite`.
            pb_pair = np.repeat(np.arange(layout.n_pair, dtype=np.int32), self.n_blocks)
            pb_block = np.tile(np.arange(self.n_blocks, dtype=np.int32), layout.n_pair)
            pair_bin = layout.bin_of_pair[pb_pair]
            block_bin = pb_block * len(s34.BIN_LABELS) + pair_bin
            finite = np.isfinite(r) & (pair_bin >= 0) & (pair_bin < len(s34.BIN_LABELS))
            if channel not in self.validation:
                candidates = np.flatnonzero(finite)
                selected = candidates[np.linspace(0, len(candidates) - 1,
                                                  min(24, len(candidates))).astype(int)]
                errors = []
                for flat_index in selected:
                    pair_index = int(flat_index // self.n_blocks)
                    block_index = int(flat_index % self.n_blocks)
                    selected_records = ((pair_code == pair_index)
                                        & (rec_block == block_index))
                    direct = float(np.corrcoef(x[selected_records], y[selected_records])[0, 1])
                    errors.append(abs(direct - r[flat_index]))
                max_error = float(max(errors))
                self.validation[channel] = {
                    "n_direct_pair_week_pearson_checks": int(len(errors)),
                    "max_abs_vectorized_minus_direct": max_error,
                }
                if max_error > 1e-12:
                    raise RuntimeError(f"Weekly pair-engine mismatch in {channel}: {max_error}")
            bb_size = self.n_blocks * len(s34.BIN_LABELS)
            counts = np.bincount(block_bin[finite], minlength=bb_size)
            sums = np.bincount(block_bin[finite], weights=r[finite], minlength=bb_size)
            channel_out = {}
            for bi, label in enumerate(s34.BIN_LABELS):
                sl = slice(bi, bb_size, len(s34.BIN_LABELS))
                selected = counts[sl] >= s27.MIN_PAIRS_PER_DISTANCE_BIN
                weekly_means = sums[sl][selected] / counts[sl][selected]
                if len(weekly_means):
                    channel_out[label] = {
                        "mean_r": float(np.mean(weekly_means)),
                        "n_weeks": int(len(weekly_means)),
                        "n_pair_weeks": int(np.sum(counts[sl][selected])),
                        "std_weekly_profile": float(np.std(weekly_means, ddof=1)) if len(weekly_means) > 1 else 0.0,
                    }
            output[channel] = channel_out
        return output


def observation_cell_means(estimator: s34.CanonicalEstimator, values: np.ndarray) -> np.ndarray:
    counts = np.bincount(estimator.obs_station, minlength=estimator.n_station)
    station_mean = np.bincount(estimator.obs_station, weights=values,
                               minlength=estimator.n_station) / counts
    debiased = values - station_mean[estimator.obs_station]
    return np.bincount(estimator.obs_cell, weights=debiased,
                       minlength=estimator.n_cells) / estimator.obs_count


def summarize_weekly(profiles: list[dict]) -> dict:
    out = {}
    for channel in ("same_satellite", "cross_satellite"):
        channel_out = {}
        for label in s34.BIN_LABELS:
            vals = [p[channel].get(label, {}).get("mean_r", np.nan) for p in profiles]
            finite = np.asarray([v for v in vals if np.isfinite(v)])
            if len(finite):
                channel_out[label] = {
                    "mean_r": float(np.mean(finite)),
                    "realization_values": vals,
                    "std_r": float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0,
                }
        out[channel] = channel_out
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-mc", type=int, default=12)
    args = ap.parse_args()
    if args.n_mc < 2:
        raise ValueError("At least two Monte Carlo realizations are required")
    g = s34.load_geometry()
    estimator = s34.CanonicalEstimator(g)
    weekly = WeeklyPairEstimator(estimator)
    filters = {
        "joint_ecef_geo_lam3210": s34.JointFilter(g, joint=True, geo_key="h_geo"),
        "joint_inertial_geo_lam3210": s34.JointFilter(g, joint=True, geo_key="h_geo_inertial"),
    }
    canonical_profiles = {name: [] for name in filters}
    weekly_profiles = {name: [] for name in filters}
    for realization in range(args.n_mc):
        opt, clk = s34.propagate_components(g, 3210.0, realization)
        signal = opt - clk
        for name, filt in filters.items():
            filtered = filt.apply(signal)
            canonical_profiles[name].append(estimator.evaluate(filtered))
            weekly_profiles[name].append(weekly.evaluate_cell_means(
                observation_cell_means(estimator, filtered)))
        s34.log(f"Estimator-timescale realization {realization + 1}/{args.n_mc}")

    observed_weekly = weekly.evaluate_cell_means(estimator.cell_mean_observed)
    # Descriptive sign summaries only; this audit creates no new scientific gate.
    diagnostic_summary = {}
    for name, profiles in weekly_profiles.items():
        diagnostic_summary[name] = {
            "mean_cross_negative_0_to_5000km": all(
                np.mean([p["cross_satellite"][b]["mean_r"] for p in profiles]) < 0
                for b in s34.BIN_LABELS[:5]),
            "realizations_cross_negative_all_0_to_5000km": int(sum(
                all(p["cross_satellite"][b]["mean_r"] < 0 for b in s34.BIN_LABELS[:5])
                for p in profiles)),
            "mean_same_positive_0_to_3000km": all(
                np.mean([p["same_satellite"][b]["mean_r"] for p in profiles]) > 0
                for b in s34.BIN_LABELS[:4]),
        }
    out = {
        "step": "step_3_4_estimator_timescale_audit",
        "status": "DIAGNOSTIC",
        "n_monte_carlo": args.n_mc,
        "reason": "Step 3.3 computes each station-pair correlation within one seven-day realization; canonical Step 2.7/3.4 accumulates each pair over 2016-2025.",
        "scope": "Same decade-static primary field, filtered observations, station debiasing, pair mask, and distance bins; only correlation accumulation timescale changes",
        "weekly_estimator": "Pearson per station pair per Saturday-aligned week; require 3 records and 3 station pairs per week/bin; unweighted mean of weekly bin means",
        "not_a_replacement_for_canonical_estimator": True,
        "observed_weekly": observed_weekly,
        "observed_canonical": estimator.observed,
        "independent_pair_week_validation": weekly.validation,
        "diagnostic_summary": diagnostic_summary,
        "canonical_scans": {name: s34.summarize_profiles(profiles, estimator)
                            for name, profiles in canonical_profiles.items()},
        "weekly_scans": {name: summarize_weekly(profiles) for name, profiles in weekly_profiles.items()},
        "provenance": {
            "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "step_3_4_script_sha256": hashlib.sha256(Path(s34.__file__).read_bytes()).hexdigest(),
            "geometry_cache_sha256": s34.sha256(s34.GEOMETRY_NPZ),
        },
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"{'Bin':14s} {'ObsDecade':>10s} {'ObsWeek':>10s} {'ECEFDecade':>11s} {'ECEFWeek':>10s} {'InertWeek':>10s}")
    for label in s34.BIN_LABELS:
        od = estimator.observed["cross_satellite"].get(label, {}).get("mean_correlation", math.nan)
        ow = observed_weekly["cross_satellite"].get(label, {}).get("mean_r", math.nan)
        ed = out["canonical_scans"]["joint_ecef_geo_lam3210"]["cross_satellite"].get(label, {}).get("mean_r", math.nan)
        ew = out["weekly_scans"]["joint_ecef_geo_lam3210"]["cross_satellite"].get(label, {}).get("mean_r", math.nan)
        iw = out["weekly_scans"]["joint_inertial_geo_lam3210"]["cross_satellite"].get(label, {}).get("mean_r", math.nan)
        print(f"{label:14s} {od:+10.4f} {ow:+10.4f} {ed:+11.4f} {ew:+10.4f} {iw:+10.4f}")
    print(f"Wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
