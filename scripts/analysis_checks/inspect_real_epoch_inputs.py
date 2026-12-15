#!/usr/bin/env python3
"""Read-only inspection of cached inputs for the real-epoch SLR forward test."""
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "steps"))
import step_2_1_slr_residuals as s21  # noqa: E402


class EphemerisUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "SatelliteEphemeris":
            return s21.SatelliteEphemeris
        return super().find_class(module, name)


def load_pickle(path):
    with path.open("rb") as handle:
        return EphemerisUnpickler(handle).load()


def main():
    orbit_root = ROOT / "data/slr/products/orbits/sp3"
    for sat in ("lageos1", "lageos2", "etalon1", "etalon2", "lares"):
        for year in (2016, 2020, 2025):
            path = orbit_root / sat / f"merged_v2_{sat}_{year}0101_{year}1231.pkl"
            if not path.exists():
                print(f"{sat} {year}: NO MERGED CACHE")
                continue
            eph = load_pickle(path)
            dt = np.diff(eph.epochs)
            print(
                f"{sat} {year}: epochs={len(eph.epochs):,}, "
                f"positions={eph.pos_m.shape}, velocities={eph.vel_m_per_s is not None}, "
                f"median_dt={np.median(dt):.1f}s, max_dt={np.max(dt):.1f}s"
            )

    columns = ["epoch_utc", "station", "satellite", "residual_m", "model_range_m", "elevation_deg"]
    df = pd.read_csv(ROOT / "results/outputs/step_2_1_slr_residuals.csv", usecols=columns)
    df["epoch"] = pd.to_datetime(df["epoch_utc"], format="mixed", utc=True)
    df = df[(df["epoch"].dt.year >= 2016) & (df["residual_m"].abs() < 0.5)]
    print(f"Filtered 2016-2025 rows: {len(df):,}")
    print("Rows by satellite:")
    print(df.groupby("satellite").size().to_string())
    print("Rows by year:")
    print(df.groupby(df["epoch"].dt.year).size().to_string())
    print("Model-range sanity (metres):")
    print(df.groupby("satellite")["model_range_m"].agg(["min", "median", "max"]).to_string())


if __name__ == "__main__":
    main()
