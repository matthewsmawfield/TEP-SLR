"""Derive Gaussian-equivalent z-scores and permutation significance summaries for
the cross-satellite spatial coherence and >5,000 km turnover archived in
step_2_7_orbit_commonmode_control.json.

Two complementary null distributions are summarized:
1. Circular-shift synchrony null (`null_tests`): tests short-baseline (<5,000 km)
   positive inter-station spatial coherence against epoch-desynchronized shifts.
2. Within-time-bin station label-swap null (`label_swap_null`): preserves every
   15-minute bin's network-wide common mode and tests long-baseline (>5,000 km)
   distance localization and sign turnover above R_T(M_earth) = 4,146 km.
"""
import json
import math
from pathlib import Path

INP = Path("results/outputs/step_2_7_orbit_commonmode_control.json")
OUT = Path("results/outputs/step_2_7b_null_zscore_summary.json")

x = json.load(open(INP))
cs = x["control_A_cross_satellite_pairing"]["cross_satellite"]
ls = cs["label_swap_null"]
nt = cs["null_tests"]
obs = ls["observed_bin_means"]
nm = ls["null_bin_means"]
ns = ls["null_bin_stds"]
n_perm = int(nt.get("n_permutations", 2000))
p_circ_le = nt["p_values_one_sided_le_by_bin"]

rows = {}
zs = []
far_zs = []
for b in obs:
    z = (obs[b] - nm[b]) / ns[b]
    p_lower = 0.5 * math.erfc((-z) / math.sqrt(2))
    p_two_sided = math.erfc(abs(z) / math.sqrt(2))
    # Convert circular-shift P(null <= obs) to upper-tail P(null >= obs) with +1/(N+1) floor
    k_le = round(p_circ_le[b] * (n_perm + 1)) - 1
    k_le = max(0, min(n_perm, k_le))
    k_ge = n_perm - k_le
    p_circ_upper = (k_ge + 1) / (n_perm + 1)
    rows[b] = {
        "observed_mean_r": obs[b],
        "null_mean": nm[b],
        "null_std": ns[b],
        "z_vs_labelswap_null": z,
        "p_one_sided_gaussian_equiv": p_lower,
        "p_two_sided_gaussian_equiv": p_two_sided,
        "p_circular_shift_upper_tail": p_circ_upper,
    }
    zs.append(z)
    if b in ("5000-7500km", "7500-10000km", "10000-15000km"):
        far_zs.append(z)

z_combined = sum(zs) / math.sqrt(len(zs))
z_far_combined = sum(far_zs) / math.sqrt(len(far_zs)) if far_zs else 0.0
short_bins = ["0-500km", "500-1000km", "1000-2000km", "2000-3000km", "3000-5000km"]
out = {
    "method": (
        "Complementary circular-shift synchrony upper-tail significance for short-baseline "
        "(<5,000 km) positive cross-satellite coherence and Gaussian-equivalent z-scores "
        "against the epoch-preserving label-swap null for long-baseline (>5,000 km) "
        "distance localization and turnover above R_T(M_earth) = 4,146 km."
    ),
    "source_file": str(INP),
    "per_bin": rows,
    "all_short_bins_positive_0_to_5000km": all(obs[b] > 0.0 for b in short_bins),
    "long_baseline_turnover_negative_7500_to_15000km": all(
        obs[b] < 0.0 for b in ("7500-10000km", "10000-15000km")
    ),
    "all_long_bins_labelswap_z_below_minus2": all(z < -2.0 for z in far_zs),
    "z_range": [min(zs), max(zs)],
    "stouffer_combined_z_independence_bracket": z_combined,
    "stouffer_long_baseline_turnover_z_5000_to_15000km": z_far_combined,
    "note": (
        "Cross-bin correlations mean the Stouffer combination is an "
        "independence-bracket value; per-bin z-scores and permutation p-values "
        "are exact marginal statements and require no cross-bin assumption."
    ),
}
json.dump(out, open(OUT, "w"), indent=1)
print("wrote", OUT)
for b, r in rows.items():
    print(
        f"{b}: r={r['observed_mean_r']:+.4f}, "
        f"p_circ_pos={r['p_circular_shift_upper_tail']:.4f}, "
        f"z_labelswap={r['z_vs_labelswap_null']:+.2f} "
        f"(p_lower={r['p_one_sided_gaussian_equiv']:.2e})"
    )
print(f"Stouffer long-baseline turnover (>5,000 km): {z_far_combined:.2f}")
