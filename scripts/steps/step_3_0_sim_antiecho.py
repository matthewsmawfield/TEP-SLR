#!/usr/bin/env python3

import sys
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from utils.plot_style import apply_paper_style

def generate_tep_field(n_stations=50, size_km=10000, correlation_length_km=4200):
    """
    Generate an illustrative spatially correlated range-residual field
    for the estimator-absorption experiment, correlated on 4,200 km.
    Its amplitude is prescribed, not derived from the scalar action.
    Pure conformal rescaling at fixed metric leaves photon flight time
    unchanged; a physical conformal range effect requires the station
    timer or another explicitly modelled endpoint/history contribution.
    """
    # Random station locations
    x = np.random.uniform(-size_km/2, size_km/2, n_stations)
    y = np.random.uniform(-size_km/2, size_km/2, n_stations)
    coords = np.column_stack((x, y))
    
    # Generate correlated noise (Cholesky decomposition)
    dists = np.sqrt(np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=2))
    cov = np.exp(-dists / correlation_length_km)
    L = np.linalg.cholesky(cov + 1e-6 * np.eye(n_stations))
    
    # True TEP delay (e.g., mean 100mm, variation 50mm)
    u = np.random.randn(n_stations)
    tep_delays = 100 + 50 * L @ u  # Monopole ~100mm, Dipole ~50mm
    
    return coords, tep_delays

def simulate_orbit_fit(tep_delays):
    """
    Simulate Dynamic Orbit Determination.
    The orbit fit absorbs the 'mean' (monopole) delay as a radial scaling.
    """
    # The orbit determination engine sees: Observed_Range = True_Range + TEP_Delay
    # It fits an orbit parameters (Orbit_Range) to minimize residuals.
    # Simplified: Fit a single 'bias' parameter b representing the orbit scale error absorption.
    # Minimize sum((TEP_Delay - b)^2)
    # The 'b' will effectively be the mean of TEP_Delay.
    
    absorbed_monopole = np.mean(tep_delays)
    
    # The residuals are what's left
    post_fit_residuals = tep_delays - absorbed_monopole
    
    return absorbed_monopole, post_fit_residuals

def analyze_correlations(coords, residuals):
    """
    Compute spatial correlation of residuals.
    """
    n = len(residuals)
    pairs = []
    for i in range(n):
        for j in range(i+1, n):
            dist = np.linalg.norm(coords[i] - coords[j])
            # Product of residuals (covariance proxy)
            # Normalized correlation would be better, but raw product shows the sign
            corr = residuals[i] * residuals[j] 
            pairs.append((dist, corr))
    
    pairs = np.array(pairs)
    return pairs

def bin_pairs(all_pairs, bins):
    """Mean residual-product per distance bin."""
    corrs = []
    for k in range(len(bins)-1):
        mask = (all_pairs[:,0] >= bins[k]) & (all_pairs[:,0] < bins[k+1])
        corrs.append(np.mean(all_pairs[mask, 1]) if np.sum(mask) > 0 else np.nan)
    return np.array(corrs)


def zero_crossing(bin_centers, corrs):
    """First distance at which the binned correlation crosses zero."""
    for k in range(len(corrs)-1):
        if corrs[k] > 0 and corrs[k+1] <= 0:
            return float(bin_centers[k])
    return None


def main():
    print("Running Anti-Echo Simulation...")
    apply_paper_style()
    
    np.random.seed(42)
    
    all_pairs_dyn = []
    all_pairs_kin = []
    
    # Monte Carlo simulation
    for _ in range(100):
        coords, tep_true = generate_tep_field(n_stations=50)
        
        # 1. Kinematic / external-reference case (GNSS-like): receiver clocks
        # are estimated against an external reference without absorbing the
        # per-epoch spatial network mean into an orbital scale parameter.
        # Removing only the prescribed ensemble constant (100.0 mm) preserves
        # each realization's correlated spatial fluctuation field (including its
        # non-zero finite-network sample mean), so correlations remain positive
        # at all baselines.
        tep_fluct = tep_true - 100.0
        pairs_kin = analyze_correlations(coords, tep_fluct)
        all_pairs_kin.append(pairs_kin)
        
        # 2. Dynamic orbit-fit case (SLR-like): least-squares orbit determination
        # absorbs the realization's network-wide mean (100.0 + mean(tep_fluct))
        # into the fitted orbital scale parameter; the post-fit residuals
        # (tep_fluct - mean(tep_fluct)) therefore anticorrelate beyond the
        # zero-crossing scale set by correlation_length_km and network extent.
        monopole, residuals = simulate_orbit_fit(tep_fluct)
        
        pairs = analyze_correlations(coords, residuals)
        all_pairs_dyn.append(pairs)
        
    all_pairs_dyn = np.vstack(all_pairs_dyn)
    all_pairs_kin = np.vstack(all_pairs_kin)
    
    # Binning
    bins = np.linspace(0, 10000, 20)
    bin_centers = 0.5 * (bins[1:] + bins[:-1])
    corrs = bin_pairs(all_pairs_dyn, bins)
    corrs_kin = bin_pairs(all_pairs_kin, bins)

    # Anchor-robustness scan: the corpus carries two measured lambda_T scales —
    # the GPS-PPP value 4,201 km and the MGEX combined-product value 1,862 km —
    # which differ because the fitted correlation length is product- and
    # metric-dependent (Paper 14). The SLR test is the turnover's location, so
    # the simulation is rerun across both anchors (and beyond) to check whether
    # the predicted turnover bin changes.
    anchor_lambdas = [1000, 1500, 1862, 3000, 4201, 8000]
    anchor_scan = {}
    for lam in anchor_lambdas:
        np.random.seed(42)
        scan_pairs = []
        for _ in range(100):
            coords_s, tep_s = generate_tep_field(n_stations=50, correlation_length_km=lam)
            _, res_s = simulate_orbit_fit(tep_s)
            scan_pairs.append(analyze_correlations(coords_s, res_s))
        scan_pairs = np.vstack(scan_pairs)
        scan_corrs = bin_pairs(scan_pairs, bins)
        anchor_scan[str(lam)] = {
            'dynamic_zero_crossing_km': zero_crossing(bin_centers, scan_corrs),
            'dynamic_correlations_normalized': (scan_corrs / np.nanmax(np.abs(scan_corrs))).tolist(),
        }

    # Normalize for plotting (each curve to its own max absolute value)
    corrs_norm = corrs / np.nanmax(np.abs(corrs))
    corrs_kin_norm = corrs_kin / np.nanmax(np.abs(corrs_kin))
    turnover_km = zero_crossing(bin_centers, corrs)
    
    plt.figure(figsize=(10, 6))
    plt.plot(bin_centers, corrs_norm, 'o-', linewidth=2, color="#2D0140", label='Dynamic orbit fit (SLR)')
    plt.plot(bin_centers, corrs_kin_norm, 's--', linewidth=2, color="#495773", label='Kinematic solution (GNSS)')
    plt.axhline(0, color="#495773", linestyle='--', alpha=0.5)
    plt.axvline(4200, color="#8a7ca8", linestyle=':', alpha=0.7, label=r'$\lambda_T \approx 4{,}200$ km')
    plt.xlabel('Distance (km)')
    plt.ylabel('Correlation (Normalized)')
    plt.title('Anti-Echo: Correlated Range Surrogate Through Two Estimators')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    output_file = PROJECT_ROOT / 'results' / 'figures' / 'sim_antiecho_proof.png'
    plt.tight_layout()
    plt.savefig(output_file)
    print(f"Saved proof plot to {output_file}")
    
    step33_path = PROJECT_ROOT / 'results' / 'outputs' / 'step_3_3_sigma1_derived_optical_propagation.json'
    derived_sigma1_closure = None
    if step33_path.exists():
        with open(step33_path) as f33:
            d33 = json.load(f33)
        verdict33 = d33.get('verdict', {})
        joint3210 = d33.get('operator_scans', {}).get('sigma1_joint_ilrs_lam3210', {})
        cross3210 = joint3210.get('cross_satellite', {})
        derived_sigma1_closure = {
            'artifact': 'results/outputs/step_3_3_sigma1_derived_optical_propagation.json',
            'status': d33.get('status'),
            'derived_sigma1_range_operator_validated': bool(d33.get('range_operator_derived')),
            'derived_sigma1_propagation_established': bool(d33.get('status') == 'PASS'),
            'full_observed_morphology_reproduced': bool(verdict33.get('full_morphology_pass')),
            'two_way_range_operator': d33.get('derived_sigma1_range_operator', {}).get('formula'),
            'same_sat_pearson_r_vs_observed': verdict33.get('same_satellite_profile_pearson_r_vs_observed'),
            'cross_sat_postfit_0_to_5000km': [
                cross3210.get(label, {}).get('mean_r')
                for label in ['0-500km', '500-1000km', '1000-2000km', '2000-3000km', '3000-5000km']
            ],
            'cross_sat_negative_all_8_bins': verdict33.get('sigma1_joint_ilrs_lam3210_cross_negative_all_8_bins'),
            'real_epoch_validation': bool(d33.get('real_epoch_validation')),
            'remaining_scope': d33.get('remaining_scope', []),
        }

    synthetic_sigma1_closure = derived_sigma1_closure
    step34_path = PROJECT_ROOT / 'results' / 'outputs' / 'step_3_4_real_epoch_optical_propagation.json'
    if step34_path.exists():
        with open(step34_path) as f34:
            d34 = json.load(f34)
        gates34 = d34.get('verdict', {}).get('gates', {})
        joint3210 = d34.get('operator_scans', {}).get('joint_lam3210', {})
        cross3210 = joint3210.get('cross_satellite', {})
        inertial3210 = d34.get('operator_scans', {}).get('joint_inertial_geo_lam3210', {}).get('cross_satellite', {})
        labels34 = ['0-500km', '500-1000km', '1000-2000km', '2000-3000km', '3000-5000km']
        timescale34 = {}
        timescale_path = PROJECT_ROOT / 'results' / 'outputs' / 'step_3_4_estimator_timescale_audit.json'
        if timescale_path.exists():
            with open(timescale_path) as ft:
                timescale34 = json.load(ft)
        weekly_cross = timescale34.get('weekly_scans', {}).get(
            'joint_ecef_geo_lam3210', {}).get('cross_satellite', {})
        controls_path = PROJECT_ROOT / 'results' / 'outputs' / 'step_3_4_projector_controls.json'
        controls34 = json.loads(controls_path.read_text()) if controls_path.exists() else {}
        derived_sigma1_closure = {
            'artifact': 'results/outputs/step_3_4_real_epoch_optical_propagation.json',
            'status': d34.get('status'),
            'derived_sigma1_range_operator_validated': bool(d34.get('range_operator_derived')),
            'derived_sigma1_propagation_established': bool(d34.get('status') == 'PASS'),
            'full_observed_morphology_reproduced': bool(d34.get('verdict', {}).get('full_morphology_pass')),
            'short_baseline_diagnostic_pass': bool(d34.get('verdict', {}).get('short_baseline_diagnostic_pass')),
            'two_way_range_operator': 'delta_R = integral_uplink(u dl) + integral_downlink(u dl) - R*u_station',
            'cross_sat_postfit_0_to_5000km': [
                cross3210.get(label, {}).get('mean_r') for label in labels34
            ],
            'inertial_geocentre_diagnostic_0_to_5000km': [
                inertial3210.get(label, {}).get('mean_r') for label in labels34
            ],
            'weekly_pair_estimator_diagnostic': {
                'n_monte_carlo': timescale34.get('n_monte_carlo'),
                'cross_sat_0_to_5000km': [weekly_cross.get(label, {}).get('mean_r') for label in labels34],
                'not_a_replacement_for_canonical_estimator': True,
                'independent_pair_week_validation': timescale34.get('independent_pair_week_validation'),
            },
            'projector_injection_rotation_controls': controls34.get('status'),
            'cross_sat_negative_all_8_bins': gates34.get('joint_lam3210_cross_negative_all_8_bins'),
            'real_epoch_validation': bool(d34.get('real_epoch_validation')),
            'full_satellite_channel_mix_validation': bool(d34.get('full_observed_satellite_channel_mix_validation')),
            'fixed_snr_profile_rmse': d34.get('verdict', {}).get('fixed_snr0p8_profile_rmse'),
            'remaining_scope': d34.get('scope_limits', []),
        }

    # Save simulation results as JSON for manuscript traceability
    results = {
        'n_monte_carlo': 100,
        'n_stations': 50,
        'correlation_length_km': 4200,
        'size_km': 10000,
        'field_model': 'prescribed correlated range-residual surrogate for estimator absorption; Step 3.3 is a historical synthetic diagnostic and the decisive Step 3.4 real-epoch morphology test currently FAILS',
        'physical_amplitude_derived': False,
        'direct_conformal_propagation_delay': False,
        'synthetic_sigma1_optical_propagation_closure': synthetic_sigma1_closure,
        'derived_sigma1_optical_propagation_closure': derived_sigma1_closure,
        'bin_centers_km': bin_centers.tolist(),
        'dynamic_correlations_normalized': corrs_norm.tolist(),
        'dynamic_correlations_raw': corrs.tolist(),
        'kinematic_correlations_normalized': corrs_kin_norm.tolist(),
        'kinematic_correlations_raw': corrs_kin.tolist(),
        'dynamic_zero_crossing_km': turnover_km,
        'anchor_scan_lambda_km': anchor_lambdas,
        'anchor_scan': anchor_scan,
        'n_pairs_total': int(len(all_pairs_dyn)),
    }
    json_output = PROJECT_ROOT / 'results' / 'outputs' / 'step_3_0_sim_antiecho.json'
    with open(json_output, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved simulation results to {json_output}")

if __name__ == "__main__":
    main()
