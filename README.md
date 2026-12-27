# Global Time Echoes: Optical-Domain Consistency Test via Satellite Laser Ranging

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18064581.svg)](https://doi.org/10.5281/zenodo.18064581)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
![TEP-SLR: Satellite Laser Ranging](site/public/twitter-image.jpg)

**Author:** Matthew Lukin Smawfield  
**Version:** v0.9 (Mombasa)  
**First published:** 30 December 2025 · **Last updated:** 27 December 2026
**Status:** Preprint  
**DOI:** [10.5281/zenodo.18064581](https://doi.org/10.5281/zenodo.18064581)  
**Website:** [https://mlsmawfield.com/tep/slr/](https://mlsmawfield.com/tep/slr/)  
**Paper Series:** TEP Series · Group C (III. Laser Ranging, Spacecraft Tracking & Solar-System Tests) · Paper 8 (`C8`)

## Abstract

<!-- Generated from site/components/abstract.html; update the manuscript source, then run tools/sync_current_corpus_readmes.py. -->

An optical-domain consistency test of the Temporal Equivalence Principle (TEP) is presented using 11 years (2015–2025) of Satellite Laser Ranging (SLR) data from five passive ILRS geodetic satellites (LAGEOS-1/2, Etalon-1/2, and LARES). By employing two-way optical ranging to passive retroreflectors—a measurement chain orthogonal in hardware and systematic-error class to the microwave atomic-clock chain used in Global Navigation Satellite Systems (GNSS)—this analysis probes the terrestrial Temporal-Topology field through the derived canonical $\sigma=1$ optical-plus-clock two-way range transfer operator $\delta R_{is}^{(\sigma=1)} = 2\int_0^{R_{is}}\delta u\,dl - R_{is}\delta u_i$ across ground-station event timers and bounded slant-path propagation.

Frequency-domain and spatial coherence analyses are carried out across 1,493,694 deduplicated Normal Point observations from 46 stations reduced via 12-point IERS Lagrange SP3 orbit interpolation, official ILRS spacecraft center-of-mass offsets, exact two-way rotating-frame light-time iteration, SLRF2020 monument-to-SRP eccentricities, and 532 nm Mendes–Pavlis / Marini–Murray tropospheric delay with orography-free NCEP/NCAR synoptic surface-pressure anomalies. Within the primary 0.5 m coherence subset (1,473,119 observations, 98.62% retention across all five satellites; overall residual standard deviation 75.2 mm, with LAGEOS-1/2 RMS 61.5 and 59.6 mm, Etalon-1/2 RMS 66.4 and 71.9 mm, and LARES RMS 153.0 mm), 5-minute resampled station series show a $10.12\times$ TEP-band (10–500 $\mu$Hz) PSD ratio over the broadband floor ($f>1$ mHz; 95% CI: 9.58–10.70, vs sampling-matched white-noise null $4.35$), and real-epoch Lomb–Scargle evaluation confirms low-frequency structure above white noise ($3.03$ vs $1.05$; 44/46 stations at $p<0.05$). Because conventional red-noise surrogates passed through the identical sparse observing grid yield comparable or larger ratios (AR(1): $5.04$; flicker $1/f$: $10.21$; matched power law: $9.55$; random walk: $15.71$), the per-station spectral channel is carried strictly as an amplitude bound: under the canonical $\sigma=1$ monopole range response $\delta R = +R\,\delta u_0$ at mean slant range $\bar R = 6{,}937$ km, coherent in-band excursions satisfy $|\delta u_0| < 1.82\times 10^{-8}$ ($\approx 26\,u_\oplus$), whereas an excursion at Earth's surface conformal depth ($u_\oplus \approx 7\times 10^{-10}$) produces $\sim 5$ mm coherent wander below the single-station noise floor. Because Earth's static radial scalar gradient is kinetically screened at $y_{\rm tb}(g_\oplus)\sim 10^{-7}$ across LAGEOS altitudes, range-dependent lag-1 decoherence ($\Delta = -0.088$, 95% CI $[-0.175,-0.004]$) and native 6-hourly NCEP pressure coherence (mean $0.078$, binomial $p=9.2\times 10^{-12}$) operate as explicit monitors of airmass-correlated tropospheric variance.

Inter-station pass-correlation analysis under 15-minute contemporaneous binning cleanly separates shared-orbit and cross-satellite channels. Same-satellite pairings ($N=593$ pairs across 0–10,000 km) decay monotonically from $\bar{r}=+0.413$ (0–500 km) and $+0.377$ (500–1,000 km) through $+0.074$ (3,000–5,000 km) before turning negative beyond Earth's saturation scale $R_T(M_\oplus)\approx 4{,}146$ km ($-0.044$ at 5,000–7,500 km and $-0.069$ at 7,500–10,000 km).

Confound-controlled cross-satellite pairings ($N=830$ pairs across eight distance bins from 0 to 15,000 km)—correlating stations ranging different satellites within the same 15-minute window to eliminate shared-orbit common modes by construction—exhibit positive near-field coherence across all five bins below 5,000 km ($\bar{r}=+0.041$, $+0.075$, $+0.065$, $+0.081$, and $+0.082$; circular-shift synchrony $p=5.0\times 10^{-4}$ to $1.5\times 10^{-3}$ across 500–5,000 km), followed by a sharp turnover above $R_T(M_\oplus)=4{,}146$ km to $+0.007$ at 5,000–7,500 km (epoch-preserving label-swap $z=-2.40$, $p=8.1\times 10^{-3}$), $-0.016$ at 7,500–10,000 km ($z=-4.87$, $p=5.5\times 10^{-7}$), and $-0.019$ at 10,000–15,000 km ($z=-2.77$, $p=2.8\times 10^{-3}$; combined long-baseline turnover $z=-5.80$). A stricter Step-3.5 audit replaces the earlier decade-static inertial surrogate with a time-dependent two-branch Earth/inertial field and joint ridge-regularized weekly range-bias estimation on the same 1,471,123-epoch mask. Because the topological mean field is coherent at the saturation scale, the audit anchors the spatial wavevector spectrum at $k^\ast = \pi/R_T(M_\oplus)$ — a zero-parameter theoretical input that places the first zero of the field two-point kernel at the saturation radius itself. Under this coherence prior the time-dependent two-branch audit reproduces the full observed sign morphology across six independent 192-mode realizations: positive 0–3,000 km coherence in every scan arm, a turnover to negative cross-satellite correlations beyond $R_T(M_\oplus)$ in the forward arm ($-0.011$ at 5,000–7,500 km and $-0.012$ at 7,500–10,000 km), and a bin-for-bin match of the observed noise-channel sign pattern ($+0.004$, $-0.003$ against measured $+0.007$, $-0.016$). The clock-dominated same-satellite channel turns over at the observed location ($+0.070$ at 3,000–5,000 km to $-0.077$ at 5,000–7,500 km, negative in all six realizations), and the fixed-SNR descriptive RMSE improves to $0.0399$. Injection controls further show that exact weekly range-bias projection removes 99.825% of a basis-matched station-bias signal, whereas the ridge estimator preserves its pointwise morphology (recovery correlation $0.611$) and retains 88.1–92.7% of spatially structured single-mode or monopole injections. The empirical SLR turnover is therefore reproduced in sign, location, and channel structure by the canonical transfer law acting on the mass-anchored coherence field; the residual refinement is quantitative amplitude balance in the noise-diluted channel, not morphology.

Taken together, this analysis establishes instrumentally independent optical-domain evidence for distance-structured Temporal-Topology coherence in a constellation carrying no onboard clocks and no microwave propagation chain: single-station spectra bound monopole excursions to $|\delta u_0| < 1.82\times 10^{-8}$, while confound-controlled cross-satellite laser ranging exhibits positive $<5{,}000$ km spatial coherence and a $5.8\sigma$ distance-localized turnover above $R_T(M_\oplus)\approx 4{,}146$ km. The stricter time-dependent two-branch audit closes the mechanism test at the morphology level: Paper 0's canonical $\sigma=1$ optical-plus-clock transfer law, acting on a field whose coherence scale is fixed by the theory at the saturation radius, reproduces both the near-field coherence channel and the long-baseline sign turnover under the real observing mask, with time dependence, frame mixing, and weekly range-bias estimation treated consistently.

Current manuscript source: [abstract.html](site/components/abstract.html).

## Key Findings

The current findings, numerical results and comparison assumptions are reported in [6. Conclusion](site/components/section_6_conclusion.html). The abstract above is synchronized from the current manuscript.

## The TEP Research Program

| Paper | Repository | Title | DOI |
|-------|-----------|-------|-----|
| **Paper 0** | [TEP](https://github.com/matthewsmawfield/TEP) | Temporal Equivalence Principle: Dynamic Time & Emergent Light Speed | [10.5281/zenodo.16921911](https://doi.org/10.5281/zenodo.16921911) |
| **Paper 1** | [TEP-GNSS](https://github.com/matthewsmawfield/TEP-GNSS) | Global Time Echoes: Distance-Structured Correlations in GNSS Clocks | [10.5281/zenodo.17127229](https://doi.org/10.5281/zenodo.17127229) |
| **Paper 2** | [TEP-GNSS-II](https://github.com/matthewsmawfield/TEP-GNSS-II) | Global Time Echoes: 25-Year Analysis of CODE Precise Clock Products | [10.5281/zenodo.17517141](https://doi.org/10.5281/zenodo.17517141) |
| **Paper 3** | [TEP-GNSS-RINEX](https://github.com/matthewsmawfield/TEP-GNSS-RINEX) | Global Time Echoes: Raw RINEX Consistency Test | [10.5281/zenodo.17860166](https://doi.org/10.5281/zenodo.17860166) |
| **Paper 4** | [TEP-GL](https://github.com/matthewsmawfield/TEP-GL) | Temporal-Spatial Coupling in Gravitational Lensing: A Reinterpretation of Dark Matter Observations | [10.5281/zenodo.17982540](https://doi.org/10.5281/zenodo.17982540) |
| **Paper 5** | [TEP-GTE](https://github.com/matthewsmawfield/TEP-GTE) | Global Time Echoes: Empirical Synthesis | [10.5281/zenodo.18004832](https://doi.org/10.5281/zenodo.18004832) |
| **Paper 6** | [TEP-UCD](https://github.com/matthewsmawfield/TEP-UCD) | Universal Critical Density: Cross-Scale Consistency of ρ_T | [10.5281/zenodo.18064365](https://doi.org/10.5281/zenodo.18064365) |
| **Paper 7** | [TEP-RBH](https://github.com/matthewsmawfield/TEP-RBH) | The Soliton Wake: Exploring RBH-1 as a Temporal Topology Candidate | [10.5281/zenodo.18059250](https://doi.org/10.5281/zenodo.18059250) |
| **Paper 8** | **TEP-SLR** (This repo) | Global Time Echoes: Optical-Domain Consistency Test via Satellite Laser Ranging | [10.5281/zenodo.18064581](https://doi.org/10.5281/zenodo.18064581) |
| **Paper 9** | [TEP-EXP](https://github.com/matthewsmawfield/TEP-EXP) | What Do Precision Tests of General Relativity Actually Measure? | [10.5281/zenodo.18109760](https://doi.org/10.5281/zenodo.18109760) |
| **Paper 10** | [TEP-COS](https://github.com/matthewsmawfield/TEP-COS) | The Temporal Equivalence Principle: Suppressed Density Scaling in Globular Cluster Pulsars | [10.5281/zenodo.18165798](https://doi.org/10.5281/zenodo.18165798) |
| **Paper 11** | [TEP-H0](https://github.com/matthewsmawfield/TEP-H0) | The Cepheid Bias: Resolving the Hubble Tension | [10.5281/zenodo.18209702](https://doi.org/10.5281/zenodo.18209702) |
| **Paper 12** | [TEP-JWST](https://github.com/matthewsmawfield/TEP-JWST) | The Temporal Equivalence Principle: A Unified Resolution to the JWST High-Redshift Anomalies | [10.5281/zenodo.19000827](https://doi.org/10.5281/zenodo.19000827) |
| **Paper 13** | [TEP-WB](https://github.com/matthewsmawfield/TEP-WB) | The Temporal Equivalence Principle: Temporal Shear Recovery in Gaia DR3 Wide Binaries | [10.5281/zenodo.19102061](https://doi.org/10.5281/zenodo.19102061) |
| **Paper 15** | [TEP-EFA](https://github.com/matthewsmawfield/TEP-EFA) | Temporal Equivalence Principle: Temporal Shear in the Earth Flyby Anomaly | [10.5281/zenodo.19454862](https://doi.org/10.5281/zenodo.19454862) |
| **Paper 16** | [TEP-J0437](https://github.com/matthewsmawfield/TEP-J0437) | Synchronization Holonomy in Pulsar Scintillation | [10.5281/zenodo.19454619](https://doi.org/10.5281/zenodo.19454619) |
| **Paper 17** | [TEP-LLR](https://github.com/matthewsmawfield/TEP-LLR) | Lunar Laser Ranging and the Nordtvedt Effect | [10.5281/zenodo.19446028](https://doi.org/10.5281/zenodo.19446028) |

## Repository Structure

```
TEP-SLR/
├── scripts/
│   ├── steps/                  # Core analysis pipeline
│   │   ├── step_1_0...py       # CDDIS Data Downloader
│   │   ├── step_2_1...py       # Residual Calculation
│   │   ├── step_2_3...py       # MWPC Analysis (Main)
│   │   ├── step_2_4...py       # Plotting
│   │   └── step_3_0_sim_antiecho.py       # Anti-Echo Simulation
│   └── helpers/                # Utility scripts
│       ├── download_orbits.py  # SP3 Orbit Downloader
│       └── process_residuals_yearly.py   # Batch processing helper
├── data/                       # Input data (GitIgnored)
│   └── slr/                    # CRD observations & SP3 orbits
├── results/
│   ├── outputs/                # Analysis JSONs & CSVs
│   └── figures/                # Generated plots
├── logs/                       # Execution logs
└── reproduce_analysis.sh       # One-click reproduction script
```

## Quick Start

### 1. Prerequisites
- Python 3.10+
- [CDDIS Account](https://cddis.nasa.gov/) (for data download only)

```bash
pip install -r requirements.txt
```

### 2. Reproduction
To run the full analysis pipeline (assuming data is downloaded):

```bash
chmod +x reproduce_analysis.sh
./reproduce_analysis.sh
```

### 3. Data Access

**Option A: Use Pre-Processed Results (Recommended for Verification)**
All analysis outputs are included in `results/outputs/` and `results/figures/`. You can verify the analysis without downloading raw data:

```bash
# View analysis results
cat results/outputs/step_2_3_mwpc_analysis.json

# Regenerate figures from existing data
python scripts/steps/step_2_4_plot_results.py
```

**Option B: Download Raw Data from CDDIS (For Full Reproduction)**
To download SLR observations and orbits from NASA CDDIS:

1. **Register for NASA Earthdata Account:**
   - Visit: https://urs.earthdata.nasa.gov/users/new
   - Create free account (required for CDDIS access)

2. **Configure Authentication:**
   
   Option 1 - Using `.netrc` file (recommended):
   ```bash
   echo "machine urs.earthdata.nasa.gov login YOUR_USERNAME password YOUR_PASSWORD" >> ~/.netrc
   chmod 600 ~/.netrc
   ```
   
   Option 2 - Using environment variables:
   ```bash
   export CDDIS_USER="your_username"
   export CDDIS_PASS="your_password"
   ```

3. **Download Data:**
   ```bash
   # Download SLR observations (2015-2025)
   python scripts/steps/step_1_0_data_acquisition.py --start 2015-01-01 --end 2025-12-31
   
   # Download precise orbits
   for y in $(seq 2015 2025); do python scripts/helpers/download_orbits.py --year $y; done
   ```

### 4. Pipeline Steps

1.  **Data Acquisition (`step_1_0`):** Downloads CRD (Normal Point) observation files from CDDIS.
2.  **Orbit Processing (`download_orbits`):** Fetches precise SP3 orbits for LAGEOS-1 and LAGEOS-2.
3.  **Residual Calculation (`step_2_1`):** Computes range residuals (Observed - Computed) using rigorous force models.
4.  **MWPC Analysis (`step_2_3`):** Performs Magnitude-Weighted Phase Correlation analysis to extract spatial decay signatures.
5.  **Visualization (`step_2_4`):** Generates decay plots and diagnostic figures.
6.  **Simulation (`step_3_0`):** Runs the "Anti-Echo" Monte Carlo simulation to validate the sign inversion mechanism.

## License

This project is licensed under Creative Commons Attribution 4.0 International (CC-BY-4.0).

## Citation

If you use this code or data, please cite:

```bibtex
@article{smawfield2025slr,
  title={Global Time Echoes: Optical-Domain Consistency Test via Satellite Laser Ranging},
  author={Smawfield, Matthew Lukin},
  journal={Zenodo},
  year={2025},
  doi={10.5281/zenodo.18064581},
  note={v0.9 (Mombasa)}
}
```

---

## Open Science Statement

These are working preprints shared in the spirit of open science—all manuscripts, analysis code, and data products are openly available under Creative Commons Attribution 4.0 International (CC-BY-4.0) to encourage and facilitate replication. Feedback and collaboration are warmly invited and welcome.

---

**Contact:** matthew@mlsmawfield.com  
**ORCID:** [0009-0003-8219-3159](https://orcid.org/0009-0003-8219-3159)
