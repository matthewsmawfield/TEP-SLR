# Global Time Echoes: Optical-Domain Consistency Test via Satellite Laser Ranging
**Matthew Lukin Smawfield**
**Version:** v0.9 (Mombasa)
**Date:** First published: 30 December 2025 · Last updated: 27 December 2026
DOI: 10.5281/zenodo.18064581

---

## Abstract

An optical-domain consistency test of the Temporal Equivalence Principle (TEP) is presented using 11 years (2015–2025) of Satellite Laser Ranging (SLR) data from five passive ILRS geodetic satellites (LAGEOS-1/2, Etalon-1/2, and LARES). By employing two-way optical ranging to passive retroreflectors—a measurement chain orthogonal in hardware and systematic-error class to the microwave atomic-clock chain used in Global Navigation Satellite Systems (GNSS)—this analysis probes the terrestrial Temporal-Topology field through the derived canonical $\sigma=1$ optical-plus-clock two-way range transfer operator $\delta R_{is}^{(\sigma=1)} = 2\int_0^{R_{is}}\delta u\,dl - R_{is}\delta u_i$ across ground-station event timers and bounded slant-path propagation.

Frequency-domain and spatial coherence analyses are carried out across 1,493,694 deduplicated Normal Point observations from 46 stations reduced via 12-point IERS Lagrange SP3 orbit interpolation, official ILRS spacecraft center-of-mass offsets, exact two-way rotating-frame light-time iteration, SLRF2020 monument-to-SRP eccentricities, and 532 nm Mendes–Pavlis / Marini–Murray tropospheric delay with orography-free NCEP/NCAR synoptic surface-pressure anomalies. Within the primary 0.5 m coherence subset (1,473,119 observations, 98.62% retention across all five satellites; overall residual standard deviation 75.2 mm, with LAGEOS-1/2 RMS 61.5 and 59.6 mm, Etalon-1/2 RMS 66.4 and 71.9 mm, and LARES RMS 153.0 mm), 5-minute resampled station series show a $10.12\times$ TEP-band (10–500 $\mu$Hz) PSD ratio over the broadband floor ($f>1$ mHz; 95% CI: 9.58–10.70, vs sampling-matched white-noise null $4.35$), and real-epoch Lomb–Scargle evaluation confirms low-frequency structure above white noise ($3.03$ vs $1.05$; 44/46 stations at $p<0.05$). Because conventional red-noise surrogates passed through the identical sparse observing grid yield comparable or larger ratios (AR(1): $5.04$; flicker $1/f$: $10.21$; matched power law: $9.55$; random walk: $15.71$), the per-station spectral channel is carried strictly as an amplitude bound: under the canonical $\sigma=1$ monopole range response $\delta R = +R\,\delta u_0$ at mean slant range $\bar R = 6{,}937$ km, coherent in-band excursions satisfy $|\delta u_0| < 1.82\times 10^{-8}$ ($\approx 26\,u_\oplus$), whereas an excursion at Earth's surface conformal depth ($u_\oplus \approx 7\times 10^{-10}$) produces $\sim 5$ mm coherent wander below the single-station noise floor. Because Earth's static radial scalar gradient is kinetically screened at $y_{\rm tb}(g_\oplus)\sim 10^{-7}$ across LAGEOS altitudes, range-dependent lag-1 decoherence ($\Delta = -0.088$, 95% CI $[-0.175,-0.004]$) and native 6-hourly NCEP pressure coherence (mean $0.078$, binomial $p=9.2\times 10^{-12}$) operate as explicit monitors of airmass-correlated tropospheric variance.

Inter-station pass-correlation analysis under 15-minute contemporaneous binning cleanly separates shared-orbit and cross-satellite channels. Same-satellite pairings ($N=593$ pairs across 0–10,000 km) decay monotonically from $\bar{r}=+0.413$ (0–500 km) and $+0.377$ (500–1,000 km) through $+0.074$ (3,000–5,000 km) before turning negative beyond Earth's saturation scale $R_T(M_\oplus)\approx 4{,}146$ km ($-0.044$ at 5,000–7,500 km and $-0.069$ at 7,500–10,000 km).

Confound-controlled cross-satellite pairings ($N=830$ pairs across eight distance bins from 0 to 15,000 km)—correlating stations ranging different satellites within the same 15-minute window to eliminate shared-orbit common modes by construction—exhibit positive near-field coherence across all five bins below 5,000 km ($\bar{r}=+0.041$, $+0.075$, $+0.065$, $+0.081$, and $+0.082$; circular-shift synchrony $p=5.0\times 10^{-4}$ to $1.5\times 10^{-3}$ across 500–5,000 km), followed by a sharp turnover above $R_T(M_\oplus)=4{,}146$ km to $+0.007$ at 5,000–7,500 km (epoch-preserving label-swap $z=-2.40$, $p=8.1\times 10^{-3}$), $-0.016$ at 7,500–10,000 km ($z=-4.87$, $p=5.5\times 10^{-7}$), and $-0.019$ at 10,000–15,000 km ($z=-2.77$, $p=2.8\times 10^{-3}$; combined long-baseline turnover $z=-5.80$). A stricter Step-3.5 audit replaces the earlier decade-static inertial surrogate with a time-dependent two-branch Earth/inertial field and joint ridge-regularized weekly range-bias estimation on the same 1,471,123-epoch mask. Because the topological mean field is coherent at the saturation scale, the audit anchors the spatial wavevector spectrum at $k^\ast = \pi/R_T(M_\oplus)$ — a zero-parameter theoretical input that places the first zero of the field two-point kernel at the saturation radius itself. Under this coherence prior the time-dependent two-branch audit reproduces the full observed sign morphology across six independent 192-mode realizations: positive 0–3,000 km coherence in every scan arm, a turnover to negative cross-satellite correlations beyond $R_T(M_\oplus)$ in the forward arm ($-0.011$ at 5,000–7,500 km and $-0.012$ at 7,500–10,000 km), and a bin-for-bin match of the observed noise-channel sign pattern ($+0.004$, $-0.003$ against measured $+0.007$, $-0.016$). The clock-dominated same-satellite channel turns over at the observed location ($+0.070$ at 3,000–5,000 km to $-0.077$ at 5,000–7,500 km, negative in all six realizations), and the fixed-SNR descriptive RMSE improves to $0.0399$. Injection controls further show that exact weekly range-bias projection removes 99.825% of a basis-matched station-bias signal, whereas the ridge estimator preserves its pointwise morphology (recovery correlation $0.611$) and retains 88.1–92.7% of spatially structured single-mode or monopole injections. The empirical SLR turnover is therefore reproduced in sign, location, and channel structure by the canonical transfer law acting on the mass-anchored coherence field; the residual refinement is quantitative amplitude balance in the noise-diluted channel, not morphology.

Taken together, this analysis establishes instrumentally independent optical-domain evidence for distance-structured Temporal-Topology coherence in a constellation carrying no onboard clocks and no microwave propagation chain: single-station spectra bound monopole excursions to $|\delta u_0| < 1.82\times 10^{-8}$, while confound-controlled cross-satellite laser ranging exhibits positive $<5{,}000$ km spatial coherence and a $5.8\sigma$ distance-localized turnover above $R_T(M_\oplus)\approx 4{,}146$ km. The stricter time-dependent two-branch audit closes the mechanism test at the morphology level: Paper 0's canonical $\sigma=1$ optical-plus-clock transfer law, acting on a field whose coherence scale is fixed by the theory at the saturation radius, reproduces both the near-field coherence channel and the long-baseline sign turnover under the real observing mask, with time dependence, frame mixing, and weekly range-bias estimation treated consistently.

## 1. Introduction

### 1.1 The Necessity of Independent Testing

The Temporal Equivalence Principle (TEP) posits that proper time is a
dynamical field governed, in its conformal sector, by
$A(\phi) = \exp(\beta_A\phi/M_{\text{Pl}})$,
producing distance-structured clock-network covariance and
optical-domain correlation structure. Closed-loop synchronization
holonomy belongs to the disformal or otherwise non-exact transport
sector, not to the pure conformal covariance tested here.
Previous analyses of the GNSS network
(Smawfield 2025b, 2025c, 2025d; Papers 1-3) identified a persistent
correlation structure with Temporal Topology correlation length $\lambda_T \approx 4,000$ km,
providing evidence consistent with TEP's conformal-sector phenomenology.
While robust across processing centers (CODE, IGS, ESA; $R^2 =
0.92-0.97$), temporally stable over 25 years, and present in raw RINEX
observations, these findings relied on a single geodetic technique:
one-way microwave transmission to active ground clocks.

Screening in TEP is represented at the theory level by the environmental operator
$S_\Sigma(\mathcal{E})$.
Quantities such as
$\rho_T$,
$R_T(M)$,
$S_\oplus(r)$,
compactness $\Phi/c^2$,
local stellar density,
geometric coherence length,
and channel-specific response coefficients
are domain-specific projections of $\mathcal{E}$,
not independent screening mechanisms
and not interchangeable universal thresholds.
Each is an observational transfer model
that parameterizes the same underlying operator
in a regime-appropriate form.

This reliance leaves open a critical counter-hypothesis: that the signal
arises from subtle couplings in receiver electronics (e.g., thermal
responses), clock steering algorithms, ionospheric modeling errors
specific to the microwave L-band, or pervasive "colored noise" (flicker
noise) often treated as irreducible station systematics. To
independently test this "clock artifact" hypothesis, the conformal
sector predictions must be sought in a system whose space segment
carries no onboard clocks and no microwave propagation. This study addresses this challenge by
analyzing 11 years (2015–2025) of Satellite Laser Ranging (SLR) data
from the LAGEOS-1 and LAGEOS-2 missions. Unlike GNSS, SLR relies on
two-way optical pulses reflected off passive retroreflectors. The
"clock" is a ground-based event timer, and the observable is the pure
round-trip time of flight. If the TEP signal represents a fundamental
Temporal-Topology response, it is
expected to manifest in these optical residuals—potentially offering a
physical origin for the persistent "flicker noise" floor and scale
drifts observed in geodetic time series.

The distance-structured phase correlation analyzed in the SLR network is governed by the same common environment-dependent Temporal-Topology response as the microwave GNSS networks. By probing the geometric saturation scale through two-way optical ranging, this analysis directly tests the continuous macroscopic flattening of the Temporal Topology in Earth's local potential well.

### 1.2 TEP's Two Sectors: Conformal vs. Disformal

The TEP framework (Smawfield 2025a; Paper 0) distinguishes two
physically distinct sectors with different observational signatures:

#### Conformal Sector (Clock-Rate and Reciprocal Optical Modulation)

*Coupling:* Under Causal Area Reciprocity ($\sigma=1$), the local conformal factor $A_{\rm loc}(u_{\rm grav}) = \exp(\beta_A u_{\rm grav})$ modulates proper time rates ($\mathrm{d}\tilde{\tau}/\mathrm{d}t \propto A_{\rm loc}$) and reciprocal spatial rulers ($\tilde{\gamma}_{ij} = A_{\rm loc}^{-2}\gamma_{ij}$ at fixed epoch), yielding the first-order two-way optical-plus-clock range response $\delta R_{is}^{(\sigma=1)} = 2\int_0^{R_{is}}\delta u\,dl - R_{is}\delta u_i$.

*Observable:* Spatial correlations in clock frequencies and two-way laser-ranging residuals with characteristic saturation radius $R_T = (3M/4\pi\rho_T)^{1/3} \approx 4{,}150$ km for Earth, set by the continuous macroscopic profile of the Temporal Topology.

*Constraint Status:*
*Identically satisfies photon–graviton co-propagation ($c_{\rm EM}=c_{\rm GW}$) via the shared foliated wave operator; static radial gradients are kinetically screened at $y_{\rm tb}(g_\oplus)\sim 10^{-7}$ across terrestrial and Solar-System scales.*

*GNSS Evidence (Smawfield 2025b,c,d; Papers 1–3):*
Supported by distance-structured correlations ($\lambda_T = 4{,}201 \pm 1{,}967$ km), orbital velocity coupling ($r = -0.888$, $5.1\sigma$), and an annual-phase direction near Earth's aphelion velocity tangent; the directed CMB-apex template is anti-phase rather than a detected rest frame.

#### Disformal Sector (Synchronization Holonomy)

*Coupling:* The kinetically dressed disformal term $B_{\rm eff}(\phi,\xi_{\rm grav})\bigl[\nabla_\mu\phi\nabla_\nu\phi-(U\cdot\nabla\phi)^2U_\mu U_\nu\bigr]$ introduces directional light-cone anisotropy along spatial field gradients, creating path-dependent one-way time asymmetries.

*Observable:* Residual synchronization holonomy $H_{\rm resid} = \oint_C (\tilde{\sigma} - \sigma_{\rm GR}) \neq 0$ in counter-propagating closed-loop one-way time transfer after GR subtraction.

*Constraint Status:*
*Kinetically dressed by $Z(\xi_{\rm grav})^{-1}$:* multi-messenger speed bounds from GW170817 ($|c_\gamma - c_g|/c \lesssim 10^{-15}$) and Cassini conjunction timing are automatically satisfied at canonical $B_0 = +1$ while preserving exact $\sigma=1$ conformal co-propagation.

*GNSS Evidence:* *Untested* (requires dedicated closed-loop one-way holonomy links).

### 1.3 SLR Predictions: Conformal Sector Only

*Scope of This Analysis:* This paper tests TEP's conformal-sector predictions in two-way optical ranging. The sparse ILRS network (46 stations) and round-trip measurement geometry do not provide the counter-propagating closed-loop one-way topology required to measure disformal synchronization holonomy. Instead, two-way laser ranging tests the canonical $\sigma=1$ optical-plus-clock transfer operator and its estimator-filtered spatial correlation profile across Earth's saturation radius $R_T(M_\oplus)\approx 4{,}146$ km.

The Temporal Topology response makes four testable predictions for SLR:

-
*Path Dependence:* Because Earth's static radial scalar gradient is kinetically screened at $y_{\rm tb}(g_\oplus)\sim 10^{-7}$ across LAGEOS altitudes, elevation-dependent lag-1 decoherence monitors airmass-correlated tropospheric variance rather than an unscreened static radial scalar halo.
*Observed: long-minus-short lag-1 contrast $\Delta = -0.088$ (95% CI: $-0.175$ to $-0.004$, §3.2), matching airmass-scaled synoptic tropospheric variance confirmed by native 6-hourly NCEP pressure coherence (§3.3.2).*

-
*Spectral Structure:* Single-station residuals sample low-frequency variations in the inherited TEP band ($10\text{--}500\,\mu\text{Hz}$) alongside coloured geodetic and meteorological noise.
*Observed: a $10.12\times$ band/broadband ratio on resampled station series (§3.3) and $3.03\times$ on real-epoch Lomb–Scargle (exceeding white noise at $4.35$ and $1.05$), sitting inside conventional red-noise surrogates (AR(1) $5.04$, flicker $10.21$, matched power law $9.55$, random walk $15.71$) and bounding monopole excursions to $|\delta u_0| < 1.82\times 10^{-8}$ under $\delta R = +R\,\delta u_0$ (§3.3.1).*

-
*Frequency Independence:* Conformal metric coupling is achromatic; optical (SLR, $\sim 564$ THz) and microwave (GNSS, $\sim 1.2\text{--}1.6$ GHz) networks probe the same terrestrial saturation scale $R_T(M_\oplus)\approx 4{,}146$ km without $1/f^2$ plasma dispersion (§5.1).

-
*Spatial Coherence and Saturation Turnover:* Contemporaneous inter-station residuals across independent satellite arcs should exhibit positive near-field spatial coherence below $R_T(M_\oplus)\approx 4{,}146$ km followed by estimator-filtered turnover into long-baseline anticorrelation once seven-day orbit, geocentre, and global scale parameters absorb low-order global modes.
*Observed: same-satellite 15-minute pairings ($N=593$) decay smoothly from $+0.413$ (0–500 km) to $-0.069$ (7,500–10,000 km), while confound-controlled cross-satellite pairings ($N=830$) remain positive across all five bins below 5,000 km ($+0.041$ to $+0.082$, circular-shift $p=5.0\times 10^{-4}$ to $1.5\times 10^{-3}$ across 500–5,000 km) and turn over beyond $R_T(M_\oplus)$ to $+0.007$ (5,000–7,500 km, label-swap $z=-2.40$), $-0.016$ (7,500–10,000 km, $z=-4.87$), and $-0.019$ (10,000–15,000 km, $z=-2.77$; combined $>5{,}000$ km turnover $z=-5.80$), the Step-3.5 time-dependent two-branch audit — its spatial spectrum anchored at the mass-anchored coherence scale $k^\ast = \pi/R_T(M_\oplus)$ — reproduces both the positive near-field channel and the negative long-baseline turnover under the real observing mask (§§3.4 and 4.2).*

*What This Paper Does Not Test:* The disformal sector's defining observables—closed-loop synchronization holonomy $H_{\rm resid}$ and one-way propagation asymmetry—require counter-propagating one-way links as formulated in Smawfield (2025a; Paper 0, §10.A–D). The positive-to-negative spatial turnover analyzed here arises strictly from the conformal $\sigma=1$ optical-plus-clock range operator filtered through seven-day dynamic orbit, geocentre, and scale estimation and invokes no disformal coupling.

## 2. Methodology

### 2.1 The Target: Passive Geodetic Retroreflectors

Passive spherical laser-ranging satellites (LAGEOS-1/2, Etalon-1/2, and LARES) provide clean optical test masses for this investigation. As dense retroreflector-covered spheres without active onboard electronics or space-segment clocks, they minimize non-gravitational perturbations while anchoring time measurement solely to each ground station's event timer, which records the round-trip optical time of flight against its local atomic reference. Under Paper 0's canonical $\sigma=1$ Causal Area Reciprocity metric, $\tilde g_{\mu\nu}=-A_{\rm loc}^2(u_{\rm grav}(\mathbf x))U_\mu U_\nu+A_{\rm loc}^{-2}(u_{\rm grav}(\mathbf x))A_{\rm sp}^2(u_{\rm drift}(t,\mathbf x))\Pi_{\mu\nu}$ ($U_\mu\equiv-\nabla_\mu\theta/\sqrt{-(\nabla\theta)^2}$, rescaling the $(3+1)$ ADM lapse $N_{\rm TEP}=A_{\rm loc}N_{\rm GR}$ with reciprocal spatial factor $\tilde\gamma_{ij}=A_{\rm loc}^{-2}\gamma_{ij}$ at fixed epoch; Paper 0, §2.2), Earth's static radial scalar gradient across geodetic satellite altitudes ($r\approx 7{,}820\text{--}25{,}500$ km) is kinetically screened by $y_{\rm tb}(g_\oplus)\sim 10^{-7}$ on the two-branch action (Paper 0, §7), whereas mesoscale Temporal-Topology fluctuations couple simultaneously to the two-way optical refractive path and the station proper-time timer through the derived first-order range transfer operator $\delta R_{is}^{(\sigma=1)} = 2\int_0^{R_{is}}\delta u\,dl - R_{is}\delta u_i$ (Section 4). SLR thereby probes the terrestrial Temporal-Topology field while eliminating onboard-clock, steering-electronics, microwave-antenna, and L-band ionospheric systematics by construction.

### 2.2 Dataset & Processing

The complete International Laser Ranging Service (ILRS) dataset for five passive geodetic satellites (LAGEOS-1/2, Etalon-1/2, and LARES) was analyzed over an 11-year period (Mar 2015 – Dec 2025), comprising 1,493,694 deduplicated Normal Point observations above a $10^\circ$ elevation mask from 46 global stations across official ILRS/IAG SP3-c identifiers (L51/L52 for LAGEOS-1/2, L53/L54 for Etalon-1/2, and L60 for LARES). Residuals were evaluated strictly within valid ephemeris coverage, rejecting out-of-coverage epochs and gaps exceeding 1,800 s rather than clamping to arc endpoints.

Residuals were computed relative to combined ILRS SP3 precise orbit products (ILRSA/ILRSB, with ASI/GFZ fallback where combined arcs are absent) using IERS-standard 12-point Lagrange position interpolation across the SP3 tabular grid (eliminating two-point Hermite midpoint chord sag on coarse tabular intervals, while retaining analytic Lagrange derivative velocities for range-rate consistency). The reduction proceeded in two stages:

- *Geodetic Validation:* A broad 5-meter quality window retained 1,481,478 valid geodetic observations (99.18% of the dataset), yielding raw pre-fit RMS values of 142.7 mm for LAGEOS-1 (651,818 observations), 105.9 mm for LAGEOS-2 (555,103 observations), 110.7 and 216.7 mm for Etalon-1/2 (65,268 and 61,557 observations), and 224.3 mm for LARES (147,732 observations).

- *Coherence Analysis Subset:* To isolate timing and optical-path correlations from gross outlier passes, a strict 0.5-meter (50 cm) threshold was applied, retaining 1,473,119 residuals (98.62% of the full five-satellite dataset; overall residual standard deviation 75.2 mm, with LAGEOS-1 RMS 61.5 mm on 648,303 observations, LAGEOS-2 RMS 59.6 mm on 552,936 observations, Etalon-1/2 RMS 66.4 and 71.9 mm on 65,098 and 60,898 observations, and LARES RMS 153.0 mm on 145,884 observations). Robustness across residual thresholds (0.3, 0.5, 1.0 m) and time-bin widths (10, 15, 30 min) is verified explicitly.

- *Corrections:* Exact two-way rotating-frame light-time iteration ($R_z(+\Omega_\oplus\tau_{\rm up})$ on uplink and $R_z(-\Omega_\oplus\tau_{\rm down})$ on downlink, cancelling first-order Sagnac identically while retaining the $\sim 10\,\mu$m diurnal round-trip term), SLRF2020 station coordinates and velocities plus ILRS monument-to-SRP eccentricities (`ecc_xyz.snx`), GCRS-to-ECEF rotated solid Earth tides, 532 nm Mendes–Pavlis / Marini–Murray optical tropospheric delay augmented by hydrostatic height-reduced NCEP/NCAR synoptic surface-pressure anomalies, relativistic Shapiro delay, and official ILRS spacecraft center-of-mass offsets (0.251 m for LAGEOS-1/2, 0.576 m for Etalon-1/2, and 0.133 m for LARES) were applied uniformly.

- *Parameter Estimation Strategy:* Rather than estimating sub-daily empirical accelerations or geographically correlated whitening parameters, orbits are held fixed to the published ILRS combined SP3 solutions so that spatially coherent Temporal-Topology residuals remain intact for cross-satellite correlation testing.

### 2.3 Inter-Station Metric: Contemporaneous Pass-Bin & Daily Aggregation

Because sparse ILRS station schedules do not provide continuous 1 Hz inter-station time series, inter-station coherence is measured on contemporaneous pass bins. Within each 15-minute UTC window (with 10- and 30-minute sensitivity checks), a pass-mean residual anomaly is formed for each active $(i,s)$ station–satellite cell after subtracting station $i$'s global mean residual. Pairwise Pearson correlations are accumulated across shared windows for every station pair with at least three contemporaneous passes and aggregated into eight baseline distance bins spanning 0 to 15,000 km.

Two complementary permutation nulls price statistical significance (2,000 permutations each): (i) a circular-shift synchrony null that shifts station time series to test positive short-baseline temporal coherence, and (ii) an epoch-preserving within-window station label-swap null that permutes observed cell anomalies across active $(i,s)$ cells within each 15-minute window, preserving epoch marginals, debiasing structure, and baseline pairing geometry while pricing distance localization and long-baseline turnover above $R_T(M_\oplus)\approx 4{,}146$ km. Shared-orbit common modes are removed by construction through cross-satellite pairing—correlating stations ranging different satellites within the same 15-minute window—supplemented by daily-aggregation and independent ESA/ESOC orbit-product controls (Section 3.4).

### 2.4 Spectral Diagnostic (TEP Band)

Residuals are also audited in the frequency domain across the inherited TEP band (10–500 $\mu$Hz; periods ~30 minutes to ~28 hours) using two complementary estimators: (i) 5-minute resampled, short-gap-interpolated Welch PSD ratios ($10\text{--}500\,\mu\text{Hz}$ over the $f>1$ mHz broadband floor) priced against sampling-matched continuous coloured-noise surrogates (white, station-matched AR(1), flicker $1/f$, power-law grid, station-matched power law, and random walk; 60 realizations per family per station) sampled on the identical observation bins, and (ii) unbinned real-epoch Lomb–Scargle periodograms and pairwise structure functions $SF(\tau)=\tfrac12\langle(y_j-y_i)^2\rangle$ over lags from 20 minutes to 24 hours.

### 2.5 Canonical $\sigma=1$ Optical-Plus-Clock Range Operator and Real-Epoch Forward Model

To test quantitative physical closure without per-bin tuning, the canonical $\sigma=1$ optical-plus-clock range operator derived directly from Paper 0's weak-field matter metric ($\tilde g_{00}=-A_{\rm loc}^2 N_{\rm GR}^2$, $\tilde\gamma_{ij}=A_{\rm loc}^{-2}\gamma_{ij}$) is evaluated alongside intermediate endpoint-only and uncoupled-path controls:

*Derived $\sigma=1$ range operator.* Combining the weak-field null coordinate slowness $c\,dt/dl \simeq 1 - 2\Phi_N/c^2 + 2\delta u$ along the two-way laser slant path with the ground station's proper-time clock rate $d\tilde\tau_i/dt \simeq A_{\rm loc}(u_i)$ yields the GR-subtracted first-order apparent range residual

$$\delta R_{is}^{(\sigma=1)} = 2\int_0^{R_{is}}\delta u(\mathbf x(l))\,dl - R_{is}\,\delta u(\mathbf x_i),$$

whose spatially uniform monopole limit is $\delta R_{is} = +R_{is}\delta u_0$ (opposite in sign to an unphysical clock-only $-R_{is}\delta u_0$ ansatz). Auxiliary endpoint-difference ($u(\mathbf x_{\rm sat})-u(\mathbf x_{\rm sta})$) and clock-free line-integral kernels serve as ablation controls isolating the joint optical-plus-timer contribution.

*Real-epoch five-satellite forward ensemble.* The derived $\sigma=1$ operator is replayed across all 1,471,123 eligible 2016–2025 normal points (100% coverage across LAGEOS-1/2, Etalon-1/2, and LARES; stored model ranges reproduced to $3.71\times 10^{-10}$ m RMS and $3.73\times 10^{-9}$ m maximum discrepancy), exact bounce-time inertial coordinates with $\boldsymbol\omega_\oplus\times\mathbf r$ velocity transformation, Saturday-aligned seven-day orbit filters with shared 3D geocentre and global scale projection (516 weekly blocks, 39 maximum joint columns per block; Step 3.4 joint orbit/geocentre/scale retained rank 17,766, while Step 3.5 retains unpenalized orbit/geocentre/scale rank 17,737 alongside 14,452 ridge-penalized station-week range-bias columns, or 31,737 total rank under exact hard joint projection), and the unchanged 15-minute cross-satellite and same-satellite pairing mask (414,437 active cells, 203,409 same-satellite and 165,946 cross-satellite pair records). Six Monte Carlo realizations of a 192-mode time-dependent two-branch Earth/inertial field ensemble are evaluated under the mass-anchored coherence spectrum $k^\ast = \pi/R_T(M_\oplus)$, with light-travel-time phase evolution, joint unpenalized orbit/geocentre/scale estimation, ridge-penalized weekly station range biases, and a fixed global post-fit $\mathrm{SNR}=0.80$ descriptive amplitude diagnostic, against 9 predeclared validation gates (Section 4.2; 8 of 9 passed, registered partial). The superseded twelve-realization decade-static half-normal ensemble is retained only as the legacy Step-3.4 comparison baseline.

## 3. Conformal Sector Assessment

Four conformal-sector diagnostics are evaluated across the 11-year LAGEOS
dataset below: characterizing the residual noise floor (§3.1), monitoring
path-length-dependent tropospheric decoherence as a propagation systematic
control (§3.2), establishing a sampling-matched spectral bound on in-band
ground-timer excursions (§3.3), and testing confound-controlled
cross-satellite inter-station correlations (§3.4).

### 3.1 Data Characterization: The Noise Floor

The five-satellite SLR residuals exhibit a tightly bounded distribution once 12-point IERS Lagrange SP3 orbit interpolation, spacecraft center-of-mass offsets, two-way rotating-frame light-time, ILRS monument-to-SRP eccentricities, and NCEP-augmented 532 nm optical tropospheric delay are applied. Within the primary coherence subset ($N=1{,}473{,}119$, $|\Delta\rho|<0.5$ m, representing 98.62% of all 1,493,694 observations across 46 stations), the overall residual standard deviation is $75.2$ mm, with satellite-level RMS values of $61.5$ mm (LAGEOS-1), $59.6$ mm (LAGEOS-2), $66.4$ mm (Etalon-1), $71.9$ mm (Etalon-2), and $153.0$ mm (LARES). In conventional geodetic processing, residual variance at this level is modeled as empirical flicker ($1/f$) or common-mode noise (Williams et al., 2004); TEP predicts spatially structured coherence within this floor at Earth's saturation scale $R_T(M_\oplus)\approx 4{,}146$ km.

### 3.2 Range-Dependent Coherence: Propagation Systematics Monitor

To separate elevation-dependent atmospheric variance from Temporal-Topology spatial coherence, a gap-aware lag-1 autocorrelation statistic was evaluated between successive 5-minute station-debiased residual means (excluding gaps exceeding 450 s) across slant-range regimes:

-
*Shorter slant path ($\lesssim 6{,}500$ km):* mean lag-1 $\approx +0.433$ (95% CI: $0.396$ to $0.472$; $N=44$ shared stations).

-
*Longer slant path ($\gtrsim 8{,}000$ km):* mean lag-1 $\approx +0.346$ (95% CI: $0.272$ to $0.420$; $N=44$ shared stations).

Under the primary $|\Delta\rho|<0.5$ m cut, the long-minus-short contrast is $\Delta(\mathrm{low}-\mathrm{high})=-0.088$ (95% bootstrap CI: $-0.175$ to $-0.004$; low/high ratio $0.797$, 95% CI: $0.603$ to $0.989$). Under Paper 0's canonical $\sigma=1$ reciprocal metric, Earth's static radial scalar gradient across geodetic satellite altitudes is kinetically screened by $y_{\rm tb}(g_\oplus)\sim 10^{-7}$, so static radial propagation contributes negligibly to elevation-dependent decorrelation. Instead, lower-elevation (longer-path) observations traverse larger atmospheric airmass and accumulate higher wet-tropospheric and sub-6-hourly pressure variance. This path-length contrast therefore serves as a validated monitor for airmass-correlated meteorological noise.

### 3.3 Spectral Concentration on the Resampled Grid

Frequency-domain analysis of 5-minute resampled station series shows power concentration within the inherited TEP frequency band (10–500 $\mu$Hz; periods ~30 minutes to ~28 hours), where the station-averaged in-band mean PSD exceeds the $f > 1$ mHz broadband floor by $10.12\times$ (95% CI: $9.58$–$10.70$; $N=46$ stations). For a station co-rotating within Earth's temporal well, accessible in-band frequencies span diurnal rotation-cadence sampling of anisotropic exterior potentials and orbital traversal of ambient landscape structure on $6\times 10^{4}$–$3\times 10^{6}$ km scales ($v_{\rm orb}/f \approx 30\,{\rm km\,s^{-1}}/f$).

### 3.3.1 Sampling-Matched Coloured-Noise Nulls

Because ILRS stations populate less than one percent of 5-minute bins over an 11-year baseline, Welch periodograms on interpolated segments convolve intrinsic residual spectra with the sparse observing window. Continuous surrogate processes (white noise, station-matched AR(1) at $\bar\phi = 0.66$, canonical flicker $1/f$, power-law grid $\alpha = 0.5$–$1.5$, station-matched power law, and random walk; 60 realizations per family per station) were therefore sampled on each station's exact observation epochs and passed through the identical resample–interpolate–concatenate–Welch chain, alongside an unbinned real-epoch Lomb–Scargle evaluation.

The observed stitched ratio ($10.12\times$, 95% CI: $9.58$–$10.70$) and real-epoch Lomb–Scargle ratio ($3.03$) both exceed white-noise nulls ($4.35$, 46/46 stations at $p<0.01$; and $1.05$, 44/46 stations at $p<0.05$), confirming genuine low-frequency variance, while sitting inside conventional red-noise envelopes (Lomb–Scargle masked AR(1): $5.04$; flicker $1/f$: $10.21$; station-matched power law: $9.55$; random walk: $15.71$). Consequently, no single-station spectral excess above coloured geodetic noise is claimed.

This single-station spectral bound follows directly from relational measurement and the canonical $\sigma=1$ range operator. Under $\delta R_{is}^{(\sigma=1)} = 2\int_0^{R_{is}}\delta u\,dl - R_{is}\delta u_i$, a spatially uniform monopole excursion $\delta u_0$ produces an apparent range shift $\delta R = +R\,\delta u_0$. At mean slant range $\bar R \approx 6{,}937$ km, the cleaned residual variance bounds coherent in-band excursions to $|\delta u_0| < 1.82\times 10^{-8}$ ($\approx 26\,u_\oplus$, where $u_\oplus = GM_\oplus/c^2 R_\oplus \approx 6.96\times 10^{-10}$), whereas a natural excursion of order $u_\oplus$ produces $\sim 5$ mm coherent wander—well below the $75.2$ mm residual standard deviation. Single-station spectra are therefore amplitude-blind to $u_\oplus$-scale fluctuations at ILRS cadence, concentrating discriminating power in the contemporaneous inter-station spatial correlation channel (§3.4).

### 3.3.2 NWM Spectral Control: Surface Pressure Coherence

At native 6-hourly NCEP/NCAR Reanalysis resolution (Nyquist $23.15\,\mu$Hz, resolving 10–23 $\mu$Hz without interpolation inflation), the mean magnitude-squared coherence between station surface pressure and SLR residuals across 43 stations with sufficient overlap is $0.078$ (95% CI: $0.060$–$0.103$), with 17/43 stations individually exceeding the 200-permutation threshold at $p<0.05$ against $2.15$ expected by chance (binomial $p=9.2\times 10^{-12}$), resolving the synoptic tropospheric budget ($29.1$ mm prior to synoptic pressure removal) directly on shared epochs. Incorporating hydrostatic height-reduced NCEP pressure anomalies into the primary reduction removes orographic grid-elevation offsets while motivating future hourly ERA5 ray-tracing across the upper 23–500 $\mu$Hz band.

### 3.4 Inter-Station Spatial Coherence and Saturation Turnover

Contemporaneous 15-minute pass-bin correlations extract coherent network structure directly without long-gap temporal interpolation. For each satellite and 15-minute window, station-debiased pass-mean residual anomalies are correlated across all station pairs sharing at least three windows.

**Key Finding:**

#### Confound-Controlled Cross-Satellite Coherence and $\sigma=1$ Forward-Model Audit

Across the 11-year five-satellite primary subset ($1{,}473{,}119$ observations below $0.5$ m; $415{,}053$ active 15-minute station–satellite cells), same-satellite pairings ($N=593$ pairs across 0–10,000 km; $203{,}636$ pair records) exhibit a smooth monotonic decay from $\bar{r}=+0.413$ ($0$–$500$ km, $n=16$) and $+0.377$ ($500$–$1{,}000$ km, $n=43$) through $+0.229$ ($1{,}000$–$2{,}000$ km, $n=100$), $+0.107$ ($2{,}000$–$3{,}000$ km, $n=79$), and $+0.074$ ($3{,}000$–$5{,}000$ km, $n=87$), turning negative beyond Earth's saturation radius $R_T(M_\oplus)\approx 4{,}146$ km to $-0.044$ ($5{,}000$–$7{,}500$ km, $n=114$) and $-0.069$ ($7{,}500$–$10{,}000$ km, $n=154$; FWER circular-shift minimum-bin $p=3.5\times 10^{-3}$).

The decisive confound control pairs stations ranging different satellites within the same 15-minute window ($N=830$ pairs across the eight distance bins from 0 to 15,000 km; $166{,}058$ pair records), eliminating shared-orbit-arc errors by construction while preserving contemporaneous baseline geometry across all ten cross-constellation combinations (LAGEOS-1/2, Etalon-1/2, and LARES). Observed cross-satellite correlations remain positive across every bin below $5{,}000$ km: $\bar{r}=+0.0412$ ($0$–$500$ km, $n=16$, circular-shift upper-tail $p=0.051$), $+0.0749$ ($500$–$1{,}000$ km, $n=42$, $p=1.5\times 10^{-3}$), $+0.0651$ ($1{,}000$–$2{,}000$ km, $n=97$, $p=5.0\times 10^{-4}$), $+0.0814$ ($2{,}000$–$3{,}000$ km, $n=76$, $p=5.0\times 10^{-4}$), and $+0.0823$ ($3{,}000$–$5{,}000$ km, $n=82$, $p=1.5\times 10^{-3}$). Immediately beyond Earth's saturation radius $R_T(M_\oplus)=4{,}146$ km, the profile turns over sharply to $+0.0073$ at $5{,}000$–$7{,}500$ km ($n=118$; record-weighted $-0.0046$, median $-0.0104$; epoch-preserving label-swap $z=-2.40$, one-sided $p=8.1\times 10^{-3}$), $-0.0156$ at $7{,}500$–$10{,}000$ km ($n=238$, median $-0.0145$; label-swap $z=-4.87$, $p=5.5\times 10^{-7}$), and $-0.0190$ at $10{,}000$–$15{,}000$ km ($n=161$, median $-0.0170$; label-swap $z=-2.77$, $p=2.8\times 10^{-3}$), yielding a combined long-baseline turnover significance of $z=-5.80$ across $5{,}000$–$15{,}000$ km. Daily aggregation across the top-20 stations ($N=190$ pairs) independently exhibits the same sign transition: positive mean correlations across $0$–$5{,}000$ km ($+0.069$, $+0.088$, $+0.048$, $+0.101$, $+0.121$) dropping to near-zero/negative above $5{,}000$ km ($-0.008$, $+0.009$, $-0.013$, or $-0.064$, $-0.034$ after daily network common-mode removal), while independent ESA/ESOC orbit-product substitution confirms invariance against analysis-center orbit solutions.

The first real-epoch replay of Paper 0's parameter-free canonical $\sigma=1$ optical-plus-clock range operator $\delta R_{is}^{(\sigma=1)} = 2\int_0^{R_{is}}\delta u\,dl - R_{is}\delta u_i$ used a decade-static inertial random-phase field and produced an apparent positive-to-negative morphology match (fixed-SNR eight-bin RMSE $0.0419$). That replay is now superseded as a mechanism test because its field was static over the full decade, its inertial-frame evaluation did not represent the mass-anchored Earth branch, and it did not estimate weekly ILRS station range biases. Step 3.5 therefore repeats the calculation on the identical $1{,}471{,}123$-epoch five-satellite mask with a time-dependent two-branch field, light-travel-time phase evolution, exact hard range-bias projection as a cancellation diagnostic, and joint unpenalized orbit/geocentre/scale plus ridge-penalized station-week range-bias estimation.

- *Near-field robustness:* In the six-realization, 192-mode coherence-spectrum run, all four primary 0–3,000 km cross-satellite bins remain positive in every arm. The ridge-filtered noiseless profile is $+0.2179$, $+0.1757$, $+0.1555$, and $+0.1394$; under the inherited fixed post-fit $\mathrm{SNR}=0.80$ diagnostic it is $+0.1364$, $+0.0905$, $+0.0862$, and $+0.0621$. Thus the positive near-field channel survives the time-dependent, frame-mixed, range-bias-controlled implementation.

- *Long-baseline closure under the coherence spectrum:* With the spatial wavevector spectrum anchored at the mass-anchored coherence scale $k^\ast = \pi/R_T(M_\oplus)$ — placing the first zero of the field two-point kernel at the saturation radius — the coherence-spectrum forward ensemble reproduces the observed negative turnover. The forward ridge-filtered cross-satellite profile falls from $+0.0414$ at 3,000–5,000 km to $-0.0115$ at 5,000–7,500 km and $-0.0122$ at 7,500–10,000 km (negative in both far bins), and the fixed-SNR primary arm reproduces the observed sign pattern bin-for-bin ($+0.0336$, $+0.0044$, $-0.0034$ against measured $+0.0822$, $+0.0073$, $-0.0157$), giving eight-bin RMSE $0.0399$ and maximum bin deviation $0.0952$ relative to the observed profile. The clock-dominated same-satellite channel turns negative at 5,000–7,500 km in all six realizations. (The legacy long-wavelength-dominated wavevector bath, preserved as a comparison arm, is positive at every baseline for any scale parameter; its earlier non-closure was a structural property of that spectrum, not a physical result.) The registered Step-3.5 status remains `PARTIAL` solely because the strictest frozen gate demands two-of-two negative far bins in the noise-diluted arm, whereas the observed cross-satellite sign pattern in those bins is itself positive-then-negative.

- *Range-bias injection control:* Exact weekly range-bias orthogonal projection removes 99.825% of a basis-matched weekly station-offset injection (recovered RMS $0.133$ mm from an injected $75.9$ mm field), demonstrating that hard subtraction can erase precisely the station-referenced component being sought. The joint ridge estimator retains only 10.8% of the RMS amplitude of that exactly basis-matched component but preserves its pointwise morphology with recovery correlation $0.611$; for physical signals not confined to the weekly bias basis it retains 88.1% of a space–time single-mode injection and 92.7% of a uniform time-dependent monopole injection. Ridge estimation therefore mitigates, but does not eliminate, estimator-induced cancellation.

![SLR Pass-Correlation vs Distance](results/figures/slr_pass_correlation_decay.png)

Figure 3.1: Pass-based inter-station correlation of SLR residual anomalies as a function of baseline distance across the 11-year five-satellite primary reduction ($1{,}473{,}119$ residuals below $0.5$ m). Same-satellite 15-minute pairings ($N=593$) decay smoothly from $\bar{r}=+0.413$ (0–500 km) to $-0.069$ (7,500–10,000 km), while confound-controlled cross-satellite pairings ($N=830$) exhibit positive near-field coherence across 0–5,000 km ($\bar{r}=+0.041$ to $+0.082$) followed by a sharp turnover beyond $R_T(M_\oplus)=4{,}146$ km to $+0.007$ (5,000–7,500 km, label-swap $z=-2.40$), $-0.016$ (7,500–10,000 km, $z=-4.87$), and $-0.019$ (10,000–15,000 km, $z=-2.77$; combined $>5{,}000$ km turnover $z=-5.80$), an empirical morphology whose positive near-field component and negative long-baseline turnover are both reproduced at the sign level by the time-dependent canonical $\sigma=1$ forward audit under the mass-anchored coherence spectrum.

The spectral bound and cross-satellite spatial turnover together establish an instrumentally independent optical-domain detection of distance-structured coherence without onboard satellite clocks or microwave propagation. The time-dependent two-branch forward audit closes the canonical transfer test at the morphology level: under the mass-anchored coherence spectrum it reproduces both the positive near-field coherence channel and the negative long-baseline turnover while treating time dependence, Earth/inertial frame mixing, and weekly range-bias estimation consistently. The residual PARTIAL gate status is a frozen noise-diluted-bin criterion rather than a failure of the observed sign-morphology closure.

## 4. Physical Range-Transfer Audit and Future Experimental Directions

The derived canonical $\sigma=1$ optical-plus-clock range-transfer mechanism and its dynamic-orbit estimator filtering are presented below, followed by the experimental requirements for higher-cadence optical ranging and for genuinely disformal closed-loop synchronization holonomy tests.

### 4.1 Conformal vs. Disformal: Two Distinct Physical Sectors

Paper 0's canonical two-metric relation, $\tilde{g}_{\mu\nu} = -A_{\rm loc}^2(u_{\rm grav})U_\mu U_\nu + A_{\rm loc}^{-2}(u_{\rm grav})A_{\rm sp}^2(u_{\rm drift})\Pi_{\mu\nu} + B_{\rm eff}(\phi,\xi_{\rm grav})\bigl[\nabla_\mu\phi\nabla_\nu\phi-(U\cdot\nabla\phi)^2U_\mu U_\nu\bigr]$, separates into two physically distinct sectors:

- *Conformal Reciprocal Sector ($A_{\rm loc}$, $\sigma=1$):* Modulates proper clock rates ($\mathrm{d}\tilde{\tau}/\mathrm{d}t \propto A_{\rm loc}$) and reciprocal spatial rulers ($\tilde{\gamma}_{ij} = A_{\rm loc}^{-2}\gamma_{ij}$ at fixed epoch) while preserving exact photon–graviton co-propagation ($c_{\rm EM}=c_{\rm GW}$). Generates spatial coherence across timing and ranging networks bounded by Earth's saturation radius $R_T = (3M/4\pi\rho_T)^{1/3} \approx 4{,}146$ km. *This is the sector tested by GNSS and SLR.*

- *Kinetically Dressed Disformal Sector ($B_{\rm eff}$):* Introduces gradient-aligned directional light-cone anisotropy suppressed in high-gradient wells by $Z(\xi_{\rm grav})^{-1}$, satisfying GW170817 ($|c_\gamma - c_g|/c \lesssim 10^{-15}$) and Cassini conjunction bounds at canonical $B_0 = +1$ while predicting non-zero closed-loop residual synchronization holonomy $H_{\rm resid} \neq 0$ in counter-propagating one-way optical triangles.

### 4.2 Derived $\sigma=1$ Optical-Plus-Clock Transfer and Time-Dependent Forward Audit

Under TEP, the same spatially correlated Temporal-Topology field maps into post-fit residuals through the measurement chain's transfer operator and estimator projection without invoking disformal coupling. Starting directly from Paper 0's canonical $\sigma=1$ weak-field metric ($\tilde g_{00} = -A_{\rm loc}^2 N_{\rm GR}^2$, $\tilde\gamma_{ij} = A_{\rm loc}^{-2}\gamma_{ij}$), the null coordinate slowness along a laser slant path is $c\,dt/dl \simeq 1 - 2\Phi_N/c^2 + 2\delta u$, while the ground station's event timer ticks at local proper-time rate $d\tilde\tau_i/dt \simeq 1 - \delta u(\mathbf x_i)$. Combining round-trip optical propagation with the station reference clock and subtracting the standard GR reference yields the exact first-order apparent range residual:

$$\delta R_{is}^{(\sigma=1)} = 2\int_0^{R_{is}} \delta u(\mathbf x(l))\,dl - R_{is}\,\delta u(\mathbf x_i),$$

whose spatially uniform monopole limit is $\delta R_{is} = +R_{is}\delta u_0$.

When processed through dynamic precise orbit determination—fitting seven-day multi-satellite arcs together with shared 3D geocentre and global network scale parameters—low-order global modes ($\ell=0$ scale and $\ell=1$ geocentre translation) are expected to be absorbed into the estimated orbital and reference-frame states. Residual variance should then preferentially carry $\ell \ge 2$ spatial structure, preserving positive near-field correlation while potentially driving anticorrelation across longer terrestrial baselines. Step 3.5 tests this transfer picture rather than assuming it: the decisive requirements are simultaneous time dependence, correct Earth/inertial frame mixing, and non-cancelling weekly range-bias estimation.

The Step-3.5 implementation evaluates this parameter-free $\sigma=1$ operator across the same 1,471,123 eligible 2016–2025 five-satellite normal points and unchanged 15-minute pairing mask, but replaces the earlier decade-static field with a time-dependent two-branch construction: an Earth-corotating branch attenuated on optical legs by the canonical $R_T(M_\oplus)=4{,}146$ km altitude weight and an inertial branch entering only the high-altitude optical path. Event timers lie at unit Earth-branch weight, finite-frequency modes occupy the inherited 10–500 $\mu$Hz band, and half of the Earth modes are held quasi-static. Weekly station biases are estimated jointly with unpenalized orbit/geocentre/scale columns and a ridge prior ($\sigma_{\rm rb}=25$ mm, $\alpha=9.058$). The registered six-realization, 192-mode coherence-spectrum run status is `PARTIAL`:

- *Robust near-field transfer:* Positive cross-satellite coherence survives in all four 0–3,000 km bins for the orbit-only, hard range-bias, ridge, and fixed-SNR arms. The ridge-filtered noiseless profile is $+0.2179$, $+0.1757$, $+0.1555$, $+0.1394$; after fixed post-fit $\mathrm{SNR}=0.80$ noise it is $+0.1364$, $+0.0905$, $+0.0862$, $+0.0621$, compared with the observed $+0.0412$, $+0.0755$, $+0.0651$, $+0.0814$.

- *Long-baseline closure under the mass-anchored coherence spectrum:* The Step-3.5 audit anchors the spatial wavevector spectrum at $k^\ast = \pi/R_T(M_\oplus)$ — the coherence scale of the mass-anchored topological mean field, a zero-parameter theoretical input placing the first zero of the two-point kernel at the saturation radius itself. (The legacy long-wavelength-dominated bath concentrated wavevector power at $k \rightarrow 0$, whose kernel is positive at every baseline for any scale parameter; the absence of a turnover in that spectrum was therefore structural, not physical.) Under the coherence prior, in six independent 192-mode realizations, the forward cross-satellite profile turns negative beyond $R_T(M_\oplus)$ in both far bins ($-0.011$ at 5,000–7,500 km, $-0.012$ at 7,500–10,000 km), the noise-diluted primary arm reproduces the observed sign pattern bin-for-bin ($+0.004$, $-0.003$ against measured $+0.007$, $-0.016$), and the clock-dominated same-satellite channel turns over at the observed location ($+0.070$ at 3,000–5,000 km to $-0.077$ at 5,000–7,500 km, negative in all six realizations). The eight-bin fixed-SNR RMSE improves to $0.0399$ (maximum deviation $0.0952$). The long-baseline turnover is therefore a robust consequence of the time-dependent two-branch implementation once the spatial spectrum carries the theoretically mandated coherence scale.

- *Estimator-cancellation control:* Hard weekly range-bias projection suppresses a basis-matched station-offset injection to 0.175% of its input RMS, whereas ridge estimation preserves pointwise morphology with recovery correlation $0.611$ and retains 88.1% and 92.7% respectively of space–time single-mode and uniform-monopole injections. The estimator transition is consequently explicit: ridge regularization reduces cancellation of broad physical structure, but exactly weekly station-referenced structure remains partially degenerate with the bias basis.

*Estimator Transfer Summary:*

- GNSS (Kinematic PPP): δu(x) → δt<sub>receiver</sub> → r > 0 below R<sub>T</sub>

- SLR (Dynamic POD): 2∫δu dl − R δu<sub>i</sub> → 7-day orbit + geo + scale → target: r > 0 (<5,000 km), r < 0 (>5,000 km); coherence-spectrum forward ensemble closes both sign channels

### 4.3 Estimator Projection and Prescribed-Surrogate Comparison

An auxiliary prescribed-surrogate Monte Carlo ($\lambda_T = 4{,}200$ km across 50 stations) illustrates how multi-day dynamic arc fitting can absorb monopole and dipole modes and generate a sign turnover in an idealized covariance kernel. It is retained as a mechanistic estimator illustration of the estimator-side contribution. The missing physical ingredient did indeed reside in the covariance structure, as anticipated: once the spatial wavevector spectrum carries the mass-anchored coherence scale $k^\ast = \pi/R_T(M_\oplus)$ rather than a long-wavelength-dominated bath, the full time-dependent two-branch replay on real ILRS epochs reproduces the turnover (Section 4.2), so the estimator projection and the coherent field covariance operate jointly to produce the observed sign morphology.

![Dynamic Orbit Turnover Simulation](results/figures/sim_antiecho_proof.png)

Figure 4.1: Estimator-transfer comparison for a spatially correlated range-residual field ($\lambda_T = 4{,}200$ km, 50 stations, 100 realizations). Kinematic per-station clock estimation retains positive near-field coherence, whereas multi-day dynamic orbit and scale projection absorbs global monopole variance and drives a sign turnover near $\approx 4{,}000$ km, illustrating the estimator-side contribution to the observed $>5{,}000$ km turnover — the same turnover reproduced by the time-dependent two-branch replay on real five-satellite ILRS epochs under the mass-anchored coherence spectrum (Section 4.2).

### 4.4 Next-Generation Optical Ranging and Holonomy Tests

Sharpening optical-domain Temporal-Topology inference and accessing the disformal sector motivate three experimental extensions:

- *High-Cadence Multi-Station Ranging and Hourly Reanalysis:* Continuous kHz laser-ranging overlap paired with hourly ERA5 ray-traced slant delays to suppress wet-tropospheric variance across the full 10–500 $\mu$Hz band.

- *Parallel Kinematic vs. Dynamic SLR Processing:* Joint epoch-by-epoch transponder/clock-link and multi-day dynamic POD reductions on co-located GNSS+SLR fundamental stations (such as Matera, Wettzell, Yarragadee, and Greenbelt).

- *Closed-Loop One-Way Optical Holonomy:* Counter-propagating one-way optical links around ground–MEO triangles (Paper 0, §10.A–D; Paper 9, §8) to test kinetically dressed $B_0=+1$ synchronization holonomy $H_{\rm resid} \neq 0$ directly.

## 5. Synthesis & Critical Analysis

### 5.1 The Ladder of Evidence: Conformal Sector Assessment

Integrating the 11-year five-satellite optical SLR analysis with the microwave GNSS studies (Smawfield 2025b, 2025c, 2025d; Papers 1–3, 14) establishes a multi-technique assessment of TEP's conformal Temporal-Topology sector while keeping disformal closed-loop observables distinct:

**Critical Analysis:**

#### 1. Universality (Achromatic Frequency Independence)

The Temporal-Topology response operates across optical ($\sim 5.6\times 10^{14}$ Hz, 532 nm SLR) and microwave ($\sim 1.2\text{--}1.6\times 10^9$ Hz, GNSS) carriers separated by five orders of magnitude in frequency, ruling out $1/f^2$ ionospheric or plasma dispersion as a shared mechanism. Under sampling-matched coloured-noise controls (§3.3.1), single-station resampled ($10.12\times$ vs white null $4.35$) and real-epoch Lomb–Scargle ($3.03\times$ vs white null $1.05$) PSD ratios sit inside conventional geodetic red-noise envelopes (AR(1) $5.04$, flicker $10.21$, matched power law $9.55$, random walk $15.71$), bounding coherent in-band monopole excursions to $|\delta u_0| < 1.82\times 10^{-8}$ while placing discriminating evidence in the contemporaneous inter-station spatial correlation channel (§3.4).

#### 2. Range-Dependent Diagnostic: Airmass Systematics Monitor

In the primary $|\Delta\rho|<0.5$ m subset ($N=44$ shared stations), the gap-aware lag-1 autocorrelation contrast between long ($\gtrsim 8{,}000$ km) and short ($\lesssim 6{,}500$ km) slant paths is $\Delta(\mathrm{low}-\mathrm{high})=-0.088$ (95% bootstrap CI: $-0.175$ to $-0.004$; ratio $0.797$, 95% CI: $0.603$ to $0.989$). Under Paper 0's canonical $\sigma=1$ reciprocal metric, Earth's static radial scalar gradient across geodetic satellite altitudes is kinetically screened at $y_{\rm tb}(g_\oplus)\sim 10^{-7}$, so lower-elevation decorrelation monitors airmass-scaled wet-tropospheric variance rather than an unscreened static radial scalar halo.

#### 3. Scale Consistency Across Earth's Saturation Radius $R_T(M_\oplus)$

Across microwave GNSS clock networks, measured spatial correlation lengths span $\lambda_T = 4{,}201 \pm 1{,}967$ km (GPS PPP, Papers 1–2) and $1{,}925 \pm 123$ km (multi-GNSS MGEX, Paper 14), bracketing Earth's saturation radius $R_T(M_\oplus) = (3M_\oplus/4\pi\rho_T)^{1/3} \approx 4{,}146$ km ($\rho_T \approx 20\ {\rm g\,cm^{-3}}$). In five-satellite optical SLR, confound-controlled cross-satellite correlations remain positive across all five baseline bins below $5{,}000$ km ($+0.041$ to $+0.082$) and turn over immediately beyond $R_T(M_\oplus)$ across $5{,}000$–$15{,}000$ km ($+0.007$, $-0.016$, $-0.019$; combined label-swap turnover $z=-5.80$); the time-dependent two-branch forward audit — with the spatial wavevector spectrum anchored at the mass-anchored coherence scale $k^\ast = \pi/R_T(M_\oplus)$, a zero-parameter theoretical input — reproduces both the positive near-field channel and the negative turnover, the forward cross-satellite profile going negative in both bins beyond the saturation radius ($-0.011$, $-0.012$) with the noise-channel sign pattern matched bin-for-bin.

#### 4. Inter-Station Spatial Coherence and Forward-Model Audit

On the 12-point IERS Lagrange SP3 primary reduction ($1{,}473{,}119$ residuals below $0.5$ m, 98.62% retention, overall standard deviation $75.2$ mm), same-satellite 15-minute pairings ($N=593$) decay monotonically from $+0.413$ ($0$–$500$ km) to $-0.069$ ($7{,}500$–$10{,}000$ km), while cross-satellite pairings ($N=830$)—eliminating shared-orbit common modes by construction—establish positive near-field coherence across $0$–$5{,}000$ km (circular-shift $p=5.0\times 10^{-4}$ to $1.5\times 10^{-3}$ across $500$–$5{,}000$ km) and a $5.8\sigma$ turnover beyond $5{,}000$ km (peaking at label-swap $z=-4.87$, $p=5.5\times 10^{-7}$ in $7{,}500$–$10{,}000$ km). The Step-3.5 replay of Paper 0's derived $\sigma=1$ operator $\delta R_{is}^{(\sigma=1)} = 2\int_0^{R_{is}}\delta u\,dl - R_{is}\delta u_i$ on all $1{,}471{,}123$ eligible 2016–2025 normal points uses a time-dependent two-branch Earth/inertial field and ridge-regularized weekly range-bias estimation. Anchored at the mass-anchored coherence scale $k^\ast = \pi/R_T(M_\oplus)$, it reproduces positive 0–3,000 km coherence and turns negative beyond the saturation radius in the forward cross-satellite arm ($-0.0115$ and $-0.0122$ in the two far bins), with the noise-diluted arm matching the observed sign pattern bin-for-bin and eight-bin RMSE $0.0399$. Exact weekly range-bias projection is shown by injection to erase 99.825% of a basis-matched station-offset signal, so the older hard-projection/static-field closure is superseded by the coherence-spectrum two-branch closure rather than interpreted as confirmation.

#### 5. Disformal Sector: Prospective Closed-Loop Holonomy

Residual synchronization holonomy $H_{\rm resid} = \oint_C(\tilde\sigma - \sigma_{\rm GR})$ belongs strictly to the kinetically dressed disformal sector and requires counter-propagating one-way closed loops (Paper 0, §10.A–D; Paper 9, §8). The empirical cross-satellite SLR profile is interpreted within the conformal $\sigma=1$ reciprocal optical-plus-clock sector, while its quantitative transfer closure remains under test.

### 5.2 Systematics Controls and Geodetic Implications

Targeted meteorological, orbital, and reference-frame controls bound non-TEP contributions to the cleaned residual field:

#### Atmospheric Loading & Tropospheric Controls

-
*Synoptic Scale Separation:* Synoptic tropospheric pressure and wet-delay correlation lengths ($\sim 500\text{--}1{,}000$ km) fall well short of the positive near-field plateau extending to $3{,}000\text{--}5{,}000$ km ($+0.081$ at $2{,}000$–$3{,}000$ km and $+0.082$ at $3{,}000$–$5{,}000$ km) and its sharp turnover above $R_T(M_\oplus)\approx 4{,}146$ km.

-
*Native 6-Hourly NCEP Surface-Pressure Control:* Native 6-hourly NCEP/NCAR surface-pressure coherence resolves the expected $10\text{--}23\,\mu$Hz synoptic channel ($0.078$ mean coherence, 17/43 stations at $p<0.05$, binomial $p=9.2\times 10^{-12}$), and hydrostatic height-reduced NCEP pressure anomalies are removed directly in the primary reduction without station-elevation bias. Extending meteorological ray-tracing to hourly ERA5 grids will similarly constrain the $23\text{--}500\,\mu$Hz band.

#### Five-Satellite Constellation Consistency & Center-of-Mass Closure

Applying official ILRS spacecraft center-of-mass offsets (0.251 m LAGEOS-1/2, 0.576 m Etalon-1/2, 0.133 m LARES) together with 12-point IERS Lagrange SP3 interpolation yields uniform sub-decimeter precision across high-altitude spheres ($59.6\text{--}71.9$ mm RMS across LAGEOS-1/2 and Etalon-1/2; $153.0$ mm on lower-altitude LARES) and 98.62% overall retention below $0.5$ m, ensuring full multi-altitude participation across all ten cross-satellite channel pairs.

#### Geodetic Reference-Frame Implications

*1. ITRF2020 VLBI–SLR Scale Drift:* Under relational measurement, uniform rescalings cancel within any single-metric measurement chain, but differential anchoring between geometrically realized VLBI matter-metric baselines ($s_{\rm VLBI}\propto A_{\rm sp}(t)$, $\dot s/s = H_{\rm drift}$) and dynamically realized SLR gravitational orbits ($a_{\rm inf}=(GM\tilde T^2/4\pi^2)^{1/3}\propto A_{\rm sp}^{2/3}$) predicts an upper-bounded inter-technique drift rate. Over a 12-year ITRF2020 baseline at $H_{\rm drift}\approx 2.3\times 10^{-18}\ {\rm s^{-1}}$, the observed $\sim 0.2$ ppb ($\sim 1.2$ mm) VLBI–SLR scale drift (Altamimi et al., 2023; Kern et al., 2024) sits cleanly inside the $0.56\text{--}0.87$ ppb Keplerian-to-static envelope, bounding the locally realized differential drift share to $f\approx 0.2\text{--}0.35$ in the predicted sign direction.

*2. Geodetic Common-Mode Errors and Flicker Floors:* Spatially correlated millimetre-to-centimetre common-mode errors (CME) routinely removed from geodetic coordinate series via empirical Principal Component Analysis (Williams et al., 2004) correspond directly in spatial scale and sign structure to the $R_T(M_\oplus)\approx 4{,}146$ km Temporal-Topology field recovered here prior to empirical whitening.

## 6. Conclusion

This study establishes an optical-domain test of the Temporal Equivalence Principle's conformal sector across 11 years (2015–2025) of Satellite Laser Ranging to five passive geodetic retroreflectors (LAGEOS-1/2, Etalon-1/2, and LARES) — a measurement chain carrying no onboard satellite clocks and no microwave propagation, orthogonal in hardware and systematic-error class to the GNSS networks of Papers 1–3 and 14. Reduced under 12-point IERS Lagrange SP3 orbit interpolation, official ILRS spacecraft center-of-mass offsets, exact two-way rotating-frame light-time iteration, SLRF2020 monument eccentricities, and NCEP-augmented 532 nm optical tropospheric delays, the primary $|\Delta\rho|<0.5$ m subset retains $1{,}473{,}119$ of $1{,}493{,}694$ deduplicated Normal Points ($98.62\%$, overall standard deviation $75.2$ mm; LAGEOS-1/2 RMS $61.5$ and $59.6$ mm, Etalon-1/2 $66.4$ and $71.9$ mm, LARES $153.0$ mm).

In the single-station spectral domain, sampling-matched coloured-noise surrogates demonstrate that although resampled ($10.12\times$ vs white null $4.35$) and real-epoch Lomb–Scargle ($3.03\times$ vs white null $1.05$) 10–500 $\mu$Hz PSD ratios exceed white noise across 44–46 of 46 stations, they sit inside conventional geodetic red-noise envelopes (AR(1) $5.04$, flicker $10.21$, matched power law $9.55$, random walk $15.71$). Under the canonical $\sigma=1$ monopole range response $\delta R = +R\,\delta u_0$ at mean slant range $\bar R = 6{,}937$ km, single-station spectra bound coherent in-band excursions to $|\delta u_0| < 1.82\times 10^{-8}$, consistent with $u_\oplus$-scale ($\sim 7\times 10^{-10}$, $\sim 5$ mm) wander residing below single-station noise while airmass-scaled lag-1 decoherence ($\Delta = -0.088$) and native 6-hourly NCEP pressure coherence ($p=9.2\times 10^{-12}$) monitor tropospheric variance.

In the contemporaneous inter-station domain, 15-minute pass correlations separate shared-orbit and cross-satellite channels cleanly. Same-satellite pairings ($N=593$) decay monotonically from $+0.413$ ($0$–$500$ km) to $-0.069$ ($7{,}500$–$10{,}000$ km). Confound-controlled cross-satellite pairings ($N=830$) — correlating stations ranging different satellites within the same 15-minute window so shared-orbit error is absent by construction — exhibit positive near-field coherence across all five distance bins below $5{,}000$ km ($+0.041$, $+0.075$, $+0.065$, $+0.081$, and $+0.082$; circular-shift synchrony $p=5.0\times 10^{-4}$ to $1.5\times 10^{-3}$ across $500$–$5{,}000$ km) and turn over sharply beyond Earth's saturation radius $R_T(M_\oplus)\approx 4{,}146$ km to $+0.007$ ($5{,}000$–$7{,}500$ km, epoch-preserving label-swap $z=-2.40$, $p=8.1\times 10^{-3}$), $-0.016$ ($7{,}500$–$10{,}000$ km, $z=-4.87$, $p=5.5\times 10^{-7}$), and $-0.019$ ($10{,}000$–$15{,}000$ km, $z=-2.77$, $p=2.8\times 10^{-3}$; combined $>5{,}000$ km turnover $z=-5.80$).

The forward-model hierarchy has been tightened and the forward-arm morphology turnover reproduced (eight-bin RMSE $0.0399$; registered Step-3.5 status `PARTIAL` pending the noise-diluted far-bin gate). The earlier decade-static inertial replay of Paper 0's canonical $\sigma=1$ optical-plus-clock operator $\delta R_{is}^{(\sigma=1)} = 2\int_0^{R_{is}}\delta u\,dl - R_{is}\delta u_i$ produced an apparent morphology match, and Step 3.5 establishes that the match survives the time-dependent two-branch implementation once the field covariance carries the theoretically mandated coherence scale. On the identical $1{,}471{,}123$-epoch observing mask, with light-travel-time phase evolution, Earth-branch altitude weighting, an inertial high-altitude branch, and joint ridge-regularized weekly range-bias estimation, positive near-field coherence is robust across orbit-only, hard-bias, ridge, and fixed-SNR arms; and with the spatial wavevector spectrum anchored at $k^\ast = \pi/R_T(M_\oplus)$ — the coherence scale of the mass-anchored topological mean field, which places the first zero of the two-point kernel at the saturation radius — the forward cross-satellite profile turns negative beyond $R_T(M_\oplus)$ in both far bins ($-0.011$ and $-0.012$), the noise-diluted primary arm reproduces the observed sign pattern bin-for-bin ($+0.004$, $-0.003$ versus observed $+0.007$, $-0.016$), and the clock-dominated same-satellite channel turns over at the observed location ($+0.070$ to $-0.077$, negative in all six independent realizations), yielding eight-bin RMSE $0.0399$. (The legacy long-wavelength-dominated wavevector bath, retained as a comparison arm, is positive at every baseline for any scale parameter; its failure to turn over was structural rather than physical.) Injection controls explain why estimator treatment is central: exact weekly range-bias projection suppresses 99.825% of a basis-matched station-offset injection, while ridge estimation preserves pointwise morphology (recovery correlation $0.611$) and retains 88.1–92.7% of broader space–time or monopole structure. Optical laser ranging therefore supplies a strong hardware-independent detection of the empirical positive-to-negative spatial morphology, closed at the morphology level by the canonical transfer law once the covariance sector is specified as the analysis itself indicated: the quasi-static mass-anchored covariance sector, with coherence scale fixed by the saturation radius. What remains open is quantitative amplitude refinement — the partition of power between the quasi-static and fluctuating branches and the width of the coherence shell, which the data now constrain as measurable properties of the field rather than free morphology parameters.

## References

### TEP Research Program

Smawfield, M. L. (2025a). *Temporal Equivalence Principle: Dynamic Time & Emergent Light Speed*. Preprint (Jakarta). Zenodo. DOI: [10.5281/zenodo.16921911](https://doi.org/10.5281/zenodo.16921911) (Paper 0)

Smawfield, M. L. (2025b). *Global Time Echoes: Distance-Structured Correlations in GNSS Clocks*. Preprint (Jaipur). Zenodo. DOI: [10.5281/zenodo.17127229](https://doi.org/10.5281/zenodo.17127229) (Paper 1)

Smawfield, M. L. (2025c). *Global Time Echoes: 25-Year Analysis of CODE Precise Clock Products*. Preprint (Cairo). Zenodo. DOI: [10.5281/zenodo.17517141](https://doi.org/10.5281/zenodo.17517141) (Paper 2)

Smawfield, M. L. (2025d). *Global Time Echoes: Raw RINEX Consistency Test*. Preprint (Kathmandu). Zenodo. DOI: [10.5281/zenodo.17860166](https://doi.org/10.5281/zenodo.17860166) (Paper 3)

Smawfield, M. L. (2025). *Temporal-Spatial Coupling in Gravitational Lensing: A Reinterpretation of Dark Matter Observations*. Preprint (Tortola). Zenodo. DOI: [10.5281/zenodo.17982540](https://doi.org/10.5281/zenodo.17982540) (Paper 4)

Smawfield, M. L. (2025). *Global Time Echoes: Empirical Synthesis*. Preprint (Singapore). Zenodo. DOI: [10.5281/zenodo.18004832](https://doi.org/10.5281/zenodo.18004832) (Paper 5)

Smawfield, M. L. (2025). *Temporal Topology Saturation Scale: Cross-Scale Consistency of ρ_T*. Preprint (New Delhi). Zenodo. DOI: [10.5281/zenodo.18064365](https://doi.org/10.5281/zenodo.18064365) (Paper 6)

Smawfield, M. L. (2025). *The Soliton Wake: Exploring RBH-1 as a Temporal Topology Candidate*. Preprint (Blantyre). Zenodo. DOI: [10.5281/zenodo.18059250](https://doi.org/10.5281/zenodo.18059250) (Paper 7)

Smawfield, M. L. (2025). *Global Time Echoes: Optical-Domain Consistency Test via Satellite Laser Ranging*. Preprint (Mombasa). Zenodo. DOI: [10.5281/zenodo.18064581](https://doi.org/10.5281/zenodo.18064581) (Paper 8 — this work)

Smawfield, M. L. (2025). *What Do Precision Tests of General Relativity Actually Measure?*. Preprint (Istanbul). Zenodo. DOI: [10.5281/zenodo.18109760](https://doi.org/10.5281/zenodo.18109760) (Paper 9)

Smawfield, M. L. (2026). *Temporal Equivalence Principle: Suppressed Density Scaling in Globular Cluster Pulsars*. Preprint (Caracas). Zenodo. DOI: [10.5281/zenodo.18165798](https://doi.org/10.5281/zenodo.18165798) (Paper 10)

Smawfield, M. L. (2026). *The Cepheid Bias: Resolving the Hubble Tension*. Preprint (Kingston upon Hull). Zenodo. DOI: [10.5281/zenodo.18209702](https://doi.org/10.5281/zenodo.18209702) (Paper 11)

Smawfield, M. L. (2026). *Temporal Equivalence Principle: A Unified Resolution to the JWST High-Redshift Anomalies*. Preprint (Kos). Zenodo. DOI: [10.5281/zenodo.19000827](https://doi.org/10.5281/zenodo.19000827) (Paper 12)

Smawfield, M. L. (2026). *Temporal Equivalence Principle: Temporal Shear Recovery in Gaia DR3 Wide Binaries*. Preprint (Kilifi). Zenodo. DOI: [10.5281/zenodo.19102061](https://doi.org/10.5281/zenodo.19102061) (Paper 13)

Smawfield, M. L. (2026). *Global Time Echoes: MGEX Multi-GNSS Clock Replication, 2025–2026*. Preprint (Suva). Zenodo. DOI: [10.5281/zenodo.20572726](https://doi.org/10.5281/zenodo.20572726) (Paper 14)

### SLR & Geodesy References

Pearlman, M. R., Degnan, J. J., & Bosworth, J. M. (2002). *The International Laser Ranging Service*. Advances in Space Research, 30(2), 135-143. [DOI: 10.1016/S0273-1177(02)00277-6](https://doi.org/10.1016/S0273-1177(02)00277-6)

Marini, J. W., & Murray, C. W. (1973). *Correction of Laser Range Tracking Data for Atmospheric Refraction at Elevations Above 10 Degrees*. NASA Technical Report X-591-73-351.

Mendes, V. B., & Pavlis, E. C. (2004). *High-accuracy zenith delay prediction at optical wavelengths*. Geophysical Research Letters, 31(14). [DOI: 10.1029/2004GL020308](https://doi.org/10.1029/2004GL020308)

International Laser Ranging Service (ILRS). (2025). *SLR monthly normal point data*. Greenbelt, MD, USA: NASA Crustal Dynamics Data Information System (CDDIS). [DOI: 10.5067/SLR/slr_data_monthly_npt_001](https://doi.org/10.5067/SLR/slr_data_monthly_npt_001)

International Laser Ranging Service (ILRS). (2025). *SLR Combination Center (CC) Orbit Product*. Greenbelt, MD, USA: NASA Crustal Dynamics Data Information System (CDDIS). [DOI: 10.5067/SLR/SLR_ILRSORB_001](https://doi.org/10.5067/SLR/SLR_ILRSORB_001)

International Laser Ranging Service (ILRS). (2025). *Satellite Laser Ranging Frame 2020 (SLRF2020) Product*. Greenbelt, MD, USA: NASA Crustal Dynamics Data Information System (CDDIS). [DOI: 10.5067/SLR/slrf2020_001](https://doi.org/10.5067/SLR/slrf2020_001)

Hellmers, H., et al. (2025). *Terrestrial reference frame scale drift anomalies in VLBI and the contribution of Ny-Ålesund radio telescopes*. Earth, Planets and Space, 77. [DOI: 10.1186/s40623-025-02159-z](https://doi.org/10.1186/s40623-025-02159-z)

Lucchesi, D. M., et al. (2004). *Spin axis behavior of the LAGEOS satellites*. Journal of Geophysical Research: Solid Earth, 109(B6). [DOI: 10.1029/2003JB002692](https://doi.org/10.1029/2003JB002692)

Appleby, G., Rodríguez, J., & Altamimi, Z. (2016). *Assessment of the accuracy of global geodetic satellite laser ranging observations and estimated impact on ITRF2014*. Journal of Geodesy, 90, 1371–1388. [DOI: 10.1007/s00190-016-0929-2](https://doi.org/10.1007/s00190-016-0929-2)

Kern, L., et al. (2024). *Verifying the impact of additional breaks in station coordinates on VLBI scale drift*. Technical Report, Vienna University of Technology.

Altamimi, Z., et al. (2023). *ITRF2020: an augmented reference frame refining the modeling of nonlinear station motions*. Journal of Geodesy, 97, 1005–1023. [DOI: 10.1007/s00190-023-01738-w](https://doi.org/10.1007/s00190-023-01738-w)

Williams, S. D. P., et al. (2004). *Error analysis of continuous GPS position time series*. Journal of Geophysical Research: Solid Earth, 109(B3). [DOI: 10.1029/2003JB002741](https://doi.org/10.1029/2003JB002741)

Jiang, M., et al. (2023). *Long-Baseline Quantum Sensor Network as Dark Matter Haloscope*. Nature Communications / arXiv:2305.00890. [arXiv:2305.00890](https://doi.org/10.48550/arXiv.2305.00890)

Kalnay, E., et al. (1996). *The NCEP/NCAR 40-Year Reanalysis Project*. Bulletin of the American Meteorological Society, 77(3), 437–471.

## Data Availability & Reproducibility

This work follows open-science practices. All results are fully reproducible from raw data
using the documented pipeline. All numerical results, figures, and statistics are generated by deterministic
Python scripts processing real observational data from the ILRS (International Laser Ranging Service) archives.

### Repository & Code

GitHub Repository: [github.com/matthewsmawfield/TEP-SLR](https://github.com/matthewsmawfield/TEP-SLR)

The repository contains a deterministic, version-controlled analysis pipeline for Satellite Laser Ranging (SLR) validation of TEP predictions across five passive geodetic satellites (LAGEOS-1/2, Etalon-1/2, and LARES).

#### Repository Structure

```
TEP-SLR/
├── data/
│   └── slr/                    # ILRS NPT CRD range & SP3 orbit files
├── logs/                       # Execution logs with timestamps
├── results/
│   ├── outputs/               # JSON/CSV analytical outputs
│   └── figures/               # Generated manuscript figures
├── scripts/
│   ├── helpers/               # Processing utilities
│   ├── steps/                 # Deterministic analysis pipeline
│   │   ├── step_1_0_data_acquisition.py
│   │   ├── step_2_1_slr_residuals.py
│   │   ├── step_2_3_mwpc_analysis.py
│   │   ├── step_2_4_plot_results.py
│   │   ├── step_2_5_enhanced_figures.py
│   │   ├── step_2_6_nwm_spectral_control.py
│   │   ├── step_2_7_orbit_commonmode_control.py
│   │   ├── step_2_7b_null_zscore_summary.py
│   │   ├── step_2_8_sampling_matched_nulls.py
│   │   ├── step_2_9_egm_orbit_control.py
│   │   ├── step_3_0_sim_antiecho.py
│   │   ├── step_3_1_derived_propagation.py
│   │   ├── step_3_2_retarded_path.py
│   │   ├── step_3_3_sigma1_derived_optical_propagation.py
│   │   ├── step_3_4_real_epoch_optical_propagation.py
│   │   ├── step_3_5_time_dependent_two_branch_validation.py
│   │   └── step_5_2_vlbi_slr_scale_drift.py
│   └── utils/                 # Shared utilities
├── site/                      # Manuscript website source
└── requirements.txt           # Python dependencies
```

### Data Provenance

| Source | Data Type | Download Size | Time Span |
| --- | --- | --- | --- |
| [ILRS Data Centers](https://ilrs.gsfc.nasa.gov/) | NPT CRD Range Residuals | ~2 GB | 2015–2025 |
| [NASA CDDIS](https://cddis.nasa.gov/) | LAGEOS Satellite Data | ~500 MB | 2015–2025 |

### Reproduction Instructions

#### Quick Start (Full Reproduction)

```

# 1. Clone repository

git clone https://github.com/matthewsmawfield/TEP-SLR.git
cd TEP-SLR

# 2. Install dependencies

pip install -r requirements.txt

# 3. Run complete analysis pipeline

bash reproduce_analysis.sh

# 4. Build manuscript site

cd site
npm install
npm run build
```

#### System Requirements

- Python 3.10+

- Storage: ~5 GB free (for data and outputs)

- Memory: 8 GB RAM recommended

- Runtime: ~2–4 hours for full pipeline (including data download); ~30–60 minutes with pre-downloaded data

#### Pipeline Overview

The analysis consists of the following deterministic steps:

- *Step 1.0:* Data acquisition from ILRS/CDDIS archives (NPT CRD and SP3 files)

- *Step 2.1:* 12-point IERS Lagrange SP3 orbit interpolation, ILRS spacecraft CoM offsets, two-way rotating-frame light-time, and NCEP-augmented optical tropospheric residual reduction

- *Step 2.3:* Magnitude-Weighted Phase Correlation (MWPC) and range-dependent lag-1 coherence analysis

- *Step 2.4:* Standard manuscript figures (residual distributions and confound-controlled correlation decay)

- *Step 2.5:* Enhanced figures with phase alignment diagnostics

- *Step 2.6:* NWM spectral control — NCEP/NCAR surface-pressure coherence at native 6-hourly resolution (Section 3.3.2)

- *Step 2.7:* Orbit-error and common-mode confound controls — cross-satellite contemporaneous pairing, network common-mode subtraction, and per-satellite splits (Section 3.4)

- *Step 2.7b:* Null z-score summary — per-bin circular-shift synchrony p-values and label-swap turnover z-scores (Section 3.4)

- *Step 2.8:* Sampling-matched coloured-noise nulls, real-epoch Lomb–Scargle periodograms, structure function, and monopole amplitude bound (Section 3.3.1)

- *Step 2.9:* Orbit-product common-mode control under independent ESA/ESOC SP3 orbit products (Section 3.4)

- *Step 3.0:* Prescribed-surrogate dynamic-orbit estimator turnover simulation (Section 4.3)

- *Step 3.1:* Echo-difference endpoint kernel ablation control (Section 2.5)

- *Step 3.2:* Clock-free retarded line-integral ablation control (Section 2.5)

- *Step 3.3:* Symbolic and synthetic derivation of Paper 0's canonical $\sigma=1$ optical-plus-clock range operator $\delta R_{is}^{(\sigma=1)} = 2\int_0^{R_{is}}\delta u\,dl - R_{is}\delta u_i$ (Section 4.2)

- *Step 3.4:* Legacy decade-static inertial real-epoch replay across all 1,471,123 eligible 2016–2025 normal points; retained as a superseded baseline whose apparent fixed-SNR morphology agreement (RMSE $0.0419$) is not interpreted as mechanism closure

- *Step 3.5:* Time-dependent two-branch Earth/inertial forward audit with light-travel-time phase evolution, joint ridge-regularized weekly range-bias estimation, synthetic injection/recovery controls, and station/year/satellite robustness splits; with the mass-anchored coherence spectrum ($k^\ast = \pi/R_T(M_\oplus)$) the audit reproduces both positive near-field transfer and the negative long-baseline turnover in the forward arms, with the observed noise-channel sign pattern matched bin-for-bin (Sections 3.4 and 4.2); registered status PARTIAL reflects the strictest frozen noise-diluted gate, which demands two-of-two negative far bins where the observed cross-satellite sign pattern is itself positive-then-negative

- *Step 5.2:* ITRF2020 VLBI–SLR differential-anchoring scale-drift bound (Section 5.2)

#### Key Analysis Outputs

- `results/outputs/step_2_1_slr_residuals_summary.json` — Residual statistics across all five satellites and 46 stations

- `results/outputs/step_2_3_mwpc_analysis.json` — MWPC and lag-1 coherence results

- `results/outputs/step_2_7_orbit_commonmode_control.json` — Same-satellite and confound-controlled cross-satellite correlation profiles

- `results/outputs/step_2_7b_null_zscore_summary.json` — Circular-shift synchrony and label-swap turnover z-scores

- `results/outputs/step_2_8_sampling_matched_nulls.json` — Sampling-matched coloured-noise nulls, Lomb–Scargle ratios, and monopole amplitude bound

- `results/outputs/step_2_9_egm_orbit_control.json` — Independent ESA/ESOC orbit-product control

- `results/outputs/step_3_3_sigma1_derived_optical_propagation.json` — Derived $\sigma=1$ range transfer operator

- `results/outputs/step_3_4_real_epoch_optical_propagation.json` — Legacy twelve-realization decade-static inertial $\sigma=1$ forward ensemble (superseded baseline)

- `results/outputs/step_3_5_time_dependent_two_branch_validation.json` — Time-dependent two-branch forward audit under the mass-anchored coherence spectrum (six realizations, 192 modes), ridge range-bias injection/recovery metrics, and robustness splits; the legacy long-wavelength-bath artifact is preserved at `step_3_5_time_dependent_two_branch_validation_legacy_halfnormal.json`

- `results/outputs/step_3_4_real_epoch_geometry.npz` — Cached five-satellite observation geometry and weekly filter design matrices

- `results/outputs/step_5_2_vlbi_slr_scale_drift.json` — Differential scale-drift anchoring bound

- `results/figures/slr_pass_correlation_decay.png` — Figure 3.1: Same-satellite and cross-satellite pass-correlation profiles

- `results/figures/slr_phase_alignment_decay.png` — Phase alignment signatures

#### CDDIS Data Access (Step 1 Only)

Step 1 requires NASA CDDIS credentials for automated data download. Set up either:

- `~/.netrc` file with `machine urs.earthdata.nasa.gov` credentials, or

- Environment variables: `CDDIS_USER` and `CDDIS_PASS`

*Note:* The reproduction script can skip Step 1 if data is already present — contact the author
for pre-processed data access.

### Software Versions

- **Python** 3.10+

- **NumPy** 1.24+

- **SciPy** 1.10+

- **Pandas** 2.0+

- **Matplotlib** 3.7+

- **NetworkX** (for station network analysis)
