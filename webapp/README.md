---
title: UV-A TiO2 Photocatalysis Screener (PIML-GIN v2.2)
emoji: ⚗️
colorFrom: teal
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# UV-A/TiO₂ Photocatalytic Water Treatment Predictor (PIML-GIN Version 2.2)

Open-access interactive web application accompanying the research article *Physics-Informed Graph Neural Networks with Radiative Geometry for UV-A/TiO₂ Photocatalytic Water Treatment: Anti-Leakage Benchmarking, Treatability Screening, and Intrinsic Kinetics* (Computational Research Team, Department of Chemical Engineering and Analytical Chemistry, Universitat de Barcelona).

## Scientific Capabilities
- **Mode 1 — Zero-Experiment Treatability Screening (Global Screening Mode):** Rapidly classifies candidate organic micropollutants into operational treatability tiers (Slow, Moderate, or Rapid) and evaluates practical one-hour 90% removal (*t*₉₀ ≤ 60 min; out-of-fold area under the receiver operating characteristic curve 0.800 on unseen molecular scaffolds and 0.772 on unseen studies, rising to 0.804 inside the applicability domain, with only 0.22% severe Slow-versus-Rapid errors) paired with 90% conformal uncertainty intervals (87.0%–89.2% empirical coverage).
- **Mode 2 — Single-Point Calibrated Kinetic Regression (Intrinsic Kinetic Mode):** Enforces physical photochemical irradiance scaling (*β*ᵢ = 0.735 ± 0.039). Subtracting a single reference measurement per photoreactor removes cross-laboratory radiometric offsets and achieves within-reactor *R*² = 0.535–0.537 (73.6%–75.3% of predictions within a factor of two, geometric mean fold error 1.66×).
- **Live Aqueous Quantum Chemistry (`GFN2-xTB`):** Instant cached descriptors for all 56 training contaminants and live implicit-water `GFN2-xTB` calculations inside the container for any user-submitted SMILES string.
- **Structural Applicability Domain & Explainability:** Automatic Morgan Tanimoto similarity check (threshold ≥ 0.35), live automatic-differentiation verification across four physical derivative laws (100% compliance), atom-level reactivity sensitivity maps, parametric Langmuir–Hinshelwood and Beer–Lambert response curves, and batch CSV screening.

## Validated Scope
Ultrapure aqueous phase, UV-A irradiation (wavelength 365–366 nm), suspended commercial undoped TiO₂ slurries (Evonik/Degussa P25, pure anatase, and pure rutile), initial concentration 10⁻⁹ to 1.5 × 10⁻³ mol L⁻¹, catalyst loading 10⁻⁵ to 7.5 g L⁻¹, solution pH 2 to 11, and zero added auxiliary oxidants (H₂O₂ or persulfate).
