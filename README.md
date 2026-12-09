# Physics-Informed Graph Neural Networks with Radiative Geometry for UV-A/TiO₂ Photocatalytic Water Treatment

Official public dataset, trained production model, exported intrinsic kinetic parameters, out-of-fold validation predictions, and containerized interactive web application accompanying:

> **Plesu Popescu, A. E.; Bonet Ruiz, J.; Sans, C.; Cabello, R.; Troyano, C.; Villoria Vázquez de Parga, N.; Comes Raig, V.**  
> *Physics-Informed Graph Neural Networks with Radiative Geometry for UV-A/TiO₂ Photocatalytic Water Treatment: Anti-Leakage Benchmarking, Treatability Screening, and Intrinsic Kinetics.*  
> Computational Research Team, Department of Chemical Engineering and Analytical Chemistry, Universitat de Barcelona, Spain.

---

## Overview

Purely empirical machine learning models trained on compiled photocatalytic literature often report high coefficients of determination ($R^2 > 0.85$) under random train–test splitting, yet lose most of their predictive accuracy when evaluated on genuinely new molecular ring scaffolds or independent laboratories. Residual decomposition across 24 peer-reviewed studies further exposes a multi-laboratory **radiometric Simpson's paradox** (within-study irradiance correlation $r = +0.604$ vs. pooled $r = -0.091$) caused by uncalibrated radiometer discrepancies, imposing a theoretical zero-dimensional cross-study ceiling near $R^2 \approx 0.51\text{--}0.63$.

To address these physical and methodological limits, **PIML-GIN Version 2.2** structurally couples:
1. **Atom-and-bond molecular graphs** (41 atom features, 8 bond features) processed by three edge-aware Graph Isomorphism Network layers and enriched with three-dimensional implicit-water semiempirical quantum chemistry descriptors (`GFN2-xTB`, analytical linearized Poisson–Boltzmann water solvation).
2. **Six differentiable photophysical and radiative-geometry laws** embedded directly inside the network architecture: Langmuir–Hinshelwood substrate saturation, radiometric irradiance scaling, Beer–Lambert light attenuation with high-loading turbidity shielding, dissolved oxygen electron scavenging, anatase–rutile crystal-phase activity, and explicit optical geometry (irradiated volume efficiency $\eta_{\text{geom}}$, planar/cylindrical/point beam divergence $d_{\text{div}} \in \{0, 1, 2\}$, and internal lamp confinement).
3. **Two transparent operational modes** with cross-fold 90% conformal uncertainty intervals and Morgan Tanimoto applicability domain guardrails ($T_{\max} \ge 0.35$):
   - **Global Screening Mode:** Validated for zero-experiment preliminary **treatability screening** (three-tier Slow/Moderate/Rapid classification and practical one-hour 90% removal triage).
   - **Intrinsic Kinetic Mode:** Enforces physical photochemical irradiance scaling ($\beta_I \in [0.50, 1.00]$) for **single-point calibrated continuous kinetic regression** and mechanistic parameter recovery.

---

## Repository Structure

```text
.
├── README.md                                        # Project overview, benchmark tables, and reproduction guide
├── LICENSE                                          # MIT License (code) and CC-BY-4.0 notice (dataset)
├── CITATION.cff                                     # Standardized academic citation metadata
├── streamlit_app.py                                 # Interactive Streamlit web application (Streamlit Community Cloud entry point)
├── requirements.txt                                 # Lightweight CPU Python dependencies for Streamlit Community Cloud
├── packages.txt                                     # Debian system libraries for RDKit molecular rendering
├── .streamlit/config.toml                           # Clean light scientific theme configuration
├── data/
│   ├── uv_tio2_fair_dataset_v2_final.csv            # 462 verified ultrapure-water UV-A/TiO2 records (42 columns)
│   ├── cv_splits_v2.json                            # Frozen 5-fold Bemis-Murcko scaffold, study-grouped, and diagnostic 5x5 random splits
│   └── xtb_descriptors_56.json                      # Implicit-water GFN2-xTB quantum descriptors for all 56 compounds
├── results/
│   ├── piml_gin_v2_2_intrinsic_params.json          # Exported production physical parameters (Global & Intrinsic modes)
│   ├── ensemble_v2_2_oof_predictions.csv            # Out-of-fold predictions, 90% conformal intervals, Tanimoto AD & autograd derivatives
│   └── tabular_baselines_oof_predictions.csv        # Out-of-fold predictions for all six tabular baselines on identical splits
└── webapp/
    ├── app.py                                       # Gradio interactive web application (screening, calibration & batch CSV)
    ├── model_core.py                                # PyTorch Geometric architecture, live GFN2-xTB runner & diagnostics
    ├── piml_gin_v2_2_deploy_bundle.pt               # Frozen five-seed production ensembles (Global & Intrinsic modes)
    ├── batch_template.csv                           # Example input table for batch screening
    ├── Dockerfile                                   # Reproducible Docker container with micromamba, xtb, RDKit & PyTorch CPU
    ├── requirements.txt                             # Python package dependencies
    └── README.md                                    # Hugging Face Spaces deployment metadata
```

---

## Key Anti-Leakage Benchmark Results ($n = 462$, 24 Primary Studies)

### 1. Continuous Regression & Safe Extrapolation (Out-of-Fold)

| Validation Split | Model | Global $R^2$ ($k_{\text{app}}$) | Root Mean Squared Error ($\log_{10}$) | Fluence $R^2$ ($k_F$) | Single-Point Calibrated Within-Study $R^2$ | Dilute-Slurry Error ($[\text{TiO}_2] < 0.01\text{ g L}^{-1}$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Random 5×5 (diagnostic leaky control) | XGBoost | 0.770 | 0.276 | — | — | — |
| Bemis–Murcko Scaffold (33 groups) | XGBoost | 0.233 | 0.503 | 0.660 | 0.251 | 1.906 |
| Bemis–Murcko Scaffold (33 groups) | **PIML-GIN v2.2 Global** | **0.448** | **0.427** | **0.755** | 0.477 | **0.606** |
| Bemis–Murcko Scaffold (33 groups) | **PIML-GIN v2.2 Intrinsic** | −0.298 | 0.655 | 0.425 | **0.537** (75.3% $\le 2\times$) | 0.680 |
| Study-Grouped (24 laboratories) | XGBoost | 0.265 | 0.493 | 0.674 | 0.327 | 1.823 |
| Study-Grouped (24 laboratories) | **PIML-GIN v2.2 Global** | **0.415** | **0.440** | **0.741** | 0.474 | **0.641** |
| Study-Grouped (24 laboratories) | **PIML-GIN v2.2 Intrinsic** | −0.306 | 0.656 | 0.421 | **0.535** (73.6% $\le 2\times$) | 0.720 |

### 2. Zero-Experiment Treatability Screening (Uncalibrated Global Screening Mode)

| Screening Benchmark | Validation Split | Area Under ROC Curve [95% CI] | Balanced Accuracy | Overall Accuracy | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| One-Hour 90% Removal ($t_{90} \le 60\text{ min}$) | Scaffold | **0.800** [0.757, 0.838] | **0.715** | 71.4% | Outperforms XGBoost (0.767 / 0.669) |
| One-Hour 90% Removal ($t_{90} \le 60\text{ min}$) | Study | **0.772** [0.730, 0.813] | **0.725** | 72.5% | **0.804 / 0.743** inside applicability domain ($n = 271$) |
| Recalcitrant vs. Treatable ($k_{\text{app}} \ge 0.01\text{ min}^{-1}$) | Scaffold / Study | **0.825** / **0.798** | 0.654 / 0.643 | 91.6% / 91.1% | 0 of 50 slow runs misclassified as rapid |
| Rapid Degradation ($k_{\text{app}} \ge 0.10\text{ min}^{-1}$) | Scaffold / Study | **0.846** / **0.847** | 0.715 / 0.701 | 78.4% / 82.0% | **0.877** inside applicability domain |
| Three-Tier Scale (Slow / Moderate / Rapid) | Scaffold / Study | 0.835 / 0.823 (mean ordinal) | 0.571 / 0.557 | 70.1% / 73.4% | Only **0.22%** (1/462) extreme Slow↔Rapid errors |

- **Physical Derivative Verification:** 100.0% simultaneous compliance across all 462 out-of-fold predictions verified via PyTorch automatic differentiation.
- **Conformal 90% Prediction Intervals:** 87.0% empirical coverage under scaffold validation and 89.2% under study validation.

---

## Quick Start

### Loading the Exported Intrinsic Kinetic Parameters (Python)

```python
import json

with open("results/piml_gin_v2_2_intrinsic_params.json", "r", encoding="utf-8") as f:
    params = json.load(f)

print(params["intrinsic_kinetic_mode"]["decoded_physical_values"])
```

### Running the Interactive Web Application Locally (Streamlit)

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

### Running the Full Containerized Web Application Locally with Live `GFN2-xTB` (Docker)

```bash
cd webapp
docker build -t uv-tio2-piml-gin .
docker run -p 7860:7860 uv-tio2-piml-gin
```

Then open `http://localhost:7860` in your browser. The Docker container bundles the native `GFN2-xTB` binary for live implicit-water quantum chemistry calculations on arbitrary user-supplied SMILES strings.

---

## Validated Operating Scope

- **Matrix:** Ultrapure or laboratory-grade deionized water (no auxiliary H₂O₂, persulfate, or organic scavengers).
- **Irradiation:** UV-A light (wavelength 365–366 nm).
- **Catalysts:** Suspended commercial, undoped TiO₂ slurries (Evonik/Degussa P25, pure anatase, and pure rutile).
- **Operating Ranges:** $C_0 \in [10^{-9}, 1.5 \times 10^{-3}]\text{ mol L}^{-1}$, $[\text{TiO}_2] \in [10^{-5}, 7.5]\text{ g L}^{-1}$, pH 2–11, temperature 289–323 K.

---

## License

Source code and deployment scripts are released under the **MIT License** (`LICENSE`). The curated literature dataset is additionally provided under **CC-BY-4.0**.
