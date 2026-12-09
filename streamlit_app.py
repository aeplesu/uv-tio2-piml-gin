"""
UV-A/TiO2 Photocatalytic Water Treatment Predictor — Interactive Streamlit Web Application
Powered by PIML-GIN Version 2.2 (Aqueous GFN2-xTB + Graph Isomorphism Network + Six Photophysical Laws)

Computational Research Team | Department of Chemical Engineering and Analytical Chemistry,
Universitat de Barcelona
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# Allow importing model_core from ./webapp while running from repository root
ROOT_DIR = Path(__file__).resolve().parent
WEBAPP_DIR = ROOT_DIR / "webapp"
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from model_core import (
    PIMLGINPredictor,
    LAMP_PRESETS,
    SOURCE_GEOM_MAP,
    CATALYST_PRESETS,
    estimate_d_bet_nm,
)

st.set_page_config(
    page_title="UV-A/TiO2 Photocatalysis Screener (PIML-GIN v2.2)",
    page_icon="⚗️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Subtle custom CSS polish
st.markdown(
    """
    <style>
      .block-container { padding-top: 1.2rem; padding-bottom: 2.0rem; max-width: 1380px; }
      div[data-testid="stTabs"] button { font-weight: 600; font-size: 0.96rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading frozen five-seed PIML-GIN v2.2 production ensemble...")
def load_predictor() -> PIMLGINPredictor:
    default_bundle = WEBAPP_DIR / "piml_gin_v2_2_deploy_bundle.pt"
    bundle_path = Path(os.environ.get("PIML_BUNDLE_PATH", str(default_bundle)))
    if not bundle_path.exists():
        alt_path = ROOT_DIR / "piml_gin_v2_2_deploy_bundle.pt"
        if alt_path.exists():
            bundle_path = alt_path
    return PIMLGINPredictor(str(bundle_path))


PREDICTOR = load_predictor()
CATALOG_BY_NAME = {c["name"]: c for c in PREDICTOR.catalog}
PRESET_NAMES = ["Custom SMILES"] + sorted(CATALOG_BY_NAME.keys())

# Initialize session state defaults (4-Nitrophenol + Degussa P25)
_DEFAULTS = {
    "preset_compound": "4-Nitrophenol" if "4-Nitrophenol" in CATALOG_BY_NAME else "Custom SMILES",
    "smiles_in": "O=[N+]([O-])c1ccc(O)cc1",
    "c0_in": 10.0,
    "ph_in": 6.0,
    "ion_chk": True,
    "pka_in": 7.15,
    "temp_in": 25.0,
    "do_in": 9.0,
    "cat_preset": list(CATALYST_PRESETS.keys())[0],
    "tio2_in": 1.0,
    "af_in": 0.80,
    "bet_in": 50.0,
    "cry_in": 21.0,
    "pzc_in": 6.25,
}
for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


def _on_compound_change():
    name = st.session_state["preset_compound"]
    if name != "Custom SMILES" and name in CATALOG_BY_NAME:
        c = CATALOG_BY_NAME[name]
        st.session_state["smiles_in"] = c["smiles"]
        st.session_state["c0_in"] = float(c["median_C0_mg_L"])
        st.session_state["ph_in"] = float(np.clip(float(c["median_pH"]), 2.0, 11.0))
        has_pka = c["pKa_dominant"] is not None
        st.session_state["ion_chk"] = bool(has_pka)
        st.session_state["pka_in"] = float(c["pKa_dominant"]) if has_pka else 7.0


def _on_catalyst_change():
    cat_name = st.session_state["cat_preset"]
    if cat_name in CATALYST_PRESETS:
        af, bet, d_cr, pzc = CATALYST_PRESETS[cat_name]
        st.session_state["af_in"] = float(af)
        st.session_state["bet_in"] = float(bet)
        st.session_state["cry_in"] = float(d_cr)
        st.session_state["pzc_in"] = float(pzc)


def _format_kpi_card(res: dict, cal_offset: float, cal_requested_in_global: bool) -> str:
    ad = res["ad"]
    tr = res["treatability"]
    ad_bg = "#ECFDF5" if ad["in_ad"] else "#FFFBEB"
    ad_border = "#0E7C7B" if ad["in_ad"] else "#B45309"
    ad_badge = (
        "INSIDE APPLICABILITY DOMAIN (Higher Confidence)"
        if ad["in_ad"]
        else "OUTSIDE STRUCTURAL DOMAIN (Extrapolation Warning)"
    )

    k_app = res["k_app_min_1"]
    k_lo, k_hi = res["k_app_ci90"]
    t90 = res["t90_min"]

    if res["mode"] == "global":
        mode_banner = (
            "<div style='background:#F1F5F9;border-left:4px solid #1B365D;padding:10px 13px;border-radius:6px;margin-bottom:11px;font-size:0.86rem;color:#1E293B;'>"
            "<b>Operational Guidance (Global Screening Mode):</b> Uncalibrated cross-study outputs are validated for preliminary <b>treatability screening</b> (tier ranking and 1-hour removal triage). "
            "For continuous parametric regression in a specific photoreactor, switch to <b>Intrinsic Kinetic Mode</b> and apply a single-point reactor calibration."
            + (
                "<br><span style='color:#B45309;font-weight:600;'>Note: Single-point calibration checkbox was ignored in Global Screening Mode — switch to Intrinsic Kinetic Mode to apply it.</span>"
                if cal_requested_in_global
                else ""
            )
            + "</div>"
        )
    else:
        if abs(cal_offset) > 1e-9:
            mode_banner = (
                f"<div style='background:#ECFDF5;border-left:4px solid #0E7C7B;padding:10px 13px;border-radius:6px;margin-bottom:11px;font-size:0.86rem;color:#1E293B;'>"
                f"<b>Single-Point Calibrated Intrinsic Kinetic Mode:</b> Reactor radiometric offset applied (&Delta;log<sub>10</sub> k = <b>{cal_offset:+.3f}</b>). "
                f"Parametric curves below reflect calibrated continuous kinetic predictions (benchmark accuracy: 73.6%–75.3% within a factor of 2).</div>"
            )
        else:
            mode_banner = (
                "<div style='background:#FFFBEB;border-left:4px solid #B45309;padding:10px 13px;border-radius:6px;margin-bottom:11px;font-size:0.86rem;color:#1E293B;'>"
                "<b>Uncalibrated Intrinsic Kinetic Mode:</b> Physical irradiance scaling (&beta;<sub>I</sub> = 0.738) is active. "
                "For absolute rate values in your specific photoreactor, enable <b>Single-Point Reactor Calibration</b> on the left with one measured reference rate.</div>"
            )

    lh_ok = res["autograd_dC0"] <= 1e-6
    rad_ok = res["autograd_dI"] >= -1e-6
    eta_ok = res["autograd_dEta"] >= -1e-6
    div_ok = res["autograd_dDiv"] <= 1e-6
    auto_str = (
        f"&part;log k/&part;log C<sub>0</sub> = <b>{res['autograd_dC0']:+.3f}</b> ({'PASS' if lh_ok else 'CHECK'}) &nbsp;|&nbsp; "
        f"&part;log k/&part;log I = <b>{res['autograd_dI']:+.3f}</b> ({'PASS' if rad_ok else 'CHECK'}) &nbsp;|&nbsp; "
        f"&part;log k/&part;log &eta; = <b>{res['autograd_dEta']:+.3f}</b> ({'PASS' if eta_ok else 'CHECK'}) &nbsp;|&nbsp; "
        f"&part;log k/&part;d<sub>div</sub> = <b>{res['autograd_dDiv']:+.3f}</b> ({'PASS' if div_ok else 'CHECK'})"
    )
    disp_dip = res["q_info"].get("live_dipole_D", res["q_info"]["dipole_D"])

    return f"""
    <div style="border: 1px solid #CBD5E1; border-radius: 10px; padding: 16px; background: #FFFFFF; margin-bottom: 12px;">
      {mode_banner}

      <div style="background: {tr['tier_bg']}; border: 1.5px solid {tr['tier_color']}; border-radius: 8px; padding: 12px 14px; margin-bottom: 12px;">
        <div style="display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px;">
          <div>
            <span style="font-size: 0.78rem; text-transform: uppercase; color: #475569; font-weight: 600;">Treatability Screening Tier</span><br>
            <span style="font-size: 1.28rem; font-weight: 700; color: {tr['tier_color']};">{tr['tier']}</span>
            <span style="font-size: 0.85rem; color: #334155;"> &nbsp;({tr['tier_range']})</span>
          </div>
          <div style="text-align: right;">
            <span style="font-size: 0.78rem; text-transform: uppercase; color: #475569; font-weight: 600;">1-Hour 90% Removal (t<sub>90</sub> &le; 60 min)</span><br>
            <span style="font-size: 0.94rem; font-weight: 700; color: {'#0E7C7B' if tr['one_hour_90pct'] else '#9B2226'};">{tr['one_hour_label']}</span>
          </div>
        </div>
      </div>

      <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 12px; margin-bottom: 12px;">
        <div style="background: #F0FDFA; border-left: 4px solid #0E7C7B; padding: 10px 12px; border-radius: 6px;">
          <div style="font-size: 0.76rem; color: #475569; text-transform: uppercase;">Predicted k<sub>app</sub></div>
          <div style="font-size: 1.32rem; font-weight: 700; color: #1B365D;">{k_app:.4f} min<sup>&minus;1</sup></div>
          <div style="font-size: 0.80rem; color: #334155;">90% Interval: [{k_lo:.4f}, {k_hi:.4f}]</div>
        </div>
        <div style="background: #F8FAFC; border-left: 4px solid #1B365D; padding: 10px 12px; border-radius: 6px;">
          <div style="font-size: 0.76rem; color: #475569; text-transform: uppercase;">Removal Times</div>
          <div style="font-size: 1.28rem; font-weight: 700; color: #1B365D;">t<sub>90</sub> = {t90:.1f} min</div>
          <div style="font-size: 0.80rem; color: #334155;">Half-life t<sub>1/2</sub> = {res['t_half_min']:.1f} min</div>
        </div>
        <div style="background: #F8FAFC; border-left: 4px solid #9B2226; padding: 10px 12px; border-radius: 6px;">
          <div style="font-size: 0.76rem; color: #475569; text-transform: uppercase;">Fluence &amp; Quantum Yield</div>
          <div style="font-size: 1.18rem; font-weight: 700; color: #9B2226;">k<sub>F</sub> = {res['k_F_cm2_mJ']:.2e}</div>
          <div style="font-size: 0.80rem; color: #334155;">cm&sup2;/mJ &nbsp;|&nbsp; &Phi; = {res['Phi_mol_E']:.2e} mol/E</div>
        </div>
      </div>

      <div style="background: {ad_bg}; border: 1px solid {ad_border}; border-radius: 8px; padding: 10px 12px; margin-bottom: 10px; font-size: 0.86rem;">
        <b style="color: {ad_border};">{ad_badge}</b><br>
        Maximum Morgan Tanimoto Similarity = <b>{ad['max_tanimoto']:.3f}</b> (threshold &ge; 0.35) &nbsp;|&nbsp;
        Nearest training molecule: <b>{ad['nearest_name']}</b>
      </div>

      <div style="font-size: 0.84rem; color: #334155; line-height: 1.58;">
        <b>Canonical SMILES:</b> <code>{res['canonical_smiles']}</code> (Molecular Weight = {res['MW']:.2f} g mol<sup>&minus;1</sup>)<br>
        <b>Quantum Descriptors ({res['q_info']['source']}):</b>
        E<sub>HOMO</sub> = {res['q_info']['E_HOMO_eV']:.2f} eV &nbsp;|&nbsp;
        Orbital Gap = {res['q_info']['HOMO_LUMO_gap_eV']:.2f} eV &nbsp;|&nbsp;
        Dipole = {disp_dip:.2f} D &nbsp;|&nbsp;
        max f<sup>&minus;</sup> = {res['q_info']['max_fukui_elec']:.3f}<br>
        <b>Live Automatic-Differentiation Physics Check:</b> {auto_str}
      </div>
    </div>
    """


def get_intrinsic_params_df() -> pd.DataFrame:
    gm = PREDICTOR.global_physics_params["mean"]
    gs = PREDICTOR.global_physics_params["std"]
    im = PREDICTOR.intrinsic_physics_params["mean"]
    isd = PREDICTOR.intrinsic_physics_params["std"]
    labels = [
        ("log10_KC0", "Langmuir–Hinshelwood saturation scale log10(K_C0 / mol L⁻¹)"),
        ("n_C", "Langmuir–Freundlich surface heterogeneity exponent n_C"),
        ("beta_I", "Radiometric irradiance scaling exponent beta_I"),
        ("log10_a_opt", "Beer–Lambert UV-A light extinction log10(a_opt / L g⁻¹ cm⁻¹)"),
        ("log10_b_sh", "High-loading slurry turbidity shielding log10(b_sh / L g⁻¹ cm⁻¹)"),
        ("log10_KO2", "Dissolved oxygen half-saturation log10(K_O2 / mg L⁻¹)"),
        ("log10_do0", "Residual anoxic oxidation scale log10(C_O2,0 / mg L⁻¹)"),
        ("log10_eps_rut", "Pure rutile to pure anatase activity ratio log10(eps_rut)"),
        ("eta_an", "Mixed-phase crystal transition exponent eta_an"),
        ("gamma_eta", "Irradiated volume efficiency exponent gamma_eta"),
        ("c_div", "Beam-divergence coefficient c_div (planar 0, cylindrical 1, point 2)"),
        ("c_conf", "Internal back-scattering lamp confinement c_conf"),
        ("b0", "Reference intercept b0 (I = 3.5 mW cm⁻², dissolved oxygen = 9 mg L⁻¹)"),
    ]
    return pd.DataFrame([
        {
            "Parameter": k,
            "Physical Description": desc,
            "Global Screening Mode (Mean ± SD)": f"{gm[k]:+.4f} ± {gs[k]:.4f}",
            "Intrinsic Kinetic Mode (Mean ± SD)": f"{im[k]:+.4f} ± {isd[k]:.4f}",
        }
        for k, desc in labels
    ])


# ------------------------------------------------------------------------------
# Top Banner
# ------------------------------------------------------------------------------
st.markdown(
    """
    <div style="background: linear-gradient(135deg, #1B365D 0%, #0E7C7B 100%); padding: 20px 26px; border-radius: 12px; color: white; margin-bottom: 16px;">
      <div style="font-size: 0.82rem; letter-spacing: 0.06em; text-transform: uppercase; opacity: 0.90; font-weight: 600;">
        Computational Research Team · Department of Chemical Engineering and Analytical Chemistry · Universitat de Barcelona
      </div>
      <h1 style="margin: 5px 0 6px 0; font-size: 1.55rem; color: white; font-weight: 700;">
        UV-A / TiO₂ Photocatalytic Water Treatment Predictor — PIML-GIN Version 2.2
      </h1>
      <p style="margin: 0; font-size: 0.94rem; opacity: 0.95; line-height: 1.48;">
        Physics-Informed Machine Learning Graph Isomorphism Network with implicit-water GFN2-xTB quantum descriptors and six differentiable photophysical and radiative-geometry laws, trained on 462 verified ultrapure-water experiments (56 micropollutants, 24 studies, &lambda; = 365–366 nm).
      </p>
      <div style="display: flex; flex-wrap: wrap; gap: 10px; margin-top: 12px; font-size: 0.82rem;">
        <span style="background: rgba(255,255,255,0.16); padding: 4px 10px; border-radius: 6px;"><b>1-Hour Treatability Area Under Curve:</b> 0.800 (Scaffold) / 0.772 (Study)</span>
        <span style="background: rgba(255,255,255,0.16); padding: 4px 10px; border-radius: 6px;"><b>3-Tier Severe Errors:</b> 0.22% (1/462)</span>
        <span style="background: rgba(255,255,255,0.16); padding: 4px 10px; border-radius: 6px;"><b>Single-Point Calibrated Within-Reactor R²:</b> 0.535–0.537 (74–75% &le; 2&times;)</span>
        <span style="background: rgba(255,255,255,0.16); padding: 4px 10px; border-radius: 6px;"><b>Physical Derivative Compliance:</b> 100.0%</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs([
    "Single-Molecule Screening & Kinetics",
    "Batch CSV Screening",
    "Intrinsic Kinetic Parameters & Model Card",
])

# ==============================================================================
# TAB 1: SINGLE-MOLECULE SCREENING & KINETICS
# ==============================================================================
with tab1:
    col_left, col_right = st.columns([5, 7], gap="large")

    with col_left:
        st.subheader("1. Contaminant & Operational Mode")
        st.selectbox(
            "Select Training Compound Preset (or choose Custom SMILES)",
            options=PRESET_NAMES,
            key="preset_compound",
            on_change=_on_compound_change,
        )
        smiles_val = st.text_input(
            "Molecular SMILES (any organic micropollutant)",
            key="smiles_in",
        )
        mode_label = st.radio(
            "Operational Mode",
            options=[
                "Global Screening Mode — Zero-Experiment Treatability Screening",
                "Intrinsic Kinetic Mode — Single-Point Calibrated Regression",
            ],
            index=0,
        )

        with st.expander("Substrate & Water Chemistry", expanded=True):
            r1c1, r1c2 = st.columns(2)
            with r1c1:
                c0_mg = st.number_input("Initial Concentration C₀ (mg L⁻¹)", min_value=0.0001, step=1.0, format="%.4f", key="c0_in")
            with r1c2:
                ph_val = st.slider("Solution pH", 2.0, 11.0, step=0.1, key="ph_in")
            r2c1, r2c2 = st.columns(2)
            with r2c1:
                is_ionizable = st.checkbox("Ionizable across pH 2–11", key="ion_chk")
            with r2c2:
                pka_val = st.number_input("Dominant pKₐ", step=0.1, format="%.2f", disabled=not is_ionizable, key="pka_in")
            r3c1, r3c2 = st.columns(2)
            with r3c1:
                temp_c = st.slider("Temperature (°C)", 15.0, 50.0, step=0.5, key="temp_in")
            with r3c2:
                do_mg = st.slider("Dissolved Oxygen (mg L⁻¹; 9 = air)", 0.0, 45.0, step=0.5, key="do_in")

        with st.expander("TiO₂ Catalyst Formulation", expanded=True):
            st.selectbox(
                "Commercial TiO₂ Preset",
                options=list(CATALYST_PRESETS.keys()),
                key="cat_preset",
                on_change=_on_catalyst_change,
            )
            c1, c2 = st.columns(2)
            with c1:
                tio2_g_l = st.number_input("Catalyst Loading (g L⁻¹)", min_value=1e-5, step=0.1, format="%.4f", key="tio2_in")
            with c2:
                anatase_frac = st.slider("Anatase Crystal Fraction", 0.0, 1.0, step=0.01, key="af_in")
            c3, c4, c5 = st.columns(3)
            with c3:
                bet_m2_g = st.number_input("Surface Area (m² g⁻¹)", min_value=1.0, step=5.0, format="%.1f", key="bet_in")
            with c4:
                cryst_nm = st.number_input("Crystallite Size (nm; 0=auto)", min_value=0.0, step=1.0, format="%.1f", key="cry_in")
            with c5:
                ph_pzc = st.number_input("Point of Zero Charge", min_value=1.0, max_value=12.0, step=0.05, format="%.2f", key="pzc_in")

        with st.expander("Photoreactor & Radiative Geometry", expanded=True):
            lamp_preset = st.selectbox(
                "UV-A Lamp Spectral Class (wavelength 365–366 nm)",
                options=list(LAMP_PRESETS.keys()),
                index=1,
            )
            src_geom_label = st.selectbox(
                "Lamp Emission Geometry",
                options=list(SOURCE_GEOM_MAP.keys()),
                index=1,
            )
            g1, g2 = st.columns(2)
            with g1:
                is_internal_bool = st.checkbox("Internally Immersed Lamp (Annular Confinement)", value=False)
            with g2:
                eta_geom = st.slider("Irradiated Volume Efficiency η_geom", 0.10, 2.00, value=1.00, step=0.05)
            g3, g4 = st.columns(2)
            with g3:
                I_mw = st.number_input("Incident Irradiance I (mW cm⁻²)", min_value=0.01, value=3.5, step=0.5, format="%.2f")
            with g4:
                L_cm = st.number_input("Optical Path Length L (cm)", min_value=0.1, value=1.5, step=0.1, format="%.2f")

        with st.expander("Optional Single-Point Reactor Calibration (Intrinsic Mode)", expanded=False):
            st.caption(
                "If you have measured one reference degradation rate k_app in your photoreactor under the condition above, "
                "select Intrinsic Kinetic Mode and enable calibration to remove the constant radiometric offset and plot calibrated parametric curves."
            )
            cal1, cal2 = st.columns(2)
            with cal1:
                use_1pt_cal = st.checkbox("Apply single-point calibration", value=False)
            with cal2:
                cal_k_exp = st.number_input("Measured Reference k_app (min⁻¹)", min_value=1e-5, value=0.04, step=0.005, format="%.5f")

        run_clicked = st.button("Run Screening & Generate Diagnostics", type="primary", use_container_width=True)

    with col_right:
        st.subheader("2. Treatability Verdict, Conformal 90% Interval & Diagnostics")
        mode = "global" if "Global" in mode_label else "intrinsic"
        lamp_class, f_abs388 = LAMP_PRESETS[lamp_preset]
        div_exp = SOURCE_GEOM_MAP[src_geom_label]
        d_cr = float(cryst_nm) if float(cryst_nm) > 0 else estimate_d_bet_nm(bet_m2_g, anatase_frac)

        params = {
            "C0_mg_L": float(c0_mg),
            "TiO2_g_L": float(tio2_g_l),
            "L_cm": float(L_cm),
            "I_mW_cm2": float(I_mw),
            "pH": float(ph_val),
            "pH_PZC": float(ph_pzc),
            "pKa_dominant": float(pka_val) if is_ionizable else None,
            "T_C": float(temp_c),
            "DO_mg_L": float(do_mg),
            "anatase_frac": float(anatase_frac),
            "BET_m2_g": float(bet_m2_g),
            "crystallite_nm": d_cr,
            "lamp_class": lamp_class,
            "f_abs388": f_abs388,
            "eta_geom": float(eta_geom),
            "div_exp": float(div_exp),
            "is_internal": 1.0 if is_internal_bool else 0.0,
        }

        # Run automatically on initial load and whenever button is clicked (or inputs change cleanly)
        try:
            with st.spinner("Computing five-seed ensemble prediction, conformal bounds & autograd diagnostics..."):
                cal_offset = 0.0
                cal_requested_in_global = bool(mode == "global" and use_1pt_cal)
                if mode == "intrinsic" and use_1pt_cal and cal_k_exp > 0:
                    raw_res = PREDICTOR.predict_single(smiles_val, params, mode="intrinsic", cal_offset_log10=0.0, compute_explain=False)
                    cal_offset = float(np.log10(float(cal_k_exp)) - raw_res["log10_k_app_raw"])

                res = PREDICTOR.predict_single(smiles_val, params, mode=mode, cal_offset_log10=cal_offset, compute_explain=True)
                st.markdown(_format_kpi_card(res, cal_offset, cal_requested_in_global), unsafe_allow_html=True)

                fig_atom = PREDICTOR.render_atom_heatmap(res["mol"], res["atom_scores"])
                st.pyplot(fig_atom, use_container_width=True)
                plt.close(fig_atom)

                fig_phys = PREDICTOR.render_physics_curves(smiles_val, params, mode=mode, cal_offset_log10=cal_offset)
                st.pyplot(fig_phys, use_container_width=True)
                plt.close(fig_phys)
        except Exception as exc:
            st.error(f"Prediction error: {exc}")

# ==============================================================================
# TAB 2: BATCH CSV SCREENING
# ==============================================================================
with tab2:
    st.subheader("Upload a CSV Table for Batch Micropollutant Treatability Screening")
    st.markdown(
        "Required column: `SMILES`. Optional columns (sensible defaults applied if omitted): "
        "`compound_name`, `C0_mg_L`, `TiO2_g_L`, `optical_path_cm`, `irradiance_mW_cm2`, `pH`, `pH_PZC`, `pKa_dominant`, "
        "`T_C`, `DO_mg_L`, `anatase_frac`, `BET_m2_g`, `crystallite_nm`, `lamp_class`, `eta_geom`, `div_exp`, `is_internal`."
    )

    bc1, bc2 = st.columns([2, 3])
    with bc1:
        tmpl_path = WEBAPP_DIR / "batch_template.csv"
        if tmpl_path.exists():
            st.download_button(
                label="Download Example CSV Template",
                data=tmpl_path.read_bytes(),
                file_name="batch_template.csv",
                mime="text/csv",
                use_container_width=True,
            )
        batch_mode_label = st.radio(
            "Batch Operational Mode",
            options=[
                "Global Screening Mode — Zero-Experiment Treatability Screening",
                "Intrinsic Kinetic Mode — Uncalibrated Intrinsic Slopes",
            ],
            index=0,
        )
    with bc2:
        uploaded_csv = st.file_uploader("Upload Your CSV File", type=["csv"])

    if uploaded_csv is not None:
        df_in = pd.read_csv(uploaded_csv)
        if "SMILES" not in df_in.columns:
            st.error("Input CSV must contain a 'SMILES' column.")
        else:
            if st.button("Run Batch Screening", type="primary"):
                batch_mode = "global" if "Global" in batch_mode_label else "intrinsic"
                with st.spinner(f"Screening {len(df_in)} compounds..."):
                    df_out = PREDICTOR.predict_batch_df(df_in, mode=batch_mode)
                st.dataframe(df_out, use_container_width=True, hide_index=True)
                st.download_button(
                    label="Download Batch Screening Predictions (CSV)",
                    data=df_out.to_csv(index=False).encode("utf-8"),
                    file_name="piml_gin_v2_2_batch_screening.csv",
                    mime="text/csv",
                )

# ==============================================================================
# TAB 3: INTRINSIC KINETIC PARAMETERS & MODEL CARD
# ==============================================================================
with tab3:
    st.subheader("Frozen Production Physical Parameters (Five-Seed Ensemble Trained on 462 Verified Records)")
    st.markdown(
        "All 13 learnable photocatalytic and optical-geometry parameters converge autonomously to textbook physical ranges "
        "with a maximum shift of 0.039 units between study cross-validation and full-dataset production freezing."
    )
    st.dataframe(get_intrinsic_params_df(), use_container_width=True, hide_index=True)

    st.subheader("Validated Scope, Limitations & Reference")
    st.markdown(
        """
- **Validated Operating Scope:** Ultrapure aqueous phase, UV-A irradiation (wavelength 365–366 nm), suspended commercial undoped TiO₂ slurries (Evonik/Degussa P25, pure anatase, and pure rutile), initial concentration 10⁻⁹ to 1.5 × 10⁻³ mol L⁻¹, catalyst loading 10⁻⁵ to 7.5 g L⁻¹, solution pH 2 to 11, and zero added chemical oxidants (H₂O₂ or persulfate).
- **Screening versus Continuous Regression:** Uncalibrated cross-study predictions face an irreducible inter-laboratory radiometric floor (~0.35–0.40 log₁₀ units) and are validated for preliminary treatability screening (1-hour removal area under the receiver operating characteristic curve 0.800 on unseen scaffolds and 0.772 on unseen studies, 0.22% severe three-tier errors). Continuous kinetic regression is recommended in **Intrinsic Kinetic Mode** after a single reference measurement per photoreactor (within-reactor R² = 0.535–0.537, 73.6%–75.3% within a factor of two).
- **Structural Applicability Domain:** Predictions with maximum Morgan Tanimoto similarity ≥ 0.35 achieve geometric mean fold error = 2.03× (60.9% within a factor of two; 1-hour screening area under the curve = 0.804) on unseen studies; compounds below 0.35 are flagged automatically.
- **Quantum Descriptors:** All 56 training compounds use exact cached implicit-water `GFN2-xTB` descriptors. For unseen custom SMILES, the cloud web app applies a calibrated RDKit electronic proxy aligned to the implicit-water `GFN2-xTB` scale, while the local Docker container (`webapp/Dockerfile`) executes live `GFN2-xTB` calculations natively.
- **Manuscript Reference:** Plesu Popescu, A. E.; Bonet Ruiz, J.; Sans, C.; Cabello, R.; Troyano, C.; Villoria Vázquez de Parga, N.; Comes Raig, V. *Physics-Informed Graph Neural Networks with Radiative Geometry for UV-A/TiO₂ Photocatalytic Water Treatment: Anti-Leakage Benchmarking, Treatability Screening, and Intrinsic Kinetics* (Universitat de Barcelona).
        """
    )
