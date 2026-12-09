"""
UV-A/TiO2 Photocatalytic Water Treatment Predictor — Interactive Web Application
Powered by PIML-GIN Version 2.2 (Aqueous GFN2-xTB + PyTorch Geometric + Six Photophysical Laws)

Computational Research Team | Department of Chemical Engineering and Analytical Chemistry,
Universitat de Barcelona
"""
import os
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import gradio as gr

from model_core import (
    PIMLGINPredictor,
    LAMP_PRESETS,
    SOURCE_GEOM_MAP,
    CATALYST_PRESETS,
    estimate_d_bet_nm,
)

BUNDLE_PATH = os.environ.get("PIML_BUNDLE_PATH", "piml_gin_v2_2_deploy_bundle.pt")
PREDICTOR = PIMLGINPredictor(BUNDLE_PATH) if Path(BUNDLE_PATH).exists() else None

if PREDICTOR is not None:
    CATALOG_BY_NAME = {c["name"]: c for c in PREDICTOR.catalog}
    PRESET_NAMES = ["Custom SMILES"] + sorted(CATALOG_BY_NAME.keys())
else:
    CATALOG_BY_NAME = {
        "4-Nitrophenol": {"name": "4-Nitrophenol", "smiles": "O=[N+]([O-])c1ccc(O)cc1", "pKa_dominant": 7.15, "median_C0_mg_L": 10.0, "median_pH": 6.0},
        "Sulfamethoxazole": {"name": "Sulfamethoxazole", "smiles": "Cc1cc(NS(=O)(=O)c2ccc(N)cc2)no1", "pKa_dominant": 5.60, "median_C0_mg_L": 10.0, "median_pH": 6.0},
        "Carbamazepine": {"name": "Carbamazepine", "smiles": "NC(=O)N1c2ccccc2C=Cc2ccccc21", "pKa_dominant": 13.90, "median_C0_mg_L": 10.0, "median_pH": 6.5},
    }
    PRESET_NAMES = ["Custom SMILES"] + sorted(CATALOG_BY_NAME.keys())

HEADER_HTML = """
<div style="background: linear-gradient(135deg, #1B365D 0%, #0E7C7B 100%); padding: 20px 26px; border-radius: 12px; color: white; margin-bottom: 14px;">
  <div style="font-size: 0.84rem; letter-spacing: 0.06em; text-transform: uppercase; opacity: 0.90; font-weight: 600;">
    Computational Research Team · Department of Chemical Engineering and Analytical Chemistry · Universitat de Barcelona
  </div>
  <h1 style="margin: 5px 0 6px 0; font-size: 1.52rem; color: white; font-weight: 700;">
    UV-A / TiO₂ Photocatalytic Water Treatment Predictor — PIML-GIN Version 2.2
  </h1>
  <p style="margin: 0; font-size: 0.93rem; opacity: 0.95; line-height: 1.48;">
    Physics-Informed Machine Learning Graph Isomorphism Network with implicit-water GFN2-xTB quantum descriptors and six differentiable photophysical and radiative-geometry laws, trained on 462 verified ultrapure-water experiments (56 micropollutants, 24 studies, &lambda; = 365–366 nm).
  </p>
  <div style="display: flex; flex-wrap: wrap; gap: 10px; margin-top: 12px; font-size: 0.82rem;">
    <span style="background: rgba(255,255,255,0.16); padding: 4px 10px; border-radius: 6px;"><b>1-Hour Treatability Area Under Curve:</b> 0.800 (Scaffold) / 0.772 (Study)</span>
    <span style="background: rgba(255,255,255,0.16); padding: 4px 10px; border-radius: 6px;"><b>3-Tier Severe Errors:</b> 0.22% (1/462)</span>
    <span style="background: rgba(255,255,255,0.16); padding: 4px 10px; border-radius: 6px;"><b>Single-Point Calibrated Within-Reactor R²:</b> 0.535–0.537 (74–75% &le; 2&times;)</span>
    <span style="background: rgba(255,255,255,0.16); padding: 4px 10px; border-radius: 6px;"><b>Physical Derivative Compliance:</b> 100.0%</span>
  </div>
</div>
"""


def on_preset_compound_change(preset_name: str):
    if preset_name == "Custom SMILES" or preset_name not in CATALOG_BY_NAME:
        return gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
    c = CATALOG_BY_NAME[preset_name]
    has_pka = c["pKa_dominant"] is not None
    pka_val = float(c["pKa_dominant"]) if has_pka else 7.0
    return (
        c["smiles"],
        float(c["median_C0_mg_L"]),
        float(c["median_pH"]),
        bool(has_pka),
        pka_val,
    )


def on_catalyst_preset_change(cat_name: str):
    if cat_name not in CATALYST_PRESETS:
        return gr.update(), gr.update(), gr.update(), gr.update()
    af, bet, d_cr, pzc = CATALYST_PRESETS[cat_name]
    return af, bet, d_cr, pzc


def _format_kpi_card(res: dict, cal_offset: float, cal_requested_in_global: bool) -> str:
    ad = res["ad"]
    tr = res["treatability"]
    ad_bg = "#ECFDF5" if ad["in_ad"] else "#FFFBEB"
    ad_border = "#0E7C7B" if ad["in_ad"] else "#B45309"
    ad_badge = "INSIDE APPLICABILITY DOMAIN (Higher Confidence)" if ad["in_ad"] else "OUTSIDE STRUCTURAL DOMAIN (Extrapolation Warning)"

    k_app = res["k_app_min_1"]
    k_lo, k_hi = res["k_app_ci90"]
    t90 = res["t90_min"]

    if res["mode"] == "global":
        mode_banner = (
            "<div style='background:#F1F5F9;border-left:4px solid #1B365D;padding:9px 12px;border-radius:6px;margin-bottom:10px;font-size:0.84rem;color:#1E293B;'>"
            "<b>Operational Guidance (Global Screening Mode):</b> Uncalibrated cross-study outputs are validated for preliminary <b>treatability screening</b> (tier ranking and 1-hour removal triage). "
            "For continuous parametric regression in a specific photoreactor, switch to <b>Intrinsic Kinetic Mode</b> and apply a single-point reactor calibration."
            + ("<br><span style='color:#B45309;font-weight:600;'>Note: Single-point calibration checkbox was ignored in Global Screening Mode — switch to Intrinsic Kinetic Mode to apply it.</span>" if cal_requested_in_global else "")
            + "</div>"
        )
    else:
        if abs(cal_offset) > 1e-9:
            mode_banner = (
                f"<div style='background:#ECFDF5;border-left:4px solid #0E7C7B;padding:9px 12px;border-radius:6px;margin-bottom:10px;font-size:0.84rem;color:#1E293B;'>"
                f"<b>Single-Point Calibrated Intrinsic Kinetic Mode:</b> Reactor radiometric offset applied (&Delta;log<sub>10</sub> k = <b>{cal_offset:+.3f}</b>). "
                f"Parametric curves below reflect calibrated continuous kinetic predictions (benchmark accuracy: 73.6%–75.3% within a factor of 2).</div>"
            )
        else:
            mode_banner = (
                "<div style='background:#FFFBEB;border-left:4px solid #B45309;padding:9px 12px;border-radius:6px;margin-bottom:10px;font-size:0.84rem;color:#1E293B;'>"
                "<b>Uncalibrated Intrinsic Kinetic Mode:</b> Physical irradiance scaling (&beta;<sub>I</sub> = 0.738) is active. "
                "For absolute rate values in your specific photoreactor, enable <b>Single-Point Reactor Calibration</b> below with one measured reference rate.</div>"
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
    <div style="border: 1px solid #CBD5E1; border-radius: 10px; padding: 16px; background: #FFFFFF;">
      {mode_banner}

      <div style="background: {tr['tier_bg']}; border: 1.5px solid {tr['tier_color']}; border-radius: 8px; padding: 11px 14px; margin-bottom: 12px;">
        <div style="display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px;">
          <div>
            <span style="font-size: 0.78rem; text-transform: uppercase; color: #475569; font-weight: 600;">Treatability Screening Tier</span><br>
            <span style="font-size: 1.25rem; font-weight: 700; color: {tr['tier_color']};">{tr['tier']}</span>
            <span style="font-size: 0.84rem; color: #334155;"> &nbsp;({tr['tier_range']})</span>
          </div>
          <div style="text-align: right;">
            <span style="font-size: 0.78rem; text-transform: uppercase; color: #475569; font-weight: 600;">1-Hour 90% Removal (t<sub>90</sub> &le; 60 min)</span><br>
            <span style="font-size: 0.92rem; font-weight: 700; color: {'#0E7C7B' if tr['one_hour_90pct'] else '#9B2226'};">{tr['one_hour_label']}</span>
          </div>
        </div>
      </div>

      <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr)); gap: 12px; margin-bottom: 12px;">
        <div style="background: #F0FDFA; border-left: 4px solid #0E7C7B; padding: 10px 12px; border-radius: 6px;">
          <div style="font-size: 0.76rem; color: #475569; text-transform: uppercase;">Predicted k<sub>app</sub></div>
          <div style="font-size: 1.32rem; font-weight: 700; color: #1B365D;">{k_app:.4f} min<sup>&minus;1</sup></div>
          <div style="font-size: 0.79rem; color: #334155;">90% Interval: [{k_lo:.4f}, {k_hi:.4f}]</div>
        </div>
        <div style="background: #F8FAFC; border-left: 4px solid #1B365D; padding: 10px 12px; border-radius: 6px;">
          <div style="font-size: 0.76rem; color: #475569; text-transform: uppercase;">Removal Times</div>
          <div style="font-size: 1.28rem; font-weight: 700; color: #1B365D;">t<sub>90</sub> = {t90:.1f} min</div>
          <div style="font-size: 0.79rem; color: #334155;">Half-life t<sub>1/2</sub> = {res['t_half_min']:.1f} min</div>
        </div>
        <div style="background: #F8FAFC; border-left: 4px solid #9B2226; padding: 10px 12px; border-radius: 6px;">
          <div style="font-size: 0.76rem; color: #475569; text-transform: uppercase;">Fluence &amp; Quantum Yield</div>
          <div style="font-size: 1.18rem; font-weight: 700; color: #9B2226;">k<sub>F</sub> = {res['k_F_cm2_mJ']:.2e}</div>
          <div style="font-size: 0.79rem; color: #334155;">cm&sup2;/mJ &nbsp;|&nbsp; &Phi; = {res['Phi_mol_E']:.2e} mol/E</div>
        </div>
      </div>

      <div style="background: {ad_bg}; border: 1px solid {ad_border}; border-radius: 8px; padding: 10px 12px; margin-bottom: 10px; font-size: 0.86rem;">
        <b style="color: {ad_border};">{ad_badge}</b><br>
        Maximum Morgan Tanimoto Similarity = <b>{ad['max_tanimoto']:.3f}</b> (threshold &ge; 0.35) &nbsp;|&nbsp;
        Nearest training molecule: <b>{ad['nearest_name']}</b>
      </div>

      <div style="font-size: 0.83rem; color: #334155; line-height: 1.55;">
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


def run_single_prediction(
    smiles, mode_label,
    c0_mg, ph, is_ionizable, pka_val, temp_c, do_mg,
    tio2_g_l, anatase_frac, bet_m2_g, cryst_nm, ph_pzc,
    lamp_preset, src_geom_label, is_internal_bool, I_mw, L_cm, eta_geom,
    use_1pt_cal, cal_k_exp,
):
    if PREDICTOR is None:
        msg = (
            "<div style='background:#FEF2F2;border:1px solid #9B2226;padding:14px;border-radius:8px;color:#9B2226;'>"
            "<b>Model bundle not found:</b> Ensure <code>piml_gin_v2_2_deploy_bundle.pt</code> is uploaded to the root directory of this Space.</div>"
        )
        return msg, None, None

    mode = "global" if "Global" in mode_label else "intrinsic"
    lamp_class, f_abs388 = LAMP_PRESETS[lamp_preset]
    div_exp = SOURCE_GEOM_MAP[src_geom_label]
    d_cr = float(cryst_nm) if (cryst_nm is not None and float(cryst_nm) > 0) else estimate_d_bet_nm(bet_m2_g, anatase_frac)

    params = {
        "C0_mg_L": float(c0_mg),
        "TiO2_g_L": float(tio2_g_l),
        "L_cm": float(L_cm),
        "I_mW_cm2": float(I_mw),
        "pH": float(ph),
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

    try:
        cal_offset = 0.0
        cal_requested_in_global = bool(mode == "global" and use_1pt_cal)
        if mode == "intrinsic" and use_1pt_cal and cal_k_exp is not None and float(cal_k_exp) > 0:
            raw_res = PREDICTOR.predict_single(smiles, params, mode="intrinsic", cal_offset_log10=0.0, compute_explain=False)
            cal_offset = float(np.log10(float(cal_k_exp)) - raw_res["log10_k_app_raw"])

        res = PREDICTOR.predict_single(smiles, params, mode=mode, cal_offset_log10=cal_offset, compute_explain=True)
        html_out = _format_kpi_card(res, cal_offset, cal_requested_in_global)
        fig_atom = PREDICTOR.render_atom_heatmap(res["mol"], res["atom_scores"])
        fig_phys = PREDICTOR.render_physics_curves(smiles, params, mode=mode, cal_offset_log10=cal_offset)
        return html_out, fig_atom, fig_phys
    except Exception as exc:
        err_html = f"<div style='background:#FEF2F2;border:1px solid #9B2226;padding:12px;border-radius:8px;color:#9B2226;'><b>Error:</b> {exc}</div>"
        return err_html, None, None


def run_batch_csv(csv_file, mode_label):
    if PREDICTOR is None:
        return pd.DataFrame({"Error": ["Model bundle piml_gin_v2_2_deploy_bundle.pt not found."]}), None
    if csv_file is None:
        return pd.DataFrame({"Info": ["Please upload a CSV file."]}), None
    df_in = pd.read_csv(csv_file.name if hasattr(csv_file, "name") else csv_file)
    if "SMILES" not in df_in.columns:
        return pd.DataFrame({"Error": ["Input CSV must contain a 'SMILES' column."]}), None
    mode = "global" if "Global" in mode_label else "intrinsic"
    df_out = PREDICTOR.predict_batch_df(df_in, mode=mode)
    tmp_path = os.path.join(tempfile.gettempdir(), "piml_gin_v2_2_batch_screening.csv")
    df_out.to_csv(tmp_path, index=False)
    return df_out, tmp_path


def get_intrinsic_params_df() -> pd.DataFrame:
    if PREDICTOR is None:
        return pd.DataFrame({"Status": ["Upload piml_gin_v2_2_deploy_bundle.pt to inspect frozen production parameters."]})
    gm = PREDICTOR.global_physics_params["mean"]
    gs = PREDICTOR.global_physics_params["std"]
    im = PREDICTOR.intrinsic_physics_params["mean"]
    isd = PREDICTOR.intrinsic_physics_params["std"]
    rows = []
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
    for k, desc in labels:
        rows.append({
            "Parameter": k,
            "Physical Description": desc,
            "Global Screening Mode (Mean ± SD)": f"{gm[k]:+.4f} ± {gs[k]:.4f}",
            "Intrinsic Kinetic Mode (Mean ± SD)": f"{im[k]:+.4f} ± {isd[k]:.4f}",
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------
# Build Gradio Interface
# ------------------------------------------------------------------------------
with gr.Blocks(title="UV-A/TiO2 Photocatalysis Predictor (PIML-GIN v2.2)", theme=gr.themes.Soft(primary_hue="teal", secondary_hue="slate")) as demo:
    gr.HTML(HEADER_HTML)

    with gr.Tabs():
        # ==================== TAB 1: SINGLE PREDICTOR ====================
        with gr.Tab("Single-Molecule Screening & Kinetics"):
            with gr.Row():
                with gr.Column(scale=5):
                    gr.Markdown("### 1. Contaminant & Operational Mode")
                    preset_dd = gr.Dropdown(
                        choices=PRESET_NAMES,
                        value="4-Nitrophenol" if "4-Nitrophenol" in PRESET_NAMES else "Custom SMILES",
                        label="Select Training Compound Preset (or enter Custom SMILES)",
                    )
                    smiles_in = gr.Textbox(value="O=[N+]([O-])c1ccc(O)cc1", label="Molecular SMILES (any organic micropollutant)")
                    mode_radio = gr.Radio(
                        choices=[
                            "Global Screening Mode — Zero-Experiment Treatability Screening",
                            "Intrinsic Kinetic Mode — Single-Point Calibrated Regression",
                        ],
                        value="Global Screening Mode — Zero-Experiment Treatability Screening",
                        label="Operational Mode",
                    )

                    with gr.Accordion("Substrate & Water Chemistry", open=True):
                        with gr.Row():
                            c0_in = gr.Number(value=10.0, label="Initial Concentration C₀ (mg L⁻¹)", minimum=0.0001)
                            ph_in = gr.Slider(2.0, 11.0, value=6.0, step=0.1, label="Solution pH")
                        with gr.Row():
                            ion_chk = gr.Checkbox(value=True, label="Ionizable across pH 2–11")
                            pka_in = gr.Number(value=7.15, label="Dominant pKₐ")
                        with gr.Row():
                            temp_in = gr.Slider(15.0, 50.0, value=25.0, step=0.5, label="Temperature (°C)")
                            do_in = gr.Slider(0.0, 45.0, value=9.0, step=0.5, label="Dissolved Oxygen (mg L⁻¹; 9 = air)")

                    with gr.Accordion("TiO₂ Catalyst Formulation", open=True):
                        cat_dd = gr.Dropdown(
                            choices=list(CATALYST_PRESETS.keys()),
                            value=list(CATALYST_PRESETS.keys())[0],
                            label="Commercial TiO₂ Preset",
                        )
                        with gr.Row():
                            tio2_in = gr.Number(value=1.0, label="Catalyst Loading (g L⁻¹)", minimum=1e-5)
                            af_in = gr.Slider(0.0, 1.0, value=0.80, step=0.01, label="Anatase Crystal Fraction")
                        with gr.Row():
                            bet_in = gr.Number(value=50.0, label="Specific Surface Area (m² g⁻¹)", minimum=1.0)
                            cry_in = gr.Number(value=21.0, label="Crystallite Diameter (nm; 0 = auto)")
                            pzc_in = gr.Number(value=6.25, label="Catalyst Point of Zero Charge")

                    with gr.Accordion("Photoreactor & Radiative Geometry", open=True):
                        lamp_dd = gr.Dropdown(
                            choices=list(LAMP_PRESETS.keys()),
                            value="Low-Pressure Fluorescent UV-A Tube",
                            label="UV-A Lamp Spectral Class (wavelength 365–366 nm)",
                        )
                        geom_dd = gr.Dropdown(
                            choices=list(SOURCE_GEOM_MAP.keys()),
                            value="Cylindrical Linear Tube — 1/r decay (divergence = 1)",
                            label="Lamp Emission Geometry",
                        )
                        with gr.Row():
                            int_chk = gr.Checkbox(value=False, label="Internally Immersed Lamp (Annular Confinement)")
                            eta_in = gr.Slider(0.10, 2.00, value=1.00, step=0.05, label="Irradiated Volume Efficiency η_geom")
                        with gr.Row():
                            I_in = gr.Number(value=3.5, label="Incident Irradiance I (mW cm⁻²)", minimum=0.01)
                            L_in = gr.Number(value=1.5, label="Optical Path Length L (cm)", minimum=0.1)

                    with gr.Accordion("Optional Single-Point Reactor Calibration (Intrinsic Mode)", open=False):
                        gr.Markdown("If you have measured one reference degradation rate *k*ₐₚₚ in your photoreactor under the condition above, select **Intrinsic Kinetic Mode** and enable calibration to remove the constant radiometric offset and plot calibrated parametric curves.")
                        with gr.Row():
                            use_cal_chk = gr.Checkbox(value=False, label="Apply single-point reference calibration")
                            cal_k_in = gr.Number(value=0.04, label="Measured Reference k_app (min⁻¹)")

                    run_btn = gr.Button("Run Screening & Generate Diagnostics", variant="primary", size="lg")

                with gr.Column(scale=7):
                    gr.Markdown("### 2. Treatability Verdict, Conformal 90% Interval & Diagnostics")
                    kpi_html = gr.HTML(value="<div style='padding:18px;background:#F8FAFC;border-radius:10px;color:#475569;'>Configure contaminant and reactor settings on the left, then click <b>Run Screening &amp; Generate Diagnostics</b>.</div>")
                    with gr.Row():
                        atom_plot = gr.Plot(label="Atom-Level Reactivity Sensitivity Map (Gradient × Input)")
                    phys_plot = gr.Plot(label="Mechanistic Parametric Curves (Langmuir–Hinshelwood & Beer–Lambert)")

            preset_dd.change(on_preset_compound_change, inputs=[preset_dd], outputs=[smiles_in, c0_in, ph_in, ion_chk, pka_in])
            cat_dd.change(on_catalyst_preset_change, inputs=[cat_dd], outputs=[af_in, bet_in, cry_in, pzc_in])
            run_btn.click(
                run_single_prediction,
                inputs=[
                    smiles_in, mode_radio,
                    c0_in, ph_in, ion_chk, pka_in, temp_in, do_in,
                    tio2_in, af_in, bet_in, cry_in, pzc_in,
                    lamp_dd, geom_dd, int_chk, I_in, L_in, eta_in,
                    use_cal_chk, cal_k_in,
                ],
                outputs=[kpi_html, atom_plot, phys_plot],
            )

        # ==================== TAB 2: BATCH CSV SCREENING ====================
        with gr.Tab("Batch CSV Screening"):
            gr.Markdown(
                "### Upload a CSV Table for Batch Micropollutant Treatability Screening\n"
                "Required column: `SMILES`. Optional columns (sensible defaults applied if omitted): "
                "`compound_name`, `C0_mg_L`, `TiO2_g_L`, `optical_path_cm`, `irradiance_mW_cm2`, `pH`, `pH_PZC`, `pKa_dominant`, `T_C`, `DO_mg_L`, `anatase_frac`, `BET_m2_g`, `crystallite_nm`, `lamp_class`, `eta_geom`, `div_exp`, `is_internal`."
            )
            with gr.Row():
                tmpl_file = gr.File(
                    value="batch_template.csv" if Path("batch_template.csv").exists() else None,
                    label="Download Example CSV Template",
                    interactive=False,
                )
                batch_in = gr.File(label="Upload Your CSV File", file_types=[".csv"])
                batch_mode = gr.Radio(
                    choices=[
                        "Global Screening Mode — Zero-Experiment Treatability Screening",
                        "Intrinsic Kinetic Mode — Uncalibrated Intrinsic Slopes",
                    ],
                    value="Global Screening Mode — Zero-Experiment Treatability Screening",
                    label="Operational Mode",
                )
            batch_btn = gr.Button("Run Batch Screening", variant="primary")
            batch_tbl = gr.Dataframe(label="Batch Results (Treatability Tier, 90% Conformal Interval & Tanimoto Domain)")
            batch_dl = gr.File(label="Download Predictions CSV")
            batch_btn.click(run_batch_csv, inputs=[batch_in, batch_mode], outputs=[batch_tbl, batch_dl])

        # ==================== TAB 3: INTRINSIC PARAMETERS & MODEL CARD ====================
        with gr.Tab("Intrinsic Kinetic Parameters & Model Card"):
            gr.Markdown(
                "### Frozen Production Physical Parameters (Five-Seed Ensemble Trained on 462 Verified Literature Records)\n"
                "All 13 learnable photocatalytic and optical-geometry parameters converge autonomously to textbook physical ranges with a maximum shift of 0.039 units between study cross-validation and full-dataset production freezing."
            )
            gr.Dataframe(value=get_intrinsic_params_df(), interactive=False)
            gr.Markdown(
                "### Validated Scope, Limitations & Reference\n"
                "- **Validated Operating Scope:** Ultrapure aqueous phase, UV-A irradiation (365–366 nm), suspended commercial undoped TiO₂ slurries (P25, pure anatase, and pure rutile), initial concentration 10⁻⁹ to 1.5 × 10⁻³ mol L⁻¹, catalyst loading 10⁻⁵ to 7.5 g L⁻¹, solution pH 2 to 11, and zero added chemical oxidants (H₂O₂ or persulfate).\n"
                "- **Screening versus Continuous Regression:** Uncalibrated cross-study predictions face an irreducible inter-laboratory radiometric floor (~0.35–0.40 log₁₀ units) and are validated for preliminary treatability screening (1-hour removal area under the curve 0.800 on unseen scaffolds and 0.772 on unseen studies, 0.22% severe three-tier errors). Continuous kinetic regression is recommended in Intrinsic Kinetic Mode after a single reference measurement per photoreactor (within-reactor R² = 0.535–0.537, 73.6%–75.3% within a factor of two).\n"
                "- **Structural Applicability Domain:** Predictions with maximum Morgan Tanimoto similarity ≥ 0.35 achieve geometric mean fold error = 2.03× (60.9% within a factor of two; 1-hour screening area under the curve = 0.804) on unseen studies; compounds below 0.35 are flagged automatically.\n"
                "- **Manuscript Reference:** Plesu Popescu, A. E.; Bonet i Ruiz, J.; et al. *Physics-Informed Graph Neural Networks with Radiative Geometry for UV-A/TiO₂ Photocatalytic Water Treatment: Anti-Leakage Benchmarking, Treatability Screening, and Intrinsic Kinetics* (Universitat de Barcelona)."
            )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
